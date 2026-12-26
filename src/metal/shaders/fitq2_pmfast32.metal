// SPDX-License-Identifier: Apache-2.0
// Native Apple Silicon Metal fast encoder for FITQ 1.0 Mode-6 long-state trellis codes (t3, t2p5).
// v4: SIMD-ballot 32-wide Stage-1->Stage-2 compaction (100% SIMD utilization, zero warp divergence),
//     in-warp simd_shuffle_xor bitonic sort (6 barriers instead of 36!),
//     parallel SIMD histogram cut scan, opt L11 16-bit (bk_lo, c) pruning, opt L41 zero-repass spill,
//     exact bit-for-bit FMA parity with pm_viterbi!
#include <metal_stdlib>
using namespace metal;

constant uint32_t NT128 = 128u;
constant uint32_t NW128 = 4u;
constant uint32_t NT = 256u;
constant uint32_t NW = 8u;
constant uint32_t NRS = 256u;
constant uint32_t NBIN = 256u;
constant uint32_t BUF128 = 512u;    // 4x K=128; total TG SRAM = 14.0 KB (< 16 KB -> 2 TGs/core!)
constant uint32_t SPILL128 = 8192u;
constant uint32_t BUF256 = 2048u;   // 8x K=256; total TG SRAM = 29.5 KB (< 32 KB -> 0 mem_device fences & zero spills!)
constant uint32_t SPILL256 = 16384u;
constant uint32_t BUF512 = 4096u;
constant uint32_t SPILL512 = 16384u;

struct Fast32Params {
    int32_t B, n, L, kS, LG, LB, K, par0;
    int32_t has_cstart, has_cend, is_raw;
    uint32_t C0, C1, K2, K3, M1;
    float centre, unit;
    uint32_t maskL, maskG;
    uint32_t bt_stride_u32;
    uint32_t buf_stride_u64;
    uint32_t spill_stride_u64;
    int32_t step_shift;
};

inline uint32_t phase_c(int32_t ph, constant Fast32Params& p) {
    return (ph == 0) ? p.C0 : ((ph == 1) ? p.C1 : ((ph == 2) ? p.K2 : p.K3));
}

inline uint32_t m6_word(uint32_t r1, uint32_t M1) {
    return (r1 & M1) * 0x11u + r1;
}

inline float m6_err_from_e1(uint32_t w, float e1, float4 xv, float centre, float unit) {
    float d2 = xv.z - (float((w >> 16) & 255u) - centre) * unit;
    float e  = fma(d2, d2, e1);
    float d3 = xv.w - (float((w >> 24) & 255u) - centre) * unit;
    e        = fma(d3, d3, e);
    return e;
}

inline float m6_err_from_e1_xvc(uint32_t w, float e1, float4 xvc, float unit) {
    float d2 = fma(-float((w >> 16) & 255u), unit, xvc.z);
    float e  = fma(d2, d2, e1);
    float d3 = fma(-float((w >> 24) & 255u), unit, xvc.w);
    return fma(d3, d3, e);
}

inline float m6_err_full(uint32_t r1, uint32_t M1, float4 xv, float centre, float unit) {
    uint32_t w = m6_word(r1, M1);
    float d0 = xv.x - (float((w)       & 255u) - centre) * unit;
    float e  = fma(d0, d0, 0.0f);
    float d1 = xv.y - (float((w >> 8)  & 255u) - centre) * unit;
    e        = fma(d1, d1, e);
    return m6_err_from_e1(w, e, xv, centre, unit);
}

// Fast in-warp bitonic merge for j2 = 16, 8, 4, 2, 1 (ZERO barriers, ZERO SRAM traffic!)
inline void bitonic_warp_sort(threadgroup uint64_t* buf, int32_t P2, int32_t k2, uint32_t tid, uint32_t lane, uint32_t nt_step) {
    for (int32_t base = int32_t(tid & ~31u); base < P2; base += int32_t(nt_step)) {
        int32_t idx = base + int32_t(lane);
        uint64_t v = buf[idx];
        bool up_k = ((idx & k2) == 0);
        for (int32_t j2 = min(k2 >> 1, 16); j2 > 0; j2 >>= 1) {
            uint32_t lo32 = uint32_t(v & 0xFFFFFFFFull);
            uint32_t hi32 = uint32_t(v >> 32);
            uint32_t o_lo = simd_shuffle_xor(lo32, uint16_t(j2));
            uint32_t o_hi = simd_shuffle_xor(hi32, uint16_t(j2));
            uint64_t ov = (uint64_t(o_hi) << 32) | uint64_t(o_lo);
            bool partner_hi = ((int32_t(lane) ^ j2) > int32_t(lane));
            bool take_min = (partner_hi == up_k);
            v = take_min ? ((v < ov) ? v : ov) : ((v > ov) ? v : ov);
        }
        buf[idx] = v;
    }
}

inline void bitonic_sort_dev_u64(device uint64_t* buf, int32_t P2, uint32_t tid, uint32_t lane, uint32_t nt_step) {
    // Stage k2 = 2..32 entirely in SIMD registers (ZERO device barriers!)
    for (int32_t base = int32_t(tid & ~31u); base < P2; base += int32_t(nt_step)) {
        int32_t idx = base + int32_t(lane);
        uint64_t v = buf[idx];
        for (int32_t k2 = 2; k2 <= 32; k2 <<= 1) {
            bool up_k = ((idx & k2) == 0);
            for (int32_t j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                uint32_t o_lo = simd_shuffle_xor(uint32_t(v & 0xFFFFFFFFull), uint16_t(j2));
                uint32_t o_hi = simd_shuffle_xor(uint32_t(v >> 32), uint16_t(j2));
                uint64_t ov = (uint64_t(o_hi) << 32) | uint64_t(o_lo);
                bool take_min = (((int32_t(lane) ^ j2) > int32_t(lane)) == up_k);
                v = take_min ? ((v < ov) ? v : ov) : ((v > ov) ? v : ov);
            }
        }
        buf[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (int32_t k2 = 64; k2 <= P2; k2 <<= 1) {
        for (int32_t j2 = k2 >> 1; j2 >= 32; j2 >>= 1) {
            for (int32_t i = int32_t(tid); i < P2; i += int32_t(nt_step)) {
                int32_t ix = i ^ j2;
                if (ix > i) {
                    uint64_t A = buf[i], Bv = buf[ix];
                    if ((A > Bv) == ((i & k2) == 0)) { buf[i] = Bv; buf[ix] = A; }
                }
            }
            threadgroup_barrier(mem_flags::mem_device);
        }
        for (int32_t base = int32_t(tid & ~31u); base < P2; base += int32_t(nt_step)) {
            int32_t idx = base + int32_t(lane);
            uint64_t v = buf[idx];
            bool up_k = ((idx & k2) == 0);
            for (int32_t j2 = 16; j2 > 0; j2 >>= 1) {
                uint32_t o_lo = simd_shuffle_xor(uint32_t(v & 0xFFFFFFFFull), uint16_t(j2));
                uint32_t o_hi = simd_shuffle_xor(uint32_t(v >> 32), uint16_t(j2));
                uint64_t ov = (uint64_t(o_hi) << 32) | uint64_t(o_lo);
                bool take_min = (((int32_t(lane) ^ j2) > int32_t(lane)) == up_k);
                v = take_min ? ((v < ov) ? v : ov) : ((v > ov) ? v : ov);
            }
            buf[idx] = v;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

inline void sort_small16_dev_u64(device uint64_t* arr, int32_t cnt) {
    uint64_t tmp[16];
    for (int32_t i = 0; i < cnt; i++) tmp[i] = arr[i];
    for (int32_t i = 1; i < cnt; i++) {
        uint64_t x = tmp[i];
        int32_t j = i - 1;
        while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = x;
    }
    for (int32_t i = 0; i < cnt; i++) arr[i] = tmp[i];
}

inline void warp_bitonic_sort32_dev_u64(device uint64_t* arr, int32_t cnt, uint32_t lane) {
    uint64_t v = (int32_t(lane) < cnt) ? arr[lane] : ~0ull;
    int32_t lim = (cnt <= 4) ? 4 : ((cnt <= 8) ? 8 : ((cnt <= 16) ? 16 : 32));
    for (int32_t k2 = 2; k2 <= lim; k2 <<= 1) {
        bool up_k = ((int32_t(lane) & k2) == 0);
        for (int32_t j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            uint32_t o_lo = simd_shuffle_xor(uint32_t(v & 0xFFFFFFFFull), uint16_t(j2));
            uint32_t o_hi = simd_shuffle_xor(uint32_t(v >> 32), uint16_t(j2));
            uint64_t ov = (uint64_t(o_hi) << 32) | uint64_t(o_lo);
            bool take_min = (((int32_t(lane) ^ j2) > int32_t(lane)) == up_k);
            v = take_min ? ((v < ov) ? v : ov) : ((v > ov) ? v : ov);
        }
    }
    if (int32_t(lane) < cnt) arr[lane] = v;
}

// Process 1 compacted Stage-2 survivor (c, ne_idx, e1) across all slots in compacted bin ne_idx!
inline void process_stage2_item(
    uint32_t c, uint32_t ne_idx, float e1,
    uint32_t Cp, uint32_t M1, int32_t kS,
    int32_t cbits, uint32_t cmask, uint32_t cval,
    float4 xvc, float unit,
    float Mmin, float cut_work, float inv_T, float b_tail23,
    threadgroup const uint16_t* ne_st,
    threadgroup const uint16_t* sbk, threadgroup const uint16_t* sst,
    threadgroup const uint16_t* blist, threadgroup const uint32_t* E,
    threadgroup const float* bM,
    threadgroup atomic_uint* hist, threadgroup atomic_int* sc0,
    threadgroup uint64_t* buf, device uint64_t* spill
) {
    const float QINF = as_type<float>(0x7f800000u);
    const int32_t TOT_CAP = int32_t(BUF128 + SPILL128);
    const uint32_t c_prod = c * Cp;
    const uint16_t sl_a = ne_st[ne_idx];
    const uint16_t sl_b = ne_st[ne_idx + 1];
    const float e1_lb = (e1 + b_tail23) * 0.999999f;
    for (uint16_t sl = sl_a; sl < sl_b; sl++) {
        uint16_t s0 = sst[sl], s1 = sst[sl + 1];
        uint16_t j0_sl = blist[s0];
        if (bM[j0_sl] + e1_lb >= cut_work) continue;
        uint32_t bk = uint32_t(sbk[sl]);
        uint32_t u = (bk << uint32_t(kS)) | c;
        if (cbits > 0 && ((u & cmask) != cval)) continue;
        float best;
        if (s1 == s0 + 1u) {
            uint32_t w = m6_word(E[j0_sl] + c_prod, M1);
            best = bM[j0_sl] + m6_err_from_e1_xvc(w, e1, xvc, unit);
        } else {
            best = QINF;
            for (uint16_t q = s0; q < s1; q++) {
                uint16_t jj = blist[q];
                float Mj = bM[jj];
                if (Mj + e1_lb >= cut_work) break;
                uint32_t w = m6_word(E[jj] + c_prod, M1);
                float cst = Mj + m6_err_from_e1_xvc(w, e1, xvc, unit);
                if (cst < best) best = cst;
            }
        }
        if (best < cut_work) {
            if (inv_T > 0.0f) {
                float rel = best - Mmin;
                uint32_t bi = uint32_t(clamp(int32_t(rel * inv_T), 0, 255));
                atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
            }
            int32_t pos = atomic_fetch_add_explicit(sc0, 1, memory_order_relaxed);
            uint64_t kv = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
            if (pos < int32_t(BUF128)) buf[pos] = kv;
            else if (pos < TOT_CAP) spill[pos - int32_t(BUF128)] = kv;
        }
    }
}

inline uint32_t bk_to_bp(uint32_t bk, uint32_t lo_mask, uint32_t lo_bits, uint32_t hi_bits) {
    return ((bk & lo_mask) << hi_bits) | (bk >> lo_bits);
}

// ---------------------------------------------------------------------------
// Kernel 1: pm32_m6_k128 — 128-thread (< 15 KB SRAM!), SIMD-compacted Stage 2,
//           warp-shuffle bitonic sort (6 barriers!), parallel hist scan!
// ---------------------------------------------------------------------------
kernel void pm32_m6_k128(
    device const float*   X          [[buffer(0)]],
    device const int32_t* cstart     [[buffer(1)]],
    device const int32_t* cend       [[buffer(2)]],
    device uint32_t*      gl         [[buffer(3)]],
    device uint16_t*      gp         [[buffer(4)]],
    device int64_t*       states     [[buffer(5)]],
    device int32_t*       status     [[buffer(6)]],
    device float*         gc         [[buffer(7)]],
    device uint32_t*      bt_pool    [[buffer(8)]],
    constant Fast32Params& p         [[buffer(9)]],
    device uint64_t*      spill_pool [[buffer(10)]],
    device atomic_int*    work_q     [[buffer(11)]],
    uint32_t tid                     [[thread_index_in_threadgroup]],
    uint32_t lane                    [[thread_index_in_simdgroup]],
    uint32_t wid                     [[simdgroup_index_in_threadgroup]],
    uint32_t gid                     [[threadgroup_position_in_grid]],
    uint32_t num_groups              [[threadgroups_per_grid]]
) {
    const float QINF = as_type<float>(0x7f800000u);
    const int32_t B = p.B, n = p.n, kS = p.kS, LG = p.LG, LB = p.LB, K = p.K;
    const uint32_t R = 1u << uint32_t(kS);
    const uint32_t NBK = 1u << uint32_t(LB);
    const uint32_t M_SYMS = 1u << uint32_t(kS - 8);
    const uint32_t M1 = p.M1;
    const float centre = p.centre, unit = p.unit;
    const float vmin = (0.0f - centre) * unit;
    const float vmax = (255.0f - centre) * unit;
    const uint32_t LO_BITS = (kS < 16) ? uint32_t(min(16 - kS, LB)) : 0u;
    const uint32_t NLO = 1u << LO_BITS;
    const uint32_t HI_BITS = uint32_t(LB) - LO_BITS;
    const uint32_t LO_MASK = NLO - 1u;
    const uint32_t HI_MASK = (1u << HI_BITS) - 1u;

    // On-chip threadgroup SRAM: 14,032 bytes (< 16 KiB -> 2+ resident TGs per SIMD unit!)
    // Supports ALL fast32 codes (t3 LB=8 NLO=16, t2p5 LB=12 NLO=64, t2 LB=16 NLO=256) at K <= 128!
    threadgroup uint64_t buf[BUF128];       // 4096 B
    threadgroup uint32_t bG[128];           // 512 B
    threadgroup float    bM[128];           // 512 B
    threadgroup uint32_t E[128];            // 512 B
    threadgroup uint16_t blist[128];        // 256 B
    threadgroup uint16_t sbk[128];          // 256 B
    threadgroup uint16_t sst[129];          // 258 B
    threadgroup uint16_t lo_st[257];        // 514 B (aliases bk_off[256] in Step 1!)
    threadgroup uint8_t  ne_bl[128];        // 128 B: compacted non-empty bk_lo values (n_ne <= 128)
    threadgroup uint16_t ne_st[129];        // 258 B: slot offsets for compacted non-empty bk_lo bins
    threadgroup float    lo_mn[128];        // 512 B: min bM per compacted non-empty bk_lo bin
    threadgroup int32_t  pf_lo[129];        // 516 B: prefix sum of nr over compacted non-empty bins
    threadgroup uint16_t ro5[NRS];          // 512 B
    threadgroup float    tb5_b[NRS];        // 1024 B
    threadgroup float    tb5_e0[NRS];       // 1024 B
    threadgroup atomic_uint hist[NBIN];     // 1024 B
    // Per-simdgroup 32-wide Stage-1->Stage-2 compaction buffers (4 warps x 32 slots = 1024 B!)
    threadgroup uint32_t sq_c[NW128][32];   // 512 B: (ne_idx << 16) | c
    threadgroup float    sq_e1[NW128][32];  // 512 B
    threadgroup atomic_int sc[12];          // 48 B
    threadgroup float    sf[6];             // 24 B
    threadgroup int32_t  wofs[8];           // 32 B
    threadgroup uint16_t* bk_off = lo_st;

    device uint32_t* bt_my = p.is_raw ? nullptr : (bt_pool + uint64_t(gid) * uint64_t(p.bt_stride_u32));
    device uint64_t* spill = spill_pool + uint64_t(gid) * uint64_t(p.spill_stride_u64);

    for (;;) {
        if (tid == 0) atomic_store_explicit(&sc[7], atomic_fetch_add_explicit(work_q, 1, memory_order_relaxed), memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t b = atomic_load_explicit(&sc[7], memory_order_relaxed);
        if (b >= B) break;
        const int32_t st = p.has_cstart ? cstart[b] : -1;
        const int32_t en = p.has_cend ? cend[b] : -1;
        const bool free0 = (st < 0);

        if (tid == 0) {
            atomic_store_explicit(&sc[2], free0 ? 0 : 1, memory_order_relaxed);
            sf[1] = free0 ? 0.22f : 0.85f;
            sf[2] = 0.85f;
            if (!free0) {
                bG[0] = uint32_t(st) & p.maskG;
                bM[0] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aborted = false;

        for (int32_t t = 0; t < n; t++) {
            const int32_t ph = (t + p.par0) & 3;
            const uint32_t Cp = phase_c(ph, p);
            const uint32_t C_step = Cp << 8;
            const uint64_t xoff = (p.step_shift > 0)
                ? (uint64_t(b) * 64ull + uint64_t((t + p.step_shift) & 63)) * 4ull
                : (uint64_t(b) * uint64_t(n) + uint64_t(t)) * 4ull;
            const float4 xv = float4(X[xoff], X[xoff + 1], X[xoff + 2], X[xoff + 3]);
            const float4 xvc = xv + centre * unit;
            const bool f0 = free0 && (t == 0);
            const int32_t Kcur = atomic_load_explicit(&sc[2], memory_order_relaxed);

            // ---- 1. Precompute 256 Mode-6 residues (2 per thread for NT=128) & O(1) sort ----
            const float dm1 = fmax(0.0f, fmax(vmin - xv.y, xv.y - vmax));
            const float dm2 = fmax(0.0f, fmax(vmin - xv.z, xv.z - vmax));
            const float dm3 = fmax(0.0f, fmax(vmin - xv.w, xv.w - vmax));
            const float b_tail23 = fma(dm3, dm3, dm2 * dm2);
            const float b_tail = fma(dm1, dm1, b_tail23);

            const uint32_t rA = tid;
            const uint32_t rB = tid + 128u;
            const uint32_t wA = m6_word(rA * Cp, M1);
            const uint32_t wB = m6_word(rB * Cp, M1);
            const float d0A = fma(-float(wA & 255u), unit, xvc.x);
            const float d0B = fma(-float(wB & 255u), unit, xvc.x);
            const float e0A = fma(d0A, d0A, 0.0f);
            const float e0B = fma(d0B, d0B, 0.0f);
            const float b5A = (e0A + b_tail) * 0.999999f;
            const float b5B = (e0B + b_tail) * 0.999999f;
            const uint64_t keyA = (uint64_t(as_type<uint32_t>(b5A)) << 32) | uint64_t(rA);
            const uint64_t keyB = (uint64_t(as_type<uint32_t>(b5B)) << 32) | uint64_t(rB);
            buf[rA] = keyA;
            buf[rB] = keyB;
            atomic_store_explicit(&hist[rA], 0u, memory_order_relaxed);
            atomic_store_explicit(&hist[rB], 0u, memory_order_relaxed);

            float s_min = simd_min(fmin(b5A, b5B));
            float s_max = simd_max(fmax(b5A, b5B));
            if (lane == 0) {
                wofs[wid] = as_type<int32_t>(s_min);
                wofs[4 + wid] = as_type<int32_t>(s_max);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                sf[4] = fmin(fmin(as_type<float>(wofs[0]), as_type<float>(wofs[1])),
                             fmin(as_type<float>(wofs[2]), as_type<float>(wofs[3])));
                sf[5] = fmax(fmax(as_type<float>(wofs[4]), as_type<float>(wofs[5])),
                             fmax(as_type<float>(wofs[6]), as_type<float>(wofs[7])));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float b_lo = sf[4], b_hi = sf[5];
            const float inv_span = (b_hi > b_lo) ? (256.0f / (b_hi - b_lo)) : 0.0f;
            uint32_t binA = (inv_span > 0.0f && b5A > b_lo) ? uint32_t(clamp(int32_t((b5A - b_lo) * inv_span), 0, 255)) : 0u;
            uint32_t binB = (inv_span > 0.0f && b5B > b_lo) ? uint32_t(clamp(int32_t((b5B - b_lo) * inv_span), 0, 255)) : 0u;
            atomic_fetch_add_explicit(&hist[binA], 1u, memory_order_relaxed);
            atomic_fetch_add_explicit(&hist[binB], 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Exclusive scan of 256 bins using 128 threads (2 bins per thread: 2*tid, 2*tid+1)
            {
                uint32_t c0 = atomic_load_explicit(&hist[2u * tid], memory_order_relaxed);
                uint32_t c1 = atomic_load_explicit(&hist[2u * tid + 1u], memory_order_relaxed);
                uint32_t csum = c0 + c1;
                uint32_t ex = simd_prefix_exclusive_sum(csum);
                if (lane == 31) wofs[wid] = int32_t(ex + csum);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint32_t base_w = 0u;
                for (uint32_t w = 0; w < wid; w++) base_w += uint32_t(wofs[w]);
                uint32_t st0 = base_w + ex;
                uint32_t st1 = st0 + c0;
                bk_off[2u * tid] = uint16_t(st0);
                bk_off[2u * tid + 1u] = uint16_t(st1);
                atomic_store_explicit(&hist[2u * tid], st0, memory_order_relaxed);
                atomic_store_explicit(&hist[2u * tid + 1u], st1, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint32_t dA = atomic_fetch_add_explicit(&hist[binA], 1u, memory_order_relaxed);
                uint32_t dB = atomic_fetch_add_explicit(&hist[binB], 1u, memory_order_relaxed);
                buf[256u + dA] = uint64_t(rA);
                buf[256u + dB] = uint64_t(rB);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint32_t loA = uint32_t(bk_off[binA]), hiA = atomic_load_explicit(&hist[binA], memory_order_relaxed);
                uint32_t rkA = loA;
                for (uint32_t q = loA; q < hiA; q++) if (buf[uint32_t(buf[256u + q])] < keyA) rkA++;
                ro5[rkA] = uint16_t(rA); tb5_b[rkA] = b5A; tb5_e0[rkA] = e0A;

                uint32_t loB = uint32_t(bk_off[binB]), hiB = atomic_load_explicit(&hist[binB], memory_order_relaxed);
                uint32_t rkB = loB;
                for (uint32_t q = loB; q < hiB; q++) if (buf[uint32_t(buf[256u + q])] < keyB) rkB++;
                ro5[rkB] = uint16_t(rB); tb5_b[rkB] = b5B; tb5_e0[rkB] = e0B;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ---- 2. Group Kcur <= 128 kept states by (bk_lo, bk_hi, j) in SRAM (works for ANY LB <= 16!) ----
            if (!f0) {
                uint64_t s2_v = ~0ull;
                if (int32_t(tid) < Kcur) {
                    E[tid] = (bG[tid] << uint32_t(kS)) * Cp;
                    uint32_t bk = bG[tid] & (NBK - 1u);
                    uint32_t bp = ((bk & LO_MASK) << HI_BITS) | (bk >> LO_BITS);
                    s2_v = (uint64_t(bp) << 32) | uint64_t(tid);
                }
                // In-warp bitonic sort for k2 = 2..32 (ZERO barriers!)
                for (int32_t k2 = 2; k2 <= 32; k2 <<= 1) {
                    bool up_k = ((int32_t(tid) & k2) == 0);
                    for (int32_t j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                        uint32_t o_lo = simd_shuffle_xor(uint32_t(s2_v & 0xFFFFFFFFull), uint16_t(j2));
                        uint32_t o_hi = simd_shuffle_xor(uint32_t(s2_v >> 32), uint16_t(j2));
                        uint64_t ov = (uint64_t(o_hi) << 32) | uint64_t(o_lo);
                        bool take_min = (((int32_t(lane) ^ j2) > int32_t(lane)) == up_k);
                        s2_v = take_min ? ((s2_v < ov) ? s2_v : ov) : ((s2_v > ov) ? s2_v : ov);
                    }
                }
                buf[tid] = s2_v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Cross-warp stages: 0 barriers if Kcur<=32, 2 if Kcur<=64, 5 if Kcur>64!
                const int32_t k2_max = (Kcur <= 32) ? 32 : ((Kcur <= 64) ? 64 : 128);
                for (int32_t k2 = 64; k2 <= k2_max; k2 <<= 1) {
                    for (int32_t j2 = k2 >> 1; j2 >= 32; j2 >>= 1) {
                        int32_t ix = int32_t(tid) ^ j2;
                        if (ix > int32_t(tid)) {
                            uint64_t A = buf[tid], Bv = buf[ix];
                            if ((A > Bv) == ((int32_t(tid) & k2) == 0)) { buf[tid] = Bv; buf[ix] = A; }
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    bitonic_warp_sort(buf, 128, k2, tid, lane, NT128);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }

                // Parallel unique-slot build (blist is sorted ascending in j within every slot -> blist[s0] has min bM!)
                uint64_t my_kv = (int32_t(tid) < Kcur) ? buf[tid] : ~0ull;
                uint32_t my_bp = uint32_t(my_kv >> 32);
                if (int32_t(tid) < Kcur) blist[tid] = uint16_t(my_kv & 0xFFFFull);
                uint32_t is_new = 0u;
                if (int32_t(tid) < Kcur) {
                    is_new = (tid == 0u || my_bp != uint32_t(buf[tid - 1u] >> 32)) ? 1u : 0u;
                }
                uint32_t ex_sl = simd_prefix_exclusive_sum(is_new);
                if (lane == 31) wofs[wid] = int32_t(ex_sl + is_new);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint32_t base_sl = 0u;
                for (uint32_t w = 0u; w < wid; w++) base_sl += uint32_t(wofs[w]);
                uint32_t sl = base_sl + ex_sl;
                if (is_new) {
                    uint32_t bk = ((my_bp & HI_MASK) << LO_BITS) | (my_bp >> HI_BITS);
                    sbk[sl] = uint16_t(bk);
                    sst[sl] = uint16_t(tid);
                }
                if (tid == 127u) {
                    uint32_t tot_sl = sl + is_new;
                    atomic_store_explicit(&sc[1], int32_t(tot_sl), memory_order_relaxed);
                    sst[tot_sl] = uint16_t(Kcur);
                    sf[0] = bM[0];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Compact ONLY non-empty bk_lo bins in 1 warp-scan pass (ZERO 256-bin binary searches!)
                const int32_t tot_sl_i = atomic_load_explicit(&sc[1], memory_order_relaxed);
                uint32_t my_bl_s = (int32_t(tid) < tot_sl_i) ? (uint32_t(sbk[tid]) & LO_MASK) : 0xFFFFu;
                uint32_t is_new_bl = 0u;
                if (int32_t(tid) < tot_sl_i) {
                    is_new_bl = (tid == 0u || my_bl_s != (uint32_t(sbk[tid - 1u]) & LO_MASK)) ? 1u : 0u;
                }
                uint32_t ex_bl = simd_prefix_exclusive_sum(is_new_bl);
                if (lane == 31) wofs[wid] = int32_t(ex_bl + is_new_bl);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint32_t base_bl = 0u;
                for (uint32_t w = 0u; w < wid; w++) base_bl += uint32_t(wofs[w]);
                uint32_t ni = base_bl + ex_bl;
                if (is_new_bl) {
                    ne_bl[ni] = uint8_t(my_bl_s);
                    ne_st[ni] = uint16_t(tid);
                }
                if (tid == 127u) {
                    uint32_t n_ne_u = ni + is_new_bl;
                    atomic_store_explicit(&sc[11], int32_t(n_ne_u), memory_order_relaxed);
                    ne_st[n_ne_u] = uint16_t(tot_sl_i);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const int32_t n_ne_i = atomic_load_explicit(&sc[11], memory_order_relaxed);
                if (int32_t(tid) < n_ne_i) {
                    uint16_t a0 = ne_st[tid], a1 = ne_st[tid + 1u];
                    float mn = QINF;
                    for (uint16_t s = a0; s < a1; s++) mn = fmin(mn, bM[blist[sst[s]]]);
                    lo_mn[tid] = mn;
                }
            } else if (tid == 0) {
                atomic_store_explicit(&sc[1], 0, memory_order_relaxed);
                atomic_store_explicit(&sc[11], 0, memory_order_relaxed);
                sf[0] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float Mmin = sf[0];
            const int32_t tot_sl_cur = atomic_load_explicit(&sc[1], memory_order_relaxed);
            const int32_t n_ne_cur = atomic_load_explicit(&sc[11], memory_order_relaxed);
            const bool cend_t = (en >= 0) && (t == n - 1);
            const int32_t cdd = n - 1 - t;
            const int32_t cbits = (en >= 0 && cdd >= 1) ? (LG - cdd * kS) : 0;
            const uint32_t cmask = (cbits > 0) ? ((cbits >= 32) ? 0xFFFFFFFFu : ((1u << uint32_t(cbits)) - 1u)) : 0u;
            const uint32_t cval = (cbits > 0) ? ((uint32_t(en) >> uint32_t(cdd * kS)) & cmask) : 0u;

            if (tid == 0) {
                sf[3] = sf[1 + (t & 1)];
                atomic_store_explicit(&sc[3], 0, memory_order_relaxed);
                atomic_store_explicit(&sc[4], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // ---- 3. SIMD-compacted 2-weight (opt L11) candidate pass + zero-repass spill ----
            const int32_t TOT_CAP = int32_t(BUF128 + SPILL128);
            const int32_t GATHER_LIM = (K <= 64) ? 128 : 256;
            const int32_t L46_INIT = (K <= 64) ? (K + 16) : (K + 32);
            const int32_t L46_STEP = (K <= 64) ? 32 : 64;

            if (!f0 && !cend_t && cbits >= kS) {
                // Direct bit-exact 1-pass constrained-slot fast path (T2 t=61,62 & T2p5 t=62)!
                // c is uniquely fixed; <= tot_sl_cur <= 128 transitions -> ZERO re-pass storm!
                if (tid == 0) atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t c_fix = cval & (R - 1u);
                const uint32_t c_prod = c_fix * Cp;
                const int32_t bk_cbits = cbits - kS;
                const uint32_t bk_cmask = (bk_cbits > 0) ? ((1u << uint32_t(bk_cbits)) - 1u) : 0u;
                const uint32_t bk_cval = (bk_cbits > 0) ? ((cval >> uint32_t(kS)) & bk_cmask) : 0u;
                if (int32_t(tid) < tot_sl_cur) {
                    uint32_t bk = uint32_t(sbk[tid]);
                    if (bk_cbits == 0 || ((bk & bk_cmask) == bk_cval)) {
                        uint32_t u = (bk << uint32_t(kS)) | c_fix;
                        uint16_t s0 = sst[tid], s1 = sst[tid + 1u];
                        float best = QINF;
                        for (uint16_t q = s0; q < s1; q++) {
                            uint16_t jj = blist[q];
                            float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                            if (cst < best) best = cst;
                        }
                        if (best < QINF) {
                            int32_t pos = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                            buf[pos] = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else for (int32_t pass = 0; pass < 24; pass++) {
                const float T = sf[3];
                const float cut_abs = Mmin + T;
                const float inv_T = (T < 1e30f && T > 0.0f) ? (256.0f / T) : 0.0f;
                atomic_store_explicit(&hist[rA], 0u, memory_order_relaxed);
                atomic_store_explicit(&hist[rB], 0u, memory_order_relaxed);
                if (tid == 0) {
                    atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                    atomic_store_explicit(&sc[8], as_type<int32_t>(cut_abs), memory_order_relaxed);
                    atomic_store_explicit(&sc[9], L46_INIT, memory_order_relaxed);
                    atomic_store_explicit(&sc[10], 0, memory_order_relaxed);
                }

                if (!f0) {
                    if (cend_t) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        if (tid == 0) {
                            uint32_t target_u = uint32_t(en) & p.maskG;
                            uint32_t bk_t = target_u >> uint32_t(kS);
                            uint32_t c_t = target_u & (R - 1u);
                            uint32_t target_bp = bk_to_bp(bk_t, LO_MASK, LO_BITS, HI_BITS);
                            int32_t lo = 0, hi = tot_sl_cur - 1;
                            if (lo <= hi) {
                                while (lo < hi) {
                                    int32_t mid = (lo + hi) >> 1;
                                    if (bk_to_bp(uint32_t(sbk[mid]), LO_MASK, LO_BITS, HI_BITS) < target_bp) lo = mid + 1;
                                    else hi = mid;
                                }
                                if (uint32_t(sbk[lo]) == bk_t) {
                                    uint16_t s0 = sst[lo], s1 = sst[lo + 1];
                                    uint32_t c_prod = c_t * Cp;
                                    float best = QINF;
                                    for (uint16_t q = s0; q < s1; q++) {
                                        uint16_t jj = blist[q];
                                        float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                                        if (cst < best) best = cst;
                                    }
                                    if (best < QINF) {
                                        buf[0] = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(target_u);
                                        atomic_store_explicit(&sc[0], 1, memory_order_relaxed);
                                    }
                                }
                            }
                        }
                    } else if (cbits == 8 && kS == 12) {
                        // Direct T3 t=62 fast path: only residue r == cval is valid (<= 16 * tot_sl_cur <= 2048)!
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        const int32_t tot_w = tot_sl_cur * 16;
                        for (int32_t wi = int32_t(tid); wi < tot_w; wi += int32_t(NT128)) {
                            uint32_t sl = uint32_t(wi >> 4);
                            uint32_t m = uint32_t(wi & 15);
                            uint32_t c_fix = cval | (m << 8u);
                            uint32_t bk = uint32_t(sbk[sl]);
                            uint32_t u = (bk << 12u) | c_fix;
                            uint32_t c_prod = c_fix * Cp;
                            uint16_t s0 = sst[sl], s1 = sst[sl + 1u];
                            float best = QINF;
                            for (uint16_t q = s0; q < s1; q++) {
                                uint16_t jj = blist[q];
                                float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                                if (cst < best) best = cst;
                            }
                            if (best < cut_abs) {
                                if (inv_T > 0.0f) {
                                    float rel = best - Mmin;
                                    uint32_t bi = uint32_t(clamp(int32_t(rel * inv_T), 0, 255));
                                    atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
                                }
                                int32_t pos = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                                uint64_t kv = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
                                if (pos < int32_t(BUF128)) buf[pos] = kv;
                                else if (pos < TOT_CAP) spill[pos - int32_t(BUF128)] = kv;
                            }
                        }
                    } else {
                        // Parallel prefix scan ONLY over compacted n_ne_cur <= 128 bins (1 bin/thread!)
                        {
                            int32_t nr = 0;
                            if (int32_t(tid) < n_ne_cur) {
                                float lim = cut_abs - lo_mn[tid];
                                if (lim > tb5_b[0]) {
                                    int32_t lo = 0, hi = int32_t(NRS);
                                    while (lo < hi) {
                                        int32_t mid = (lo + hi) >> 1;
                                        if (tb5_b[mid] < lim) lo = mid + 1;
                                        else hi = mid;
                                    }
                                    nr = lo;
                                }
                            }
                            int32_t ex = simd_prefix_exclusive_sum(nr);
                            if (lane == 31) wofs[wid] = ex + nr;
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                            int32_t base_w = 0;
                            for (uint32_t w = 0u; w < wid; w++) base_w += wofs[w];
                            int32_t st0 = base_w + ex;
                            if (int32_t(tid) < n_ne_cur) pf_lo[tid] = st0;
                            if (tid == 127u) pf_lo[n_ne_cur] = st0 + nr;
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);

                        const int32_t tot_pairs = pf_lo[n_ne_cur];
                        if (tot_pairs > 0) {
                            // Flatten ALL Stage-1 symbols (tot_pairs * M_SYMS) across 128 threads,
                            // compact survivors into per-warp 32-wide queue sq_c/sq_e1, flush when >= 32!
                            const int32_t tot_syms = tot_pairs * int32_t(M_SYMS);
                            const int32_t tot_pad = ((tot_syms + int32_t(NT128) - 1) / int32_t(NT128)) * int32_t(NT128);
                            uint32_t q_len = 0u;
                            float cut_work = cut_abs;
                            const bool use_l46 = (inv_T > 0.0f);
                            const uint32_t m_sh = uint32_t(kS - 8);
                            const uint32_t m_msk = M_SYMS - 1u;
                            const bool fast_ballot16 = (M_SYMS == 16u && n_ne_cur <= 16);
                            const bool fast_ne64 = (!fast_ballot16 && n_ne_cur <= 64);
                            const int32_t my_pf16 = (fast_ballot16 && (int32_t(lane & 15u) < n_ne_cur)) ? pf_lo[lane & 15u] : 0x7FFFFFFF;
                            const float my_lmn16 = (fast_ballot16 && (int32_t(lane & 15u) < n_ne_cur)) ? lo_mn[lane & 15u] : QINF;
                            const uint32_t my_bl16 = (fast_ballot16 && (int32_t(lane & 15u) < n_ne_cur)) ? uint32_t(ne_bl[lane & 15u]) : 0u;
                            const uint32_t half_off = lane & 16u;
                            const int32_t my_pf0 = (fast_ne64 && (int32_t(lane) < n_ne_cur)) ? pf_lo[lane] : 0x7FFFFFFF;
                            const int32_t my_pf1 = (fast_ne64 && (int32_t(lane + 32u) < n_ne_cur)) ? pf_lo[lane + 32u] : 0x7FFFFFFF;

                            for (int32_t si = int32_t(tid); si < tot_pad; si += int32_t(NT128)) {
                                bool surv = false;
                                uint32_t c_val = 0u, ne_idx_v = 0u;
                                float e1_val = 0.0f;
                                if (fast_ballot16) {
                                    const int32_t pi = (si < tot_syms) ? (si >> 4) : 0;
                                    const uint32_t bm_pf = uint32_t(uint64_t(simd_ballot(my_pf16 <= pi)));
                                    const uint32_t bm_half = half_off ? (bm_pf >> 16) : (bm_pf & 0xFFFFu);
                                    ne_idx_v = popcount(bm_half) - 1u;
                                    const uint16_t sh_src = uint16_t(half_off | ne_idx_v);
                                    const int32_t pf_base = simd_shuffle(my_pf16, sh_src);
                                    const float lmn_v = simd_shuffle(my_lmn16, sh_src);
                                    const uint32_t bk_lo_v = simd_shuffle(my_bl16, sh_src);
                                    if (si < tot_syms) {
                                        const uint32_t m = uint32_t(si) & 15u;
                                        const int32_t rk = pi - pf_base;
                                        const uint32_t r = uint32_t(ro5[rk]);
                                        const float e0_v = tb5_e0[rk];
                                        c_val = r + (m << 8);
                                        uint32_t r1_lo = ((bk_lo_v << uint32_t(kS)) | c_val) * Cp;
                                        uint32_t w_lo = m6_word(r1_lo, M1);
                                        float d1 = fma(-float((w_lo >> 8) & 255u), unit, xvc.y);
                                        e1_val = fma(d1, d1, e0_v);
                                        surv = (lmn_v + (e1_val + b_tail23) * 0.999999f < cut_work);
                                    }
                                } else if (fast_ne64) {
                                    // 2-register simd_ballot + warp-uniform fast path (ZERO SRAM binary search ~90% of steps!)
                                    const int32_t pi = (si < tot_syms) ? (si >> m_sh) : (tot_pairs - 1);
                                    const int32_t pi_first = simd_shuffle(pi, 0);
                                    const int32_t pi_last = simd_shuffle(pi, 31);
                                    const uint32_t b0 = uint32_t(uint64_t(simd_ballot(my_pf0 <= pi_first)));
                                    const uint32_t b1 = (n_ne_cur > 32) ? uint32_t(uint64_t(simd_ballot(my_pf1 <= pi_first))) : 0u;
                                    ne_idx_v = popcount(b0) + popcount(b1) - 1u;
                                    if (pi_last >= pf_lo[ne_idx_v + 1u]) {
                                        int32_t lo = int32_t(ne_idx_v), hi = n_ne_cur - 1;
                                        while (lo < hi) {
                                            int32_t mid = (lo + hi + 1) >> 1;
                                            if (pf_lo[mid] <= pi) lo = mid;
                                            else hi = mid - 1;
                                        }
                                        ne_idx_v = uint32_t(lo);
                                    }
                                    if (si < tot_syms) {
                                        const uint32_t m = uint32_t(si) & m_msk;
                                        const uint32_t bk_lo_v = uint32_t(ne_bl[ne_idx_v]);
                                        const int32_t rk = pi - pf_lo[ne_idx_v];
                                        const uint32_t r = uint32_t(ro5[rk]);
                                        const float e0_v = tb5_e0[rk];
                                        c_val = r + (m << 8);
                                        uint32_t r1_lo = ((bk_lo_v << uint32_t(kS)) | c_val) * Cp;
                                        uint32_t w_lo = m6_word(r1_lo, M1);
                                        float d1 = fma(-float((w_lo >> 8) & 255u), unit, xvc.y);
                                        e1_val = fma(d1, d1, e0_v);
                                        surv = (lo_mn[ne_idx_v] + (e1_val + b_tail23) * 0.999999f < cut_work);
                                    }
                                } else if (si < tot_syms) {
                                    const int32_t pi = si >> m_sh;
                                    const uint32_t m = uint32_t(si) & m_msk;
                                    int32_t lo = 0;
                                    if (64 < n_ne_cur && pf_lo[64] <= pi) lo = 64;
                                    if (lo + 32 < n_ne_cur && pf_lo[lo + 32] <= pi) lo += 32;
                                    if (lo + 16 < n_ne_cur && pf_lo[lo + 16] <= pi) lo += 16;
                                    if (lo + 8 < n_ne_cur && pf_lo[lo + 8] <= pi) lo += 8;
                                    if (lo + 4 < n_ne_cur && pf_lo[lo + 4] <= pi) lo += 4;
                                    if (lo + 2 < n_ne_cur && pf_lo[lo + 2] <= pi) lo += 2;
                                    if (lo + 1 < n_ne_cur && pf_lo[lo + 1] <= pi) lo += 1;
                                    ne_idx_v = uint32_t(lo);
                                    const uint32_t bk_lo_v = uint32_t(ne_bl[ne_idx_v]);
                                    const int32_t rk = pi - pf_lo[ne_idx_v];
                                    const uint32_t r = uint32_t(ro5[rk]);
                                    const float e0_v = tb5_e0[rk];
                                    c_val = r + (m << 8);
                                    uint32_t r1_lo = ((bk_lo_v << uint32_t(kS)) | c_val) * Cp;
                                    uint32_t w_lo = m6_word(r1_lo, M1);
                                    float d1 = fma(-float((w_lo >> 8) & 255u), unit, xvc.y);
                                    e1_val = fma(d1, d1, e0_v);
                                    surv = (lo_mn[ne_idx_v] + (e1_val + b_tail23) * 0.999999f < cut_work);
                                }

                                // Compact survivors across 32-lane simdgroup with ZERO barriers / atomics!
                                uint32_t s_bm = uint32_t(uint64_t(simd_ballot(surv)));
                                uint32_t s_off = popcount(s_bm & ((1u << lane) - 1u));
                                uint32_t s_tot = popcount(s_bm);

                                if (q_len + s_tot >= 32u) {
                                    // Fill remaining slots up to 32, flush all 32 lanes at 100% SIMD utilization!
                                    uint32_t rem = 32u - q_len;
                                    if (surv && s_off < rem) {
                                        sq_c[wid][q_len + s_off] = (ne_idx_v << 16) | c_val;
                                        sq_e1[wid][q_len + s_off] = e1_val;
                                    }
                                    simdgroup_barrier(mem_flags::mem_threadgroup);
                                    uint32_t pk = sq_c[wid][lane];
                                    process_stage2_item(
                                        pk & 0xFFFFu, pk >> 16, sq_e1[wid][lane],
                                        Cp, M1, kS, cbits, cmask, cval, xvc, unit,
                                        Mmin, cut_work, inv_T, b_tail23,
                                        ne_st, sbk, sst, blist, E, bM, hist, &sc[0], buf, spill
                                    );
                                    // L46 mid-pass cut_work tightening!
                                    if (use_l46) {
                                        int32_t c_n = 0, c_tr = 0;
                                        if (lane == 0) {
                                            c_n = atomic_load_explicit(&sc[0], memory_order_relaxed);
                                            c_tr = atomic_load_explicit(&sc[9], memory_order_relaxed);
                                        }
                                        if (simd_shuffle((c_n >= c_tr) ? 1 : 0, 0)) {
                                            int32_t won = 0;
                                            if (lane == 0) {
                                                int32_t z = 0;
                                                won = atomic_compare_exchange_weak_explicit(&sc[10], &z, 1, memory_order_relaxed, memory_order_relaxed) ? 1 : 0;
                                            }
                                            if (simd_shuffle(won, 0)) {
                                                uint32_t acc = 0u, eb = 255u;
                                                for (uint32_t b0 = 0u; b0 < 256u; b0 += 32u) {
                                                    uint32_t hv = atomic_load_explicit(&hist[b0 + lane], memory_order_relaxed);
                                                    uint32_t inc = simd_prefix_inclusive_sum(hv);
                                                    uint32_t hb = uint32_t(uint64_t(simd_ballot(int32_t(acc + inc) >= K)));
                                                    if (hb) { eb = b0 + ctz(hb); break; }
                                                    acc += simd_shuffle(inc, 31);
                                                }
                                                if (lane == 0) {
                                                    if (eb < 255u) {
                                                        float new_cut = Mmin + T * (float(eb + 1u) / 256.0f) * 1.00001f;
                                                        int32_t nc_i = as_type<int32_t>(new_cut);
                                                        atomic_fetch_min_explicit(&sc[8], nc_i, memory_order_relaxed);
                                                    }
                                                    atomic_fetch_add_explicit(&sc[9], L46_STEP, memory_order_relaxed);
                                                    atomic_store_explicit(&sc[10], 0, memory_order_relaxed);
                                                }
                                            }
                                        }
                                        int32_t cw_i = 0;
                                        if (lane == 0) cw_i = atomic_load_explicit(&sc[8], memory_order_relaxed);
                                        cut_work = as_type<float>(simd_shuffle(cw_i, 0));
                                    }
                                    simdgroup_barrier(mem_flags::mem_threadgroup);
                                    if (surv && s_off >= rem) {
                                        sq_c[wid][s_off - rem] = (ne_idx_v << 16) | c_val;
                                        sq_e1[wid][s_off - rem] = e1_val;
                                    }
                                    q_len = q_len + s_tot - 32u;
                                } else {
                                    if (surv) {
                                        sq_c[wid][q_len + s_off] = (ne_idx_v << 16) | c_val;
                                        sq_e1[wid][q_len + s_off] = e1_val;
                                    }
                                    q_len += s_tot;
                                }
                            }
                            // Flush tail (< 32 items)
                            if (q_len > 0u) {
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                if (lane < q_len) {
                                    uint32_t pk = sq_c[wid][lane];
                                    process_stage2_item(
                                        pk & 0xFFFFu, pk >> 16, sq_e1[wid][lane],
                                        Cp, M1, kS, cbits, cmask, cval, xvc, unit,
                                        Mmin, cut_work, inv_T, b_tail23,
                                        ne_st, sbk, sst, blist, E, bM, hist, &sc[0], buf, spill
                                    );
                                }
                            }
                        }
                    }
                } else {
                    // Free start (t == 0)
                    if (tid == 0) {
                        int32_t lo = 0, hi = int32_t(NRS);
                        while (lo < hi) {
                            int32_t mid = (lo + hi) >> 1;
                            if (tb5_b[mid] < T) lo = mid + 1;
                            else hi = mid;
                        }
                        pf_lo[0] = lo;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    int32_t nr0 = pf_lo[0];
                    const uint32_t HI_N = 1u << uint32_t(LG - 8);
                    const uint32_t HI_CHUNKS = HI_N >> 4;
                    const uint32_t tot_w = uint32_t(nr0) * HI_CHUNKS;
                    for (uint32_t wi = tid; wi < tot_w; wi += NT128) {
                        uint32_t rk = wi / HI_CHUNKS;
                        uint32_t hc = wi - rk * HI_CHUNKS;
                        uint32_t r = uint32_t(ro5[rk]);
                        float e0_v = tb5_e0[rk];
                        uint32_t u = r + ((hc << 4) << 8);
                        uint32_t r1 = u * Cp;
                        for (uint32_t m = 0; m < 16u; m++, u += 256u, r1 += C_step) {
                            if (cbits > 0 && ((u & cmask) != cval)) continue;
                            uint32_t w = m6_word(r1, M1);
                            float d1 = fma(-float((w >> 8) & 255u), unit, xvc.y);
                            float e1 = fma(d1, d1, e0_v);
                            if (e1 * 0.999999f >= T) continue;
                            float cst = m6_err_from_e1_xvc(w, e1, xvc, unit);
                            if (cst < T) {
                                if (inv_T > 0.0f) {
                                    uint32_t bi = uint32_t(clamp(int32_t(cst * inv_T), 0, 255));
                                    atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
                                }
                                int32_t pos = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                                uint64_t kv = (uint64_t(as_type<uint32_t>(cst)) << 32) | uint64_t(u);
                                if (pos < int32_t(BUF128)) buf[pos] = kv;
                                else if (pos < TOT_CAP) spill[pos - int32_t(BUF128)] = kv;
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

                // Parallel prefix scan of hist[0..255] to find exact b_cut (ZERO serial 256-loop!)
                const int32_t cnt_now = atomic_load_explicit(&sc[0], memory_order_relaxed);
                int32_t b_cut_found = 255;
                int32_t acc_cut_found = cnt_now;
                if ((cnt_now > GATHER_LIM || cnt_now > TOT_CAP) && inv_T > 0.0f) {
                    uint32_t h0 = atomic_load_explicit(&hist[2u * tid], memory_order_relaxed);
                    uint32_t h1 = atomic_load_explicit(&hist[2u * tid + 1u], memory_order_relaxed);
                    uint32_t hs = h0 + h1;
                    uint32_t ex = simd_prefix_exclusive_sum(hs);
                    if (lane == 31) wofs[wid] = int32_t(ex + hs);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint32_t bw = 0u;
                    for (uint32_t w = 0; w < wid; w++) bw += uint32_t(wofs[w]);
                    uint32_t a0 = bw + ex + h0;
                    uint32_t a1 = a0 + h1;
                    uint32_t hit = 256u;
                    if (int32_t(a0) >= K && int32_t(a0 - h0) < K) hit = 2u * tid;
                    else if (int32_t(a1) >= K && int32_t(a0) < K) hit = 2u * tid + 1u;
                    if (hit < 256u) {
                        atomic_store_explicit(&sc[5], int32_t(hit), memory_order_relaxed);
                        atomic_store_explicit(&sc[6], int32_t((hit == 2u * tid) ? a0 : a1), memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    b_cut_found = atomic_load_explicit(&sc[5], memory_order_relaxed);
                    acc_cut_found = atomic_load_explicit(&sc[6], memory_order_relaxed);
                }

                if (tid == 0) {
                    if (cnt_now <= TOT_CAP && (cnt_now >= K || T >= 1e30f || cend_t)) {
                        atomic_store_explicit(&sc[3], 1, memory_order_relaxed);
                        if (cnt_now > GATHER_LIM && inv_T > 0.0f) {
                            if (acc_cut_found <= int32_t(BUF128)) {
                                sf[4] = Mmin + T * (float(b_cut_found + 1) / 256.0f) * 1.00001f;
                                atomic_store_explicit(&sc[4], acc_cut_found, memory_order_relaxed);
                            } else if (cnt_now > int32_t(BUF128)) {
                                if (pass == 23) {
                                    status[b] = -100000 - t;
                                    atomic_store_explicit(&sc[3], -1, memory_order_relaxed);
                                } else {
                                    float scale = float(b_cut_found + 1) / 256.0f;
                                    if (b_cut_found == 255) scale = 0.5f;
                                    sf[3] = fmax(T * scale, 1e-7f);
                                    atomic_store_explicit(&sc[3], 0, memory_order_relaxed);
                                }
                            } else {
                                atomic_store_explicit(&sc[4], 0, memory_order_relaxed);
                            }
                        } else if (cnt_now > int32_t(BUF128)) {
                            sf[3] = 1.0f;
                            atomic_store_explicit(&sc[3], 0, memory_order_relaxed);
                        } else {
                            atomic_store_explicit(&sc[4], 0, memory_order_relaxed);
                        }
                    } else if (cnt_now > TOT_CAP) {
                        if (pass == 23) {
                            status[b] = -100000 - t;
                            atomic_store_explicit(&sc[3], -1, memory_order_relaxed);
                        } else if (inv_T > 0.0f) {
                            float scale = float(b_cut_found + 1) / 256.0f;
                            if (b_cut_found == 255) scale = 0.5f;
                            sf[3] = fmax(T * scale, 1e-7f);
                        } else {
                            sf[3] = 1.0f;
                        }
                    } else {
                        if (pass == 23) {
                            atomic_store_explicit(&sc[3], 1, memory_order_relaxed);
                            atomic_store_explicit(&sc[4], 0, memory_order_relaxed);
                        } else {
                            sf[3] = (T >= 1e10f) ? QINF : fmax(T * 1.85f, 1e-3f);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int32_t done_f = atomic_load_explicit(&sc[3], memory_order_relaxed);
                if (done_f != 0) {
                    if (done_f < 0) aborted = true;
                    break;
                }
            }
            if (aborted) break;

            // ---- 3b. Zero-repass gather into SRAM buf when spilled or cnt > 256 ----
            int32_t cnt = atomic_load_explicit(&sc[0], memory_order_relaxed);
            const int32_t do_gather = atomic_load_explicit(&sc[4], memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (do_gather > 0) {
                const uint32_t cut_u32 = as_type<uint32_t>(sf[4]);
                if (tid == 0) atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (cnt <= int32_t(BUF128)) {
                    for (int32_t i = int32_t(tid); i < cnt; i += int32_t(NT128)) {
                        uint64_t kv = buf[i];
                        if (uint32_t(kv >> 32) <= cut_u32) {
                            int32_t dst = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                            if (dst < int32_t(BUF128)) spill[dst] = kv;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    int32_t nkeep = min(atomic_load_explicit(&sc[0], memory_order_relaxed), int32_t(BUF128));
                    for (int32_t i = int32_t(tid); i < nkeep; i += int32_t(NT128)) buf[i] = spill[i];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cnt = nkeep;
                } else {
                    for (int32_t i = int32_t(tid); i < cnt; i += int32_t(NT128)) {
                        uint64_t kv = (i < int32_t(BUF128)) ? buf[i] : spill[i - int32_t(BUF128)];
                        if (uint32_t(kv >> 32) <= cut_u32) {
                            int32_t dst = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                            if (dst < int32_t(BUF128)) spill[SPILL128 + uint32_t(dst)] = kv;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                    int32_t nkeep = min(atomic_load_explicit(&sc[0], memory_order_relaxed), int32_t(BUF128));
                    for (int32_t i = int32_t(tid); i < nkeep; i += int32_t(NT128)) buf[i] = spill[SPILL128 + uint32_t(i)];
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    cnt = nkeep;
                }
            }

            // ---- 4. Ultra-fast hybrid warp-shuffle + SRAM bitonic sort (ONLY 6 barriers for P2=256!) ----
            int32_t P2 = 32;
            while (P2 < cnt) P2 <<= 1;
            if (P2 > int32_t(BUF128)) P2 = int32_t(BUF128);
            for (int32_t i = cnt + int32_t(tid); i < P2; i += int32_t(NT128)) buf[i] = ~0ull;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // In-warp k2 = 2, 4, 8, 16, 32 with ZERO barriers!
            for (int32_t base = int32_t(tid & ~31u); base < P2; base += int32_t(NT128)) {
                int32_t idx = base + int32_t(lane);
                uint64_t v = buf[idx];
                for (int32_t k2 = 2; k2 <= 32; k2 <<= 1) {
                    bool up_k = ((idx & k2) == 0);
                    for (int32_t j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                        uint32_t o_lo = simd_shuffle_xor(uint32_t(v & 0xFFFFFFFFull), uint16_t(j2));
                        uint32_t o_hi = simd_shuffle_xor(uint32_t(v >> 32), uint16_t(j2));
                        uint64_t ov = (uint64_t(o_hi) << 32) | uint64_t(o_lo);
                        bool take_min = (((int32_t(lane) ^ j2) > int32_t(lane)) == up_k);
                        v = take_min ? ((v < ov) ? v : ov) : ((v > ov) ? v : ov);
                    }
                }
                buf[idx] = v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Cross-warp stages k2 = 64..P2 (ONLY 6 barriers total for P2=256!)
            for (int32_t k2 = 64; k2 <= P2; k2 <<= 1) {
                for (int32_t j2 = k2 >> 1; j2 >= 32; j2 >>= 1) {
                    for (int32_t i = int32_t(tid); i < P2; i += int32_t(NT128)) {
                        int32_t ix = i ^ j2;
                        if (ix > i) {
                            uint64_t A = buf[i], Bv = buf[ix];
                            if ((A > Bv) == ((i & k2) == 0)) { buf[i] = Bv; buf[ix] = A; }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                bitonic_warp_sort(buf, P2, k2, tid, lane, NT128);
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // ---- 5. O(1) parent recovery (1 thread per kept state, 100% full!) & record ----
            const int32_t Kn = (cnt < K) ? cnt : K;
            if (int32_t(tid) < K) {
                uint32_t u_out = 0xFFFFFFFFu;
                uint32_t par = 0u;
                if (int32_t(tid) < Kn) {
                    u_out = uint32_t(buf[tid] & 0xFFFFFFFFull);
                    if (!f0) {
                        uint32_t bk = u_out >> uint32_t(kS);
                        uint32_t c = u_out & (R - 1u);
                        uint32_t target_bp = bk_to_bp(bk, LO_MASK, LO_BITS, HI_BITS);
                        int32_t lo = 0, hi = tot_sl_cur - 1;
                        while (lo < hi) {
                            int32_t mid = (lo + hi) >> 1;
                            if (bk_to_bp(uint32_t(sbk[mid]), LO_MASK, LO_BITS, HI_BITS) < target_bp) lo = mid + 1;
                            else hi = mid;
                        }
                        uint16_t s0 = sst[lo], s1 = sst[lo + 1];
                        if (s1 == s0 + 1u) {
                            par = uint32_t(blist[s0]);
                        } else {
                            uint32_t c_prod = c * Cp;
                            float best = QINF;
                            uint32_t best_j = 0xFFFFFFFFu;
                            for (uint16_t q = s0; q < s1; q++) {
                                uint32_t jj = uint32_t(blist[q]);
                                float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                                if (cst < best || (cst == best && jj < best_j)) {
                                    best = cst;
                                    best_j = jj;
                                }
                            }
                            par = best_j;
                        }
                    }
                }
                if (p.is_raw) {
                    const uint64_t o = (uint64_t(b) * uint64_t(n) + uint64_t(t)) * uint64_t(K) + uint64_t(tid);
                    gl[o] = u_out;
                    gp[o] = uint16_t(par);
                } else {
                    const uint64_t o = uint64_t(t) * uint64_t(K) + uint64_t(tid);
                    bt_my[o] = (int32_t(tid) < Kn) ? ((par << uint32_t(LG)) | (u_out & p.maskG)) : 0xFFFFFFFFu;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (int32_t(tid) < Kn) {
                bG[tid] = uint32_t(buf[tid] & 0xFFFFFFFFull) & p.maskG;
                bM[tid] = as_type<float>(uint32_t(buf[tid] >> 32));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                atomic_store_explicit(&sc[2], Kn, memory_order_relaxed);
                if (Kn > 0) {
                    float step_span = bM[Kn - 1] - Mmin;
                    float nxt_T = (t == 0) ? fmax(step_span * 1.65f, 0.55f) : fmax(step_span * 1.38f, 1e-4f);
                    sf[1 + (t & 1)] = nxt_T;
                    if (t == 0) sf[2] = nxt_T;
                } else {
                    status[b] = -1 - t;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (atomic_load_explicit(&sc[2], memory_order_relaxed) == 0) {
                aborted = true;
                break;
            }
        }

        if (!aborted) {
            const int32_t Kfin = atomic_load_explicit(&sc[2], memory_order_relaxed);
            if (p.is_raw) {
                if (int32_t(tid) < K) {
                    gc[uint64_t(b) * uint64_t(K) + uint64_t(tid)] = (int32_t(tid) < Kfin) ? bM[tid] : QINF;
                }
            } else if (tid == 0) {
                uint32_t cur_j = 0u;
                for (int32_t t = n - 1; t >= 0; t--) {
                    uint32_t w = bt_my[uint64_t(t) * uint64_t(K) + uint64_t(cur_j)];
                    uint32_t u = w & p.maskG;
                    cur_j = w >> uint32_t(LG);
                    buf[t] = uint64_t(u);
                }
                uint32_t prev = (st >= 0) ? (uint32_t(st) & p.maskG) : (uint32_t(buf[0]) >> uint32_t(kS));
                for (int32_t t = 0; t < n; t++) {
                    uint32_t ut = uint32_t(buf[t]);
                    uint32_t s = ((prev << uint32_t(kS)) | (ut & (R - 1u))) & p.maskL;
                    states[uint64_t(b) * uint64_t(n) + uint64_t(t)] = int64_t(uint64_t(s));
                    prev = ut;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: pm32_m6_k512 — fast Mode-6 for t2p5 (K <= 512, LB <= 12) + zero-repass spill
// ---------------------------------------------------------------------------

inline void process_stage2_item_512(
    uint32_t c, uint32_t bk_lo, float e1,
    uint32_t Cp, uint32_t M1, int32_t kS,
    int32_t cbits, uint32_t cmask, uint32_t cval,
    float4 xvc, float unit,
    float Mmin, float cut_work, float inv_T, float b_tail23,
    threadgroup const uint16_t* lo_st,
    threadgroup const uint16_t* sbk, threadgroup const uint16_t* sst,
    threadgroup const uint16_t* blist, threadgroup const uint32_t* E,
    threadgroup const float* bM,
    threadgroup atomic_uint* hist, threadgroup atomic_int* sc0,
    device uint64_t* buf, device uint64_t* spill
) {
    const float QINF = as_type<float>(0x7f800000u);
    const int32_t TOT_CAP = int32_t(BUF512 + SPILL512);
    const uint32_t c_prod = c * Cp;
    const uint16_t sl_a = lo_st[bk_lo];
    const uint16_t sl_b = lo_st[bk_lo + 1];
    const float e1_lb = (e1 + b_tail23) * 0.999999f;
    for (uint16_t sl = sl_a; sl < sl_b; sl++) {
        uint16_t s0 = sst[sl], s1 = sst[sl + 1];
        uint16_t j0_sl = blist[s0];
        if (bM[j0_sl] + e1_lb >= cut_work) continue;
        uint32_t bk = uint32_t(sbk[sl]);
        uint32_t u = (bk << uint32_t(kS)) | c;
        if (cbits > 0 && ((u & cmask) != cval)) continue;
        float best;
        if (s1 == s0 + 1u) {
            uint32_t w = m6_word(E[j0_sl] + c_prod, M1);
            best = bM[j0_sl] + m6_err_from_e1_xvc(w, e1, xvc, unit);
        } else {
            best = QINF;
            for (uint16_t q = s0; q < s1; q++) {
                uint16_t jj = blist[q];
                float Mj = bM[jj];
                if (Mj + e1_lb >= cut_work) break;
                uint32_t w = m6_word(E[jj] + c_prod, M1);
                float cst = Mj + m6_err_from_e1_xvc(w, e1, xvc, unit);
                if (cst < best) best = cst;
            }
        }
        if (best < cut_work) {
            if (inv_T > 0.0f) {
                float rel = best - Mmin;
                uint32_t bi = uint32_t(clamp(int32_t(rel * inv_T), 0, 255));
                atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
            }
            int32_t pos = atomic_fetch_add_explicit(sc0, 1, memory_order_relaxed);
            uint64_t kv = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
            if (pos < int32_t(BUF512)) buf[pos] = kv;
            else if (pos < TOT_CAP) spill[pos - int32_t(BUF512)] = kv;
        }
    }
}

inline void sort_small16_tg_u64(threadgroup uint64_t* arr, int32_t cnt) {
    uint64_t tmp[16];
    for (int32_t i = 0; i < cnt; i++) tmp[i] = arr[i];
    for (int32_t i = 1; i < cnt; i++) {
        uint64_t x = tmp[i];
        int32_t j = i - 1;
        while (j >= 0 && tmp[j] > x) { tmp[j + 1] = tmp[j]; j--; }
        tmp[j + 1] = x;
    }
    for (int32_t i = 0; i < cnt; i++) arr[i] = tmp[i];
}

inline void warp_bitonic_sort32_tg_u64(threadgroup uint64_t* arr, int32_t cnt, uint32_t lane) {
    uint64_t v = (int32_t(lane) < cnt) ? arr[lane] : ~0ull;
    int32_t lim = (cnt <= 4) ? 4 : ((cnt <= 8) ? 8 : ((cnt <= 16) ? 16 : 32));
    for (int32_t k2 = 2; k2 <= lim; k2 <<= 1) {
        bool up_k = ((int32_t(lane) & k2) == 0);
        for (int32_t j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            uint32_t o_lo = simd_shuffle_xor(uint32_t(v & 0xFFFFFFFFull), uint16_t(j2));
            uint32_t o_hi = simd_shuffle_xor(uint32_t(v >> 32), uint16_t(j2));
            uint64_t ov = (uint64_t(o_hi) << 32) | uint64_t(o_lo);
            bool take_min = (((int32_t(lane) ^ j2) > int32_t(lane)) == up_k);
            v = take_min ? ((v < ov) ? v : ov) : ((v > ov) ? v : ov);
        }
    }
    if (int32_t(lane) < cnt) arr[lane] = v;
}

inline void bitonic_sort_tg_u64(threadgroup uint64_t* buf, int32_t P2, uint32_t tid, uint32_t lane, uint32_t nt_step) {
    for (int32_t base = int32_t(tid & ~31u); base < P2; base += int32_t(nt_step)) {
        int32_t idx = base + int32_t(lane);
        uint64_t v = buf[idx];
        for (int32_t k2 = 2; k2 <= 32; k2 <<= 1) {
            bool up_k = ((idx & k2) == 0);
            for (int32_t j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
                uint32_t o_lo = simd_shuffle_xor(uint32_t(v & 0xFFFFFFFFull), uint16_t(j2));
                uint32_t o_hi = simd_shuffle_xor(uint32_t(v >> 32), uint16_t(j2));
                uint64_t ov = (uint64_t(o_hi) << 32) | uint64_t(o_lo);
                bool take_min = (((int32_t(lane) ^ j2) > int32_t(lane)) == up_k);
                v = take_min ? ((v < ov) ? v : ov) : ((v > ov) ? v : ov);
            }
        }
        buf[idx] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int32_t k2 = 64; k2 <= P2; k2 <<= 1) {
        for (int32_t j2 = k2 >> 1; j2 >= 32; j2 >>= 1) {
            for (int32_t i = int32_t(tid); i < P2; i += int32_t(nt_step)) {
                int32_t ix = i ^ j2;
                if (ix > i) {
                    uint64_t A = buf[i], Bv = buf[ix];
                    if ((A > Bv) == ((i & k2) == 0)) { buf[i] = Bv; buf[ix] = A; }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        bitonic_warp_sort(buf, P2, k2, tid, lane, nt_step);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline void process_stage2_item_256(
    uint32_t c, uint32_t bk_lo, float e1,
    uint32_t Cp, uint32_t M1, int32_t kS,
    int32_t cbits, uint32_t cmask, uint32_t cval,
    float4 xvc, float unit,
    float Mmin, float cut_work, float inv_T, float b_tail23,
    threadgroup const uint16_t* lo_st,
    threadgroup const uint16_t* sbk, threadgroup const uint16_t* sst,
    threadgroup const uint16_t* blist, threadgroup const uint32_t* E,
    threadgroup const float* bM,
    threadgroup atomic_uint* hist, threadgroup atomic_int* sc0,
    threadgroup uint64_t* buf, device uint64_t* spill
) {
    const float QINF = as_type<float>(0x7f800000u);
    const int32_t TOT_CAP = int32_t(BUF256 + SPILL256);
    const uint32_t c_prod = c * Cp;
    const uint16_t sl_a = lo_st[bk_lo];
    const uint16_t sl_b = lo_st[bk_lo + 1];
    const float e1_lb = (e1 + b_tail23) * 0.999999f;
    for (uint16_t sl = sl_a; sl < sl_b; sl++) {
        uint16_t s0 = sst[sl], s1 = sst[sl + 1];
        uint16_t j0_sl = blist[s0];
        if (bM[j0_sl] + e1_lb >= cut_work) continue;
        uint32_t bk = uint32_t(sbk[sl]);
        uint32_t u = (bk << uint32_t(kS)) | c;
        if (cbits > 0 && ((u & cmask) != cval)) continue;
        float best;
        if (s1 == s0 + 1u) {
            uint32_t w = m6_word(E[j0_sl] + c_prod, M1);
            best = bM[j0_sl] + m6_err_from_e1_xvc(w, e1, xvc, unit);
        } else {
            best = QINF;
            for (uint16_t q = s0; q < s1; q++) {
                uint16_t jj = blist[q];
                float Mj = bM[jj];
                if (Mj + e1_lb >= cut_work) break;
                uint32_t w = m6_word(E[jj] + c_prod, M1);
                float cst = Mj + m6_err_from_e1_xvc(w, e1, xvc, unit);
                if (cst < best) best = cst;
            }
        }
        if (best < cut_work) {
            if (inv_T > 0.0f) {
                float rel = best - Mmin;
                uint32_t bi = uint32_t(clamp(int32_t(rel * inv_T), 0, 255));
                atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
            }
            int32_t pos = atomic_fetch_add_explicit(sc0, 1, memory_order_relaxed);
            uint64_t kv = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
            if (pos < int32_t(BUF256)) buf[pos] = kv;
            else if (pos < TOT_CAP) spill[pos - int32_t(BUF256)] = kv;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: pm32_m6_k256 — 256-thread on-chip SRAM specialization (31,380 B ~30.64 KiB < 32 KiB)
//           0 mem_device barriers on the common path! Bit-exact parity with pm32_m6_k512 at K <= 256!
// ---------------------------------------------------------------------------
kernel void pm32_m6_k256(
    device const float*   X          [[buffer(0)]],
    device const int32_t* cstart     [[buffer(1)]],
    device const int32_t* cend       [[buffer(2)]],
    device uint32_t*      gl         [[buffer(3)]],
    device uint16_t*      gp         [[buffer(4)]],
    device int64_t*       states     [[buffer(5)]],
    device int32_t*       status     [[buffer(6)]],
    device float*         gc         [[buffer(7)]],
    device uint32_t*      bt_pool    [[buffer(8)]],
    constant Fast32Params& p         [[buffer(9)]],
    device uint64_t*      spill_pool [[buffer(10)]],
    device atomic_int*    work_q     [[buffer(11)]],
    uint32_t tid                     [[thread_index_in_threadgroup]],
    uint32_t lane                    [[thread_index_in_simdgroup]],
    uint32_t wid                     [[simdgroup_index_in_threadgroup]],
    uint32_t gid                     [[threadgroup_position_in_grid]],
    uint32_t num_groups              [[threadgroups_per_grid]]
) {
    (void)num_groups;
    const float QINF = as_type<float>(0x7f800000u);
    const int32_t B = p.B, n = p.n, kS = p.kS, LG = p.LG, LB = p.LB, K = p.K;
    const uint32_t R = 1u << uint32_t(kS);
    const uint32_t NBK = 1u << uint32_t(LB);
    const uint32_t M_SYMS = 1u << uint32_t(kS - 8);
    const uint32_t M1 = p.M1;
    const float centre = p.centre, unit = p.unit;
    const float vmin = (0.0f - centre) * unit;
    const float vmax = (255.0f - centre) * unit;
    const uint32_t LO_BITS = (kS < 16) ? uint32_t(min(16 - kS, LB)) : 0u;
    const uint32_t NLO = 1u << LO_BITS;
    const uint32_t HI_BITS = uint32_t(LB) - LO_BITS;
    const uint32_t LO_MASK = NLO - 1u;

    // Total on-chip TG SRAM: 31,380 B (~30.64 KiB < 32 KiB) — 100% on-chip 2048-entry candidate buffer!
    threadgroup uint64_t buf[BUF256];      // 16384 B on-chip!
    threadgroup uint32_t bG[256];          // 1024 B
    threadgroup float    bM[256];          // 1024 B
    threadgroup uint32_t E[256];           // 1024 B
    threadgroup uint16_t blist[256];       //  512 B (aliases bk_off[256] in Step 1!)
    threadgroup uint16_t sbk[256];         //  512 B
    threadgroup uint16_t sst[257];         //  514 B
    threadgroup uint16_t lo_st[257];       //  514 B
    threadgroup float    lo_mn[256];       // 1024 B
    threadgroup int32_t  pf_lo[257];       // 1028 B
    threadgroup uint32_t s2_ns_buf[256];   // 1024 B
    threadgroup uint16_t ro5[NRS];         //  512 B
    threadgroup float    tb5_b[NRS];       // 1024 B
    threadgroup float    tb5_e0[NRS];      // 1024 B
    threadgroup atomic_uint hist[NBIN];    // 1024 B
    threadgroup uint32_t sq_c[NW][32];     // 1024 B
    threadgroup float    sq_e1[NW][32];    // 1024 B
    threadgroup atomic_int sc[12];         //   48 B
    threadgroup float    sf[6];            //   24 B
    threadgroup int32_t  wofs[16];         //   64 B

    device uint32_t* bt_my = p.is_raw ? nullptr : (bt_pool + uint64_t(gid) * uint64_t(p.bt_stride_u32));
    device uint64_t* spill = spill_pool + uint64_t(gid) * uint64_t(p.spill_stride_u64);

    for (;;) {
        if (tid == 0) atomic_store_explicit(&sc[7], atomic_fetch_add_explicit(work_q, 1, memory_order_relaxed), memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t b = atomic_load_explicit(&sc[7], memory_order_relaxed);
        if (b >= B) break;
        const int32_t st = p.has_cstart ? cstart[b] : -1;
        const int32_t en = p.has_cend ? cend[b] : -1;
        const bool free0 = (st < 0);

        if (tid == 0) {
            atomic_store_explicit(&sc[2], free0 ? 0 : 1, memory_order_relaxed);
            sf[1] = free0 ? 0.22f : 1.0f;
            sf[2] = 1.0f;
            if (!free0) {
                bG[0] = uint32_t(st) & p.maskG;
                bM[0] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aborted = false;

        for (int32_t t = 0; t < n; t++) {
            const int32_t ph = (t + p.par0) & 3;
            const uint32_t Cp = phase_c(ph, p);
            const uint64_t xoff = (p.step_shift > 0)
                ? (uint64_t(b) * 64ull + uint64_t((t + p.step_shift) & 63)) * 4ull
                : (uint64_t(b) * uint64_t(n) + uint64_t(t)) * 4ull;
            const float4 xv = float4(X[xoff], X[xoff + 1], X[xoff + 2], X[xoff + 3]);
            const float4 xvc = xv + centre * unit;
            const bool f0 = free0 && (t == 0);
            const int32_t Kcur = atomic_load_explicit(&sc[2], memory_order_relaxed);

            const float dm1 = fmax(0.0f, fmax(vmin - xv.y, xv.y - vmax));
            const float dm2 = fmax(0.0f, fmax(vmin - xv.z, xv.z - vmax));
            const float dm3 = fmax(0.0f, fmax(vmin - xv.w, xv.w - vmax));
            const float b_tail23 = fma(dm3, dm3, dm2 * dm2);
            const float b_tail = fma(dm1, dm1, b_tail23);

            // Step 1: Sort 256 residues by b5_r in on-chip SRAM (0 mem_device barriers!)
            const uint32_t w_r = m6_word(tid * Cp, M1);
            const float d0_r = fma(-float(w_r & 255u), unit, xvc.x);
            const float e0_r = fma(d0_r, d0_r, 0.0f);
            const float b5_r = (e0_r + b_tail) * 0.999999f;
            const uint64_t key5 = (uint64_t(as_type<uint32_t>(b5_r)) << 32) | uint64_t(tid);
            buf[tid] = key5;
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);

            float s_min = simd_min(b5_r);
            float s_max = simd_max(b5_r);
            if (lane == 0) {
                wofs[wid] = as_type<int32_t>(s_min);
                wofs[8 + wid] = as_type<int32_t>(s_max);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (wid == 0) {
                float lo = (lane < NW) ? as_type<float>(wofs[lane]) : QINF;
                float hi = (lane < NW) ? as_type<float>(wofs[8 + lane]) : -QINF;
                lo = simd_min(lo);
                hi = simd_max(hi);
                if (lane == 0) { sf[4] = lo; sf[5] = hi; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const float b_lo = sf[4], b_hi = sf[5];
            uint32_t bin5 = 0u;
            if (b_hi > b_lo && b5_r > b_lo) {
                int32_t bi = int32_t((b5_r - b_lo) * (256.0f / (b_hi - b_lo)));
                bin5 = uint32_t(clamp(bi, 0, 255));
            }
            atomic_fetch_add_explicit(&hist[bin5], 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint32_t c5 = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                uint32_t ex = simd_prefix_exclusive_sum(c5);
                if (lane == 31) wofs[wid] = int32_t(ex + c5);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint32_t base_w = 0u;
                for (uint32_t w = 0; w < wid; w++) base_w += uint32_t(wofs[w]);
                uint32_t start5 = base_w + ex;
                blist[tid] = uint16_t(start5);
                atomic_store_explicit(&hist[tid], start5, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint32_t dst = atomic_fetch_add_explicit(&hist[bin5], 1u, memory_order_relaxed);
                buf[256u + dst] = uint64_t(tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint32_t lo5 = uint32_t(blist[bin5]);
                uint32_t hi5 = atomic_load_explicit(&hist[bin5], memory_order_relaxed);
                uint32_t rk = lo5;
                for (uint32_t q = lo5; q < hi5; q++) {
                    uint32_t other = uint32_t(buf[256u + q]);
                    if (buf[other] < key5) rk++;
                }
                ro5[rk] = uint16_t(tid);
                tb5_b[rk] = b5_r;
                tb5_e0[rk] = e0_r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2: Parallel NLO-bin bucket sort on bk_lo in on-chip SRAM (0 mem_device barriers!)
            if (!f0) {
                if (int32_t(tid) < Kcur) E[tid] = (bG[tid] << uint32_t(kS)) * Cp;
                if (tid < NLO) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int32_t(tid) < Kcur) {
                    uint32_t bl = (bG[tid] & (NBK - 1u)) & LO_MASK;
                    atomic_fetch_add_explicit(&hist[bl], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup uint32_t* s2_cnt = &sq_c[0][0];
                threadgroup uint32_t* s2_off = (threadgroup uint32_t*)&sq_e1[0][0];
                if (tid < NLO) {
                    uint32_t c = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                    s2_cnt[tid] = c;
                    uint32_t ex = simd_prefix_exclusive_sum(c);
                    if (lane == 31) wofs[wid] = int32_t(ex + c);
                    s2_off[tid] = ex;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < NLO) {
                    uint32_t add_w = 0u;
                    for (uint32_t w = 0u; w < wid; w++) add_w += uint32_t(wofs[w]);
                    uint32_t off = s2_off[tid] + add_w;
                    s2_off[tid] = off;
                    atomic_store_explicit(&hist[tid], off, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (int32_t(tid) < Kcur) {
                    uint32_t bk = bG[tid] & (NBK - 1u);
                    uint32_t bl = bk & LO_MASK;
                    uint32_t bh = bk >> LO_BITS;
                    uint32_t pos = atomic_fetch_add_explicit(&hist[bl], 1u, memory_order_relaxed);
                    buf[pos] = (uint64_t(bh) << 32) | uint64_t(tid);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < NLO) {
                    uint32_t off = s2_off[tid], c = s2_cnt[tid];
                    if (c > 1u && c <= 16u) sort_small16_tg_u64(buf + off, int32_t(c));
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t b_i = wid; b_i < NLO; b_i += NW) {
                    uint32_t c = s2_cnt[b_i];
                    if (c > 16u && c <= 32u) warp_bitonic_sort32_tg_u64(buf + s2_off[b_i], int32_t(c), lane);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint32_t b_i = 0u; b_i < NLO; b_i++) {
                    uint32_t c = s2_cnt[b_i];
                    if (c > 32u) {
                        uint32_t off = s2_off[b_i];
                        int32_t P2b = 64; while (P2b < int32_t(c)) P2b <<= 1;
                        // Use upper half of buf[512..768] as on-chip bitonic scratch (c <= Kcur <= 256!)
                        threadgroup uint64_t* tmp_b = buf + 512u;
                        for (int32_t k = int32_t(tid); k < P2b; k += int32_t(NT)) tmp_b[k] = (k < int32_t(c)) ? buf[off + uint32_t(k)] : ~0ull;
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        bitonic_sort_tg_u64(tmp_b, P2b, tid, lane, NT);
                        for (int32_t k = int32_t(tid); k < int32_t(c); k += int32_t(NT)) buf[off + uint32_t(k)] = tmp_b[k];
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                if (int32_t(tid) < Kcur) blist[tid] = uint16_t(buf[tid] & 0xFFFFull);
                threadgroup uint32_t* s2_ns = s2_ns_buf;
                if (tid < NLO) {
                    uint32_t off = s2_off[tid], c = s2_cnt[tid];
                    uint32_t ns = 0u;
                    uint32_t prev_bh = 0xFFFFFFFFu;
                    for (uint32_t k = 0u; k < c; k++) {
                        uint32_t bh = uint32_t(buf[off + k] >> 32);
                        if (k == 0u || bh != prev_bh) { ns++; prev_bh = bh; }
                    }
                    uint32_t ex = simd_prefix_exclusive_sum(ns);
                    if (lane == 31) wofs[wid] = int32_t(ex + ns);
                    s2_ns[tid] = ex;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < NLO) {
                    uint32_t add_w = 0u;
                    for (uint32_t w = 0u; w < wid; w++) add_w += uint32_t(wofs[w]);
                    uint32_t sl_base = s2_ns[tid] + add_w;
                    lo_st[tid] = uint16_t(sl_base);
                    uint32_t off = s2_off[tid], c = s2_cnt[tid];
                    uint32_t sl = sl_base;
                    uint32_t prev_bh = 0xFFFFFFFFu;
                    float mn = QINF;
                    for (uint32_t k = 0u; k < c; k++) {
                        uint64_t kv = buf[off + k];
                        uint32_t bh = uint32_t(kv >> 32);
                        if (k == 0u || bh != prev_bh) {
                            sbk[sl] = uint16_t((bh << LO_BITS) | tid);
                            sst[sl] = uint16_t(off + k);
                            mn = fmin(mn, bM[uint32_t(kv & 0xFFFFull)]);
                            sl++;
                            prev_bh = bh;
                        }
                    }
                    lo_mn[tid] = mn;
                    if (tid == NLO - 1u) {
                        lo_st[NLO] = uint16_t(sl);
                        sst[sl] = uint16_t(Kcur);
                        atomic_store_explicit(&sc[1], int32_t(sl), memory_order_relaxed);
                        sf[0] = bM[0];
                    }
                }
            } else if (tid == 0) {
                atomic_store_explicit(&sc[1], 0, memory_order_relaxed);
                sf[0] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int32_t nslots = atomic_load_explicit(&sc[1], memory_order_relaxed);
            const float Mmin = sf[0];
            const bool cend_t = (en >= 0) && (t == n - 1);
            const int32_t cdd = n - 1 - t;
            const int32_t cbits = (en >= 0 && cdd >= 1) ? (LG - cdd * kS) : 0;
            const uint32_t cmask = (cbits > 0) ? ((cbits >= 32) ? 0xFFFFFFFFu : ((1u << uint32_t(cbits)) - 1u)) : 0u;
            const uint32_t cval = (cbits > 0) ? ((uint32_t(en) >> uint32_t(cdd * kS)) & cmask) : 0u;

            if (tid == 0) {
                sf[3] = sf[1 + (t & 1)];
                atomic_store_explicit(&sc[3], 0, memory_order_relaxed);
                atomic_store_explicit(&sc[4], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 3: L11 2-weight SIMD-compacted Stage-1 -> Stage-2 + L46 mid-pass tightening!
            const int32_t TOT_CAP = int32_t(BUF256 + SPILL256);
            if (!f0 && !cend_t && cbits >= kS) {
                if (tid == 0) atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t c_fix = cval & (R - 1u);
                const uint32_t c_prod = c_fix * Cp;
                const int32_t bk_cbits = cbits - kS;
                const uint32_t bk_cmask = (bk_cbits > 0) ? ((1u << uint32_t(bk_cbits)) - 1u) : 0u;
                const uint32_t bk_cval = (bk_cbits > 0) ? ((cval >> uint32_t(kS)) & bk_cmask) : 0u;
                if (int32_t(tid) < nslots) {
                    uint32_t bk = uint32_t(sbk[tid]);
                    if (bk_cbits == 0 || ((bk & bk_cmask) == bk_cval)) {
                        uint32_t u = (bk << uint32_t(kS)) | c_fix;
                        uint16_t s0 = sst[tid], s1 = sst[tid + 1u];
                        float best = QINF;
                        for (uint16_t q = s0; q < s1; q++) {
                            uint16_t jj = blist[q];
                            float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                            if (cst < best) best = cst;
                        }
                        if (best < QINF) {
                            int32_t pos = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                            buf[pos] = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else for (int32_t pass = 0; pass < 24; pass++) {
                const float T = sf[3];
                const float cut_abs = Mmin + T;
                const float inv_T = (T < 1e30f && T > 0.0f) ? (256.0f / T) : 0.0f;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                if (tid == 0) {
                    atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                    atomic_store_explicit(&sc[8], as_type<int32_t>(cut_abs), memory_order_relaxed);
                    atomic_store_explicit(&sc[9], K + 64, memory_order_relaxed);
                    atomic_store_explicit(&sc[10], 0, memory_order_relaxed);
                }

                if (!f0) {
                    if (tid < NLO) {
                        int32_t nr = 0;
                        if (lo_st[tid] < lo_st[tid + 1]) {
                            float lim = cut_abs - lo_mn[tid];
                            if (lim > tb5_b[0]) {
                                int32_t lo = 0, hi = int32_t(NRS);
                                while (lo < hi) {
                                    int32_t mid = (lo + hi) >> 1;
                                    if (tb5_b[mid] < lim) lo = mid + 1;
                                    else hi = mid;
                                }
                                nr = lo;
                            }
                        }
                        int32_t ex = simd_prefix_exclusive_sum(nr);
                        if (lane == 31) wofs[wid] = ex + nr;
                        pf_lo[tid] = ex;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < NLO) {
                        int32_t add_w = 0;
                        for (uint32_t w = 0u; w < wid; w++) add_w += wofs[w];
                        int32_t ex_tot = pf_lo[tid] + add_w;
                        pf_lo[tid] = ex_tot;
                        if (tid == NLO - 1u) {
                            int32_t nr_last = 0;
                            if (lo_st[tid] < lo_st[tid + 1]) {
                                float lim = cut_abs - lo_mn[tid];
                                if (lim > tb5_b[0]) {
                                    int32_t lo = 0, hi = int32_t(NRS);
                                    while (lo < hi) {
                                        int32_t mid = (lo + hi) >> 1;
                                        if (tb5_b[mid] < lim) lo = mid + 1;
                                        else hi = mid;
                                    }
                                    nr_last = lo;
                                }
                            }
                            pf_lo[NLO] = ex_tot + nr_last;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const int32_t tot_pairs = pf_lo[NLO];
                    if (cend_t) {
                        if (tid == 0) {
                            uint32_t target_u = uint32_t(en) & p.maskG;
                            uint32_t bk_t = target_u >> uint32_t(kS);
                            uint32_t c_t = target_u & (R - 1u);
                            uint32_t bl_t = bk_t & LO_MASK;
                            int32_t lo = int32_t(lo_st[bl_t]), hi = int32_t(lo_st[bl_t + 1]) - 1;
                            if (lo <= hi) {
                                while (lo < hi) {
                                    int32_t mid = (lo + hi) >> 1;
                                    if (uint32_t(sbk[mid]) < bk_t) lo = mid + 1;
                                    else hi = mid;
                                }
                                if (uint32_t(sbk[lo]) == bk_t) {
                                    uint16_t s0 = sst[lo], s1 = sst[lo + 1];
                                    uint32_t c_prod = c_t * Cp;
                                    float best = QINF;
                                    for (uint16_t q = s0; q < s1; q++) {
                                        uint16_t jj = blist[q];
                                        float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                                        if (cst < best) best = cst;
                                    }
                                    if (best < QINF) {
                                        buf[0] = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(target_u);
                                        atomic_store_explicit(&sc[0], 1, memory_order_relaxed);
                                    }
                                }
                            }
                        }
                    } else if (cbits == 8 && kS == 12) {
                        const int32_t tot_w = nslots * 16;
                        for (int32_t wi = int32_t(tid); wi < tot_w; wi += int32_t(NT)) {
                            uint32_t sl = uint32_t(wi >> 4);
                            uint32_t m = uint32_t(wi & 15);
                            uint32_t c_fix = cval | (m << 8u);
                            uint32_t bk = uint32_t(sbk[sl]);
                            uint32_t u = (bk << 12u) | c_fix;
                            uint32_t c_prod = c_fix * Cp;
                            uint16_t s0 = sst[sl], s1 = sst[sl + 1u];
                            float best = QINF;
                            for (uint16_t q = s0; q < s1; q++) {
                                uint16_t jj = blist[q];
                                float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                                if (cst < best) best = cst;
                            }
                            if (best < cut_abs) {
                                if (inv_T > 0.0f) {
                                    float rel = best - Mmin;
                                    uint32_t bi = uint32_t(clamp(int32_t(rel * inv_T), 0, 255));
                                    atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
                                }
                                int32_t pos = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                                uint64_t kv = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(u);
                                if (pos < int32_t(BUF256)) buf[pos] = kv;
                                else if (pos < TOT_CAP) spill[pos - int32_t(BUF256)] = kv;
                            }
                        }
                    } else {
                        const int32_t tot_syms = tot_pairs * int32_t(M_SYMS);
                        const int32_t tot_pad = ((tot_syms + int32_t(NT) - 1) / int32_t(NT)) * int32_t(NT);
                        uint32_t q_len = 0u;
                        float cut_work = cut_abs;
                        const bool use_l46 = (inv_T > 0.0f);
                        const uint32_t m_sh = uint32_t(kS - 8);
                        const uint32_t m_msk = M_SYMS - 1u;
                        const int32_t my_pf0 = (lane < NLO) ? pf_lo[lane] : 0x7FFFFFFF;
                        const int32_t my_pf1 = (lane + 32u < NLO) ? pf_lo[lane + 32u] : 0x7FFFFFFF;
                        const float my_lmn0 = (lane < NLO) ? lo_mn[lane] : QINF;
                        const float my_lmn1 = (lane + 32u < NLO) ? lo_mn[lane + 32u] : QINF;

                        for (int32_t si = int32_t(tid); si < tot_pad; si += int32_t(NT)) {
                            uint32_t lo0 = 0u;
                            int32_t pf0_v = 0;
                            float lmn0_v = QINF;
                            bool same_lo = false;
                            if (NLO <= 64u) {
                                const int32_t si_base = si - int32_t(lane);
                                const int32_t pi0 = (si_base < tot_syms) ? (si_base >> m_sh) : 0;
                                const int32_t pi31 = (si_base + 31 < tot_syms) ? ((si_base + 31) >> m_sh) : pi0;
                                const uint32_t bm0 = uint32_t(uint64_t(simd_ballot(my_pf0 <= pi0)));
                                const uint32_t bm1 = uint32_t(uint64_t(simd_ballot(my_pf1 <= pi0)));
                                lo0 = popcount(bm0) + popcount(bm1) - 1u;
                                const uint32_t lo_next = lo0 + 1u;
                                const int32_t next_pf = (lo_next < NLO)
                                    ? ((lo_next < 32u) ? simd_shuffle(my_pf0, uint16_t(lo_next)) : simd_shuffle(my_pf1, uint16_t(lo_next - 32u)))
                                    : 0x7FFFFFFF;
                                pf0_v = (lo0 < 32u) ? simd_shuffle(my_pf0, uint16_t(lo0)) : simd_shuffle(my_pf1, uint16_t(lo0 - 32u));
                                lmn0_v = (lo0 < 32u) ? simd_shuffle(my_lmn0, uint16_t(lo0)) : simd_shuffle(my_lmn1, uint16_t(lo0 - 32u));
                                same_lo = (pi31 < next_pf);
                            }

                            bool surv = false;
                            uint32_t c_val = 0u, bk_lo_v = 0u;
                            float e1_val = 0.0f;
                            if (si < tot_syms) {
                                const int32_t pi = si >> m_sh;
                                const uint32_t m = uint32_t(si) & m_msk;
                                int32_t pf_base;
                                float lmn_v;
                                if (NLO <= 64u) {
                                    if (same_lo) {
                                        bk_lo_v = lo0;
                                        pf_base = pf0_v;
                                        lmn_v = lmn0_v;
                                    } else {
                                        uint32_t lo = lo0;
                                        while (lo + 1u < NLO && pf_lo[lo + 1u] <= pi) lo++;
                                        bk_lo_v = lo;
                                        pf_base = pf_lo[lo];
                                        lmn_v = lo_mn[lo];
                                    }
                                } else {
                                    uint32_t lo = 0u, hi = NLO;
                                    while (lo + 1u < hi) {
                                        uint32_t mid = (lo + hi) >> 1u;
                                        if (pf_lo[mid] <= pi) lo = mid; else hi = mid;
                                    }
                                    bk_lo_v = lo;
                                    pf_base = pf_lo[lo];
                                    lmn_v = lo_mn[lo];
                                }
                                const int32_t rk = pi - pf_base;
                                const uint32_t r = uint32_t(ro5[rk]);
                                const float e0_v = tb5_e0[rk];
                                c_val = r + (m << 8);
                                uint32_t r1_lo = ((bk_lo_v << uint32_t(kS)) | c_val) * Cp;
                                uint32_t w_lo = m6_word(r1_lo, M1);
                                float d1 = fma(-float((w_lo >> 8) & 255u), unit, xvc.y);
                                e1_val = fma(d1, d1, e0_v);
                                surv = (lmn_v + (e1_val + b_tail23) * 0.999999f < cut_work);
                            }

                            uint32_t s_bm = uint32_t(uint64_t(simd_ballot(surv)));
                            uint32_t s_off = popcount(s_bm & ((1u << lane) - 1u));
                            uint32_t s_tot = popcount(s_bm);

                            if (q_len + s_tot >= 32u) {
                                uint32_t rem = 32u - q_len;
                                if (surv && s_off < rem) {
                                    sq_c[wid][q_len + s_off] = (bk_lo_v << 16) | c_val;
                                    sq_e1[wid][q_len + s_off] = e1_val;
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                uint32_t pk = sq_c[wid][lane];
                                process_stage2_item_256(
                                    pk & 0xFFFFu, pk >> 16, sq_e1[wid][lane],
                                    Cp, M1, kS, cbits, cmask, cval, xvc, unit,
                                    Mmin, cut_work, inv_T, b_tail23,
                                    lo_st, sbk, sst, blist, E, bM, hist, &sc[0], buf, spill
                                );
                                if (use_l46) {
                                    int32_t c_n = 0, c_tr = 0;
                                    if (lane == 0) {
                                        c_n = atomic_load_explicit(&sc[0], memory_order_relaxed);
                                        c_tr = atomic_load_explicit(&sc[9], memory_order_relaxed);
                                    }
                                    if (simd_shuffle((c_n >= c_tr) ? 1 : 0, 0)) {
                                        int32_t won = 0;
                                        if (lane == 0) {
                                            int32_t z = 0;
                                            won = atomic_compare_exchange_weak_explicit(&sc[10], &z, 1, memory_order_relaxed, memory_order_relaxed) ? 1 : 0;
                                        }
                                        if (simd_shuffle(won, 0)) {
                                            uint32_t acc = 0u, eb = 255u;
                                            for (uint32_t b0 = 0u; b0 < 256u; b0 += 32u) {
                                                uint32_t hv = atomic_load_explicit(&hist[b0 + lane], memory_order_relaxed);
                                                uint32_t inc = simd_prefix_inclusive_sum(hv);
                                                uint32_t hb = uint32_t(uint64_t(simd_ballot(int32_t(acc + inc) >= K)));
                                                if (hb) { eb = b0 + ctz(hb); break; }
                                                acc += simd_shuffle(inc, 31);
                                            }
                                            if (lane == 0) {
                                                if (eb < 255u) {
                                                    float new_cut = Mmin + T * (float(eb + 1u) / 256.0f) * 1.00001f;
                                                    atomic_fetch_min_explicit(&sc[8], as_type<int32_t>(new_cut), memory_order_relaxed);
                                                }
                                                atomic_fetch_add_explicit(&sc[9], 128, memory_order_relaxed);
                                                atomic_store_explicit(&sc[10], 0, memory_order_relaxed);
                                            }
                                        }
                                    }
                                    int32_t cw_i = 0;
                                    if (lane == 0) cw_i = atomic_load_explicit(&sc[8], memory_order_relaxed);
                                    cut_work = as_type<float>(simd_shuffle(cw_i, 0));
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                if (surv && s_off >= rem) {
                                    sq_c[wid][s_off - rem] = (bk_lo_v << 16) | c_val;
                                    sq_e1[wid][s_off - rem] = e1_val;
                                }
                                q_len = q_len + s_tot - 32u;
                            } else {
                                if (surv) {
                                    sq_c[wid][q_len + s_off] = (bk_lo_v << 16) | c_val;
                                    sq_e1[wid][q_len + s_off] = e1_val;
                                }
                                q_len += s_tot;
                            }
                        }
                        if (q_len > 0u) {
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            if (lane < q_len) {
                                uint32_t pk = sq_c[wid][lane];
                                process_stage2_item_256(
                                    pk & 0xFFFFu, pk >> 16, sq_e1[wid][lane],
                                    Cp, M1, kS, cbits, cmask, cval, xvc, unit,
                                    Mmin, cut_work, inv_T, b_tail23,
                                    lo_st, sbk, sst, blist, E, bM, hist, &sc[0], buf, spill
                                );
                            }
                        }
                    }
                } else {
                    const uint32_t n_b0 = 1u << uint32_t(LG - kS);
                    const uint32_t n_m = 1u << uint32_t(kS - 8);
                    const uint32_t total = n_b0 * n_m;
                    for (int32_t r0 = 0; r0 < 256; r0 += 32) {
                        if (tb5_b[r0] >= cut_abs) break;
                        const int32_t rk = r0 + int32_t(lane);
                        const float b5_v = tb5_b[rk];
                        const bool r_ok = (b5_v < cut_abs);
                        const uint32_t r = uint32_t(ro5[rk]);
                        const float e0_v = tb5_e0[rk];
                        const uint32_t base_r = r * Cp;
                        for (uint32_t idx = wid; idx < total; idx += NW) {
                            uint32_t u = (idx << 8) | r;
                            bool hit = false;
                            float cst = QINF;
                            if (r_ok && (cbits == 0 || ((u & cmask) == cval))) {
                                uint32_t w = m6_word((idx << 8) * Cp + base_r, M1);
                                float d1 = fma(-float((w >> 8) & 255u), unit, xvc.y);
                                float e1 = fma(d1, d1, e0_v);
                                if ((e1 + b_tail23) * 0.999999f < cut_abs) {
                                    cst = m6_err_from_e1_xvc(w, e1, xvc, unit);
                                    hit = (cst < cut_abs);
                                }
                            }
                            uint32_t bm = uint32_t(uint64_t(simd_ballot(hit)));
                            if (bm) {
                                uint32_t nh = popcount(bm);
                                int32_t bw = 0;
                                if (lane == 0) bw = atomic_fetch_add_explicit(&sc[0], int32_t(nh), memory_order_relaxed);
                                bw = simd_shuffle(bw, 0);
                                if (hit) {
                                    int32_t pos = bw + int32_t(popcount(bm & ((1u << lane) - 1u)));
                                    uint64_t kv = (uint64_t(as_type<uint32_t>(cst)) << 32) | uint64_t(u);
                                    if (pos < int32_t(BUF256)) buf[pos] = kv;
                                    else if (pos < TOT_CAP) spill[pos - int32_t(BUF256)] = kv;
                                    if (inv_T > 0.0f) {
                                        uint32_t bi = uint32_t(clamp(int32_t((cst - Mmin) * inv_T), 0, 255));
                                        atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
                                    }
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0) {
                    int32_t cnt = atomic_load_explicit(&sc[0], memory_order_relaxed);
                    if (cnt <= TOT_CAP && (cnt >= K || T >= 1e30f || cend_t)) {
                        atomic_store_explicit(&sc[3], 1, memory_order_relaxed);
                        if (cnt > int32_t(BUF256) && inv_T > 0.0f) {
                            uint32_t acc = 0u;
                            int32_t b_cut = 255;
                            for (int32_t bi = 0; bi < 256; bi++) {
                                acc += atomic_load_explicit(&hist[bi], memory_order_relaxed);
                                if (int32_t(acc) >= K) { b_cut = bi; break; }
                            }
                            if (int32_t(acc) <= int32_t(BUF256)) {
                                sf[4] = Mmin + T * (float(b_cut + 1) / 256.0f) * 1.00001f;
                                atomic_store_explicit(&sc[4], int32_t(acc), memory_order_relaxed);
                            } else {
                                if (pass == 23) { status[b] = -100000 - t; atomic_store_explicit(&sc[3], -1, memory_order_relaxed); }
                                else { float scale = float(b_cut + 1) / 256.0f; if (b_cut == 255) scale = 0.5f; sf[3] = fmax(T * scale, 1e-7f); atomic_store_explicit(&sc[3], 0, memory_order_relaxed); }
                            }
                        } else if (cnt > int32_t(BUF256)) { sf[3] = 1.0f; atomic_store_explicit(&sc[3], 0, memory_order_relaxed); }
                        else atomic_store_explicit(&sc[4], 0, memory_order_relaxed);
                    } else if (cnt > TOT_CAP) {
                        if (pass == 23) { status[b] = -100000 - t; atomic_store_explicit(&sc[3], -1, memory_order_relaxed); }
                        else if (inv_T > 0.0f) {
                            uint32_t acc = 0u; int32_t b_cut = 255;
                            for (int32_t bi = 0; bi < 256; bi++) { acc += atomic_load_explicit(&hist[bi], memory_order_relaxed); if (int32_t(acc) >= K) { b_cut = bi; break; } }
                            float scale = float(b_cut + 1) / 256.0f; if (b_cut == 255) scale = 0.5f; sf[3] = fmax(T * scale, 1e-7f);
                        } else sf[3] = 1.0f;
                    } else {
                        if (pass == 23) { atomic_store_explicit(&sc[3], 1, memory_order_relaxed); atomic_store_explicit(&sc[4], 0, memory_order_relaxed); }
                        else sf[3] = (T >= 1e10f) ? QINF : fmax(T * 1.85f, 1e-3f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int32_t done_f = atomic_load_explicit(&sc[3], memory_order_relaxed);
                if (done_f != 0) { if (done_f < 0) aborted = true; break; }
            }
            if (aborted) break;

            int32_t cnt = atomic_load_explicit(&sc[0], memory_order_relaxed);
            const int32_t do_gather = atomic_load_explicit(&sc[4], memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (do_gather > 0) {
                // Rare spill path: only time device memory is touched!
                threadgroup_barrier(mem_flags::mem_device);
                const uint32_t cut_u32 = as_type<uint32_t>(sf[4]);
                if (tid == 0) atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int32_t i = int32_t(tid); i < cnt; i += int32_t(NT)) {
                    uint64_t kv = (i < int32_t(BUF256)) ? buf[i] : spill[i - int32_t(BUF256)];
                    if (uint32_t(kv >> 32) <= cut_u32) {
                        int32_t dst = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                        if (dst < int32_t(BUF256)) spill[SPILL256 + uint32_t(dst)] = kv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                int32_t nkeep = min(atomic_load_explicit(&sc[0], memory_order_relaxed), int32_t(BUF256));
                for (int32_t i = int32_t(tid); i < nkeep; i += int32_t(NT)) buf[i] = spill[SPILL256 + uint32_t(i)];
                threadgroup_barrier(mem_flags::mem_threadgroup);
                cnt = nkeep;
            }

            // Step 4: 100% ON-CHIP 256-bin bucket-radix top-K using 8 VGPRs (ZERO mem_device fences!)
            if (cnt > 1) {
                uint64_t k_reg[8];
                uint32_t l_mn = 0xFFFFFFFFu, l_mx = 0u;
                const int32_t n_reg = (cnt + int32_t(NT) - 1) / int32_t(NT);
                for (int32_t r = 0; r < n_reg && r < 8; r++) {
                    int32_t idx = r * int32_t(NT) + int32_t(tid);
                    if (idx < cnt) {
                        uint64_t kv = buf[idx];
                        k_reg[r] = kv;
                        uint32_t hi = uint32_t(kv >> 32);
                        l_mn = min(l_mn, hi);
                        l_mx = max(l_mx, hi);
                    }
                }
                l_mn = simd_min(l_mn);
                l_mx = simd_max(l_mx);
                if (lane == 0) { wofs[wid] = int32_t(l_mn); wofs[8u + wid] = int32_t(l_mx); }
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0) {
                    uint32_t gm = (lane < NW) ? uint32_t(wofs[lane]) : 0xFFFFFFFFu;
                    uint32_t gx = (lane < NW) ? uint32_t(wofs[8u + lane]) : 0u;
                    gm = simd_min(gm); gx = simd_max(gx);
                    if (lane == 0) { wofs[0] = int32_t(gm); wofs[1] = int32_t(gx); }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t mn_u = uint32_t(wofs[0]), mx_u = uint32_t(wofs[1]);
                const uint32_t span = mx_u - mn_u;
                if (span == 0u) {
                    int32_t P2 = 64; while (P2 < cnt) P2 <<= 1;
                    for (int32_t i = cnt + int32_t(tid); i < P2; i += int32_t(NT)) buf[i] = ~0ull;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    bitonic_sort_tg_u64(buf, P2, tid, lane, NT);
                } else {
                    const uint32_t sh_r = (span <= 255u) ? 0u : max(0u, (32u - clz(span)) - 8u);
                    for (int32_t r = 0; r < n_reg && r < 8; r++) {
                        if (r * int32_t(NT) + int32_t(tid) < cnt) {
                            uint32_t bi = min(255u, (uint32_t(k_reg[r] >> 32) - mn_u) >> sh_r);
                            atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    threadgroup uint32_t* r_off = (threadgroup uint32_t*)tb5_b;
                    threadgroup uint32_t* r_cnt = (threadgroup uint32_t*)tb5_e0;
                    const uint32_t my_c = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                    r_cnt[tid] = my_c;
                    const uint32_t w_ex = simd_prefix_exclusive_sum(my_c);
                    if (lane == 31) wofs[wid] = int32_t(w_ex + my_c);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0) {
                        uint32_t wv = (lane < NW) ? uint32_t(wofs[lane]) : 0u;
                        uint32_t wx = simd_prefix_exclusive_sum(wv);
                        if (lane < NW) wofs[lane] = int32_t(wx);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint32_t my_off = w_ex + uint32_t(wofs[wid]);
                    r_off[tid] = my_off;
                    atomic_store_explicit(&hist[tid], my_off, memory_order_relaxed);
                    const uint32_t need_k = uint32_t(min(cnt, K));
                    const bool is_cut = (my_off < need_k) && (my_off + my_c >= need_k);
                    if (tid == 0) wofs[8] = 255;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (is_cut) wofs[8] = int32_t(tid);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint32_t cut_bin = uint32_t(wofs[8]);
                    // Scatter in-place from VGPR k_reg[0..7] back into on-chip buf[0..cnt_le)!
                    for (int32_t r = 0; r < n_reg && r < 8; r++) {
                        if (r * int32_t(NT) + int32_t(tid) < cnt) {
                            uint32_t bi = min(255u, (uint32_t(k_reg[r] >> 32) - mn_u) >> sh_r);
                            if (bi <= cut_bin) {
                                uint32_t dst = atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
                                buf[dst] = k_reg[r];
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid <= cut_bin) {
                        uint32_t c = r_cnt[tid];
                        if (c > 1u && c <= 16u) sort_small16_tg_u64(buf + r_off[tid], int32_t(c));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint32_t bi = wid; bi <= cut_bin; bi += NW) {
                        uint32_t c = r_cnt[bi];
                        if (c > 16u && c <= 32u) warp_bitonic_sort32_tg_u64(buf + r_off[bi], int32_t(c), lane);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint32_t bi = 0u; bi <= cut_bin; bi++) {
                        uint32_t c = r_cnt[bi];
                        if (c > 32u) {
                            uint32_t off = r_off[bi];
                            int32_t P2b = 64; while (P2b < int32_t(c)) P2b <<= 1;
                            for (int32_t k = int32_t(tid); k < P2b; k += int32_t(NT)) spill[k] = (k < int32_t(c)) ? buf[off + uint32_t(k)] : ~0ull;
                            threadgroup_barrier(mem_flags::mem_device);
                            bitonic_sort_dev_u64(spill, P2b, tid, lane, NT);
                            for (int32_t k = int32_t(tid); k < int32_t(c); k += int32_t(NT)) buf[off + uint32_t(k)] = spill[k];
                            threadgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
            }

            const int32_t Kn = (cnt < K) ? cnt : K;
            if (int32_t(tid) < K) {
                uint32_t u_out = 0xFFFFFFFFu, par = 0u;
                if (int32_t(tid) < Kn) {
                    u_out = uint32_t(buf[tid] & 0xFFFFFFFFull);
                    if (!f0) {
                        uint32_t bk = u_out >> uint32_t(kS), c = u_out & (R - 1u);
                        uint32_t bl = bk & LO_MASK;
                        int32_t lo = int32_t(lo_st[bl]), hi = int32_t(lo_st[bl + 1]) - 1;
                        while (lo < hi) { int32_t mid = (lo + hi) >> 1; if (uint32_t(sbk[mid]) < bk) lo = mid + 1; else hi = mid; }
                        uint16_t s0 = sst[lo], s1 = sst[lo + 1];
                        if (s1 == s0 + 1u) par = uint32_t(blist[s0]);
                        else {
                            uint32_t c_prod = c * Cp; float best = QINF; uint32_t best_j = 0xFFFFFFFFu;
                            for (uint16_t q = s0; q < s1; q++) {
                                uint32_t jj = uint32_t(blist[q]);
                                float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                                if (cst < best || (cst == best && jj < best_j)) { best = cst; best_j = jj; }
                            }
                            par = best_j;
                        }
                    }
                }
                if (p.is_raw) { const uint64_t o = (uint64_t(b) * uint64_t(n) + uint64_t(t)) * uint64_t(K) + uint64_t(tid); gl[o] = u_out; gp[o] = uint16_t(par); }
                else { const uint64_t o = uint64_t(t) * uint64_t(K) + uint64_t(tid); bt_my[o] = (int32_t(tid) < Kn) ? ((par << uint32_t(LG)) | (u_out & p.maskG)) : 0xFFFFFFFFu; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (int32_t(tid) < Kn) {
                bG[tid] = uint32_t(buf[tid] & 0xFFFFFFFFull) & p.maskG;
                bM[tid] = as_type<float>(uint32_t(buf[tid] >> 32));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                atomic_store_explicit(&sc[2], Kn, memory_order_relaxed);
                if (Kn > 0) {
                    float step_span = bM[Kn - 1] - Mmin;
                    float nxt_T = (t == 0) ? fmax(step_span * 1.65f, 0.55f) : fmax(step_span * 1.38f, 1e-4f);
                    sf[1 + (t & 1)] = nxt_T;
                    if (t == 0) sf[2] = nxt_T;
                } else status[b] = -1 - t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (atomic_load_explicit(&sc[2], memory_order_relaxed) == 0) { aborted = true; break; }
        }

        if (!aborted) {
            const int32_t Kfin = atomic_load_explicit(&sc[2], memory_order_relaxed);
            if (p.is_raw) {
                if (int32_t(tid) < K) gc[uint64_t(b) * uint64_t(K) + uint64_t(tid)] = (int32_t(tid) < Kfin) ? bM[tid] : QINF;
            } else if (tid == 0) {
                uint32_t cur_j = 0u;
                for (int32_t t = n - 1; t >= 0; t--) { uint32_t w = bt_my[uint64_t(t) * uint64_t(K) + uint64_t(cur_j)]; uint32_t u = w & p.maskG; cur_j = w >> uint32_t(LG); buf[t] = uint64_t(u); }
                uint32_t prev = (st >= 0) ? (uint32_t(st) & p.maskG) : (uint32_t(buf[0]) >> uint32_t(kS));
                for (int32_t t = 0; t < n; t++) { uint32_t ut = uint32_t(buf[t]); uint32_t s = ((prev << uint32_t(kS)) | (ut & (R - 1u))) & p.maskL; states[uint64_t(b) * uint64_t(n) + uint64_t(t)] = int64_t(uint64_t(s)); prev = ut; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void pm32_m6_k512(
    device const float*   X          [[buffer(0)]],
    device const int32_t* cstart     [[buffer(1)]],
    device const int32_t* cend       [[buffer(2)]],
    device uint32_t*      gl         [[buffer(3)]],
    device uint16_t*      gp         [[buffer(4)]],
    device int64_t*       states     [[buffer(5)]],
    device int32_t*       status     [[buffer(6)]],
    device float*         gc         [[buffer(7)]],
    device uint32_t*      bt_pool    [[buffer(8)]],
    constant Fast32Params& p         [[buffer(9)]],
    device uint64_t*      spill_pool [[buffer(10)]],
    device uint64_t*      buf_pool   [[buffer(11)]],
    device atomic_int*    work_q     [[buffer(12)]],
    uint32_t tid                     [[thread_index_in_threadgroup]],
    uint32_t lane                    [[thread_index_in_simdgroup]],
    uint32_t wid                     [[simdgroup_index_in_threadgroup]],
    uint32_t gid                     [[threadgroup_position_in_grid]],
    uint32_t num_groups              [[threadgroups_per_grid]]
) {
    (void)num_groups;
    const float QINF = as_type<float>(0x7f800000u);
    const int32_t B = p.B, n = p.n, kS = p.kS, LG = p.LG, LB = p.LB, K = p.K;
    const uint32_t R = 1u << uint32_t(kS);
    const uint32_t NBK = 1u << uint32_t(LB);
    const uint32_t M_SYMS = 1u << uint32_t(kS - 8);
    const uint32_t M1 = p.M1;
    const float centre = p.centre, unit = p.unit;
    const float vmin = (0.0f - centre) * unit;
    const float vmax = (255.0f - centre) * unit;
    const uint32_t LO_BITS = (kS < 16) ? uint32_t(min(16 - kS, LB)) : 0u;
    const uint32_t NLO = 1u << LO_BITS;           // <= 64 for kS >= 10 (t2p5: LO_BITS=6, NLO=64!)
    const uint32_t HI_BITS = uint32_t(LB) - LO_BITS;
    const uint32_t LO_MASK = NLO - 1u;
    const uint32_t HI_MASK = (1u << HI_BITS) - 1u;

    // On-chip TG SRAM: ~18.7 KiB (< 32 KiB) — supports kS >= 8 (t2 NLO=256, t2p5 NLO=64, t3 NLO=16)!
    threadgroup uint32_t bG[512];          // 2048 B
    threadgroup float    bM[512];          // 2048 B
    threadgroup uint32_t E[512];           // 2048 B
    threadgroup uint16_t blist[512];       // 1024 B (also aliases bk_off[256] in Step 1!)
    threadgroup uint16_t sbk[512];         // 1024 B
    threadgroup uint16_t sst[513];         // 1026 B
    threadgroup uint16_t lo_st[257];       //  514 B
    threadgroup float    lo_mn[256];       // 1024 B
    threadgroup int32_t  pf_lo[257];       // 1028 B
    threadgroup uint32_t s2_ns_buf[256];   // 1024 B
    threadgroup uint16_t ro5[NRS];         //  512 B
    threadgroup float    tb5_b[NRS];       // 1024 B
    threadgroup float    tb5_e0[NRS];      // 1024 B
    threadgroup atomic_uint hist[NBIN];    // 1024 B
    threadgroup uint32_t sq_c[NW][32];     // 1024 B (8 warps x 32)
    threadgroup float    sq_e1[NW][32];    // 1024 B (8 warps x 32)
    threadgroup atomic_int sc[12];         //   48 B
    threadgroup float    sf[6];            //   24 B
    threadgroup int32_t  wofs[16];         //   64 B

    device uint32_t* bt_my = p.is_raw ? nullptr : (bt_pool + uint64_t(gid) * uint64_t(p.bt_stride_u32));
    device uint64_t* buf = buf_pool + uint64_t(gid) * uint64_t(p.buf_stride_u64);
    device uint64_t* spill = spill_pool + uint64_t(gid) * uint64_t(p.spill_stride_u64);

    for (;;) {
        if (tid == 0) atomic_store_explicit(&sc[7], atomic_fetch_add_explicit(work_q, 1, memory_order_relaxed), memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int32_t b = atomic_load_explicit(&sc[7], memory_order_relaxed);
        if (b >= B) break;
        const int32_t st = p.has_cstart ? cstart[b] : -1;
        const int32_t en = p.has_cend ? cend[b] : -1;
        const bool free0 = (st < 0);

        if (tid == 0) {
            atomic_store_explicit(&sc[2], free0 ? 0 : 1, memory_order_relaxed);
            sf[1] = free0 ? 0.22f : 1.0f;
            sf[2] = 1.0f;
            if (!free0) {
                bG[0] = uint32_t(st) & p.maskG;
                bM[0] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool aborted = false;

        for (int32_t t = 0; t < n; t++) {
            const int32_t ph = (t + p.par0) & 3;
            const uint32_t Cp = phase_c(ph, p);
            const uint32_t C_step = Cp << 8;
            const uint64_t xoff = (p.step_shift > 0)
                ? (uint64_t(b) * 64ull + uint64_t((t + p.step_shift) & 63)) * 4ull
                : (uint64_t(b) * uint64_t(n) + uint64_t(t)) * 4ull;
            const float4 xv = float4(X[xoff], X[xoff + 1], X[xoff + 2], X[xoff + 3]);
            const float4 xvc = xv + centre * unit;
            const bool f0 = free0 && (t == 0);
            const int32_t Kcur = atomic_load_explicit(&sc[2], memory_order_relaxed);

            const float dm1 = fmax(0.0f, fmax(vmin - xv.y, xv.y - vmax));
            const float dm2 = fmax(0.0f, fmax(vmin - xv.z, xv.z - vmax));
            const float dm3 = fmax(0.0f, fmax(vmin - xv.w, xv.w - vmax));
            const float b_tail23 = fma(dm3, dm3, dm2 * dm2);
            const float b_tail = fma(dm1, dm1, b_tail23);

            // Step 1: Sort 256 residues by b5_r (reuse blist[0..255] as bk_off!)
            const uint32_t w_r = m6_word(tid * Cp, M1);
            const float d0_r = fma(-float(w_r & 255u), unit, xvc.x);
            const float e0_r = fma(d0_r, d0_r, 0.0f);
            const float b5_r = (e0_r + b_tail) * 0.999999f;
            const uint64_t key5 = (uint64_t(as_type<uint32_t>(b5_r)) << 32) | uint64_t(tid);
            buf[tid] = key5;
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);

            float s_min = simd_min(b5_r);
            float s_max = simd_max(b5_r);
            if (lane == 0) {
                wofs[wid] = as_type<int32_t>(s_min);
                wofs[8 + wid] = as_type<int32_t>(s_max);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (wid == 0) {
                float lo = (lane < NW) ? as_type<float>(wofs[lane]) : QINF;
                float hi = (lane < NW) ? as_type<float>(wofs[8 + lane]) : -QINF;
                lo = simd_min(lo);
                hi = simd_max(hi);
                if (lane == 0) { sf[4] = lo; sf[5] = hi; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

            const float b_lo = sf[4], b_hi = sf[5];
            uint32_t bin5 = 0u;
            if (b_hi > b_lo && b5_r > b_lo) {
                int32_t bi = int32_t((b5_r - b_lo) * (256.0f / (b_hi - b_lo)));
                bin5 = uint32_t(clamp(bi, 0, 255));
            }
            atomic_fetch_add_explicit(&hist[bin5], 1u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint32_t c5 = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                uint32_t ex = simd_prefix_exclusive_sum(c5);
                if (lane == 31) wofs[wid] = int32_t(ex + c5);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint32_t base_w = 0u;
                for (uint32_t w = 0; w < wid; w++) base_w += uint32_t(wofs[w]);
                uint32_t start5 = base_w + ex;
                blist[tid] = uint16_t(start5);
                atomic_store_explicit(&hist[tid], start5, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint32_t dst = atomic_fetch_add_explicit(&hist[bin5], 1u, memory_order_relaxed);
                buf[256u + dst] = uint64_t(tid);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

            {
                uint32_t lo5 = uint32_t(blist[bin5]);
                uint32_t hi5 = atomic_load_explicit(&hist[bin5], memory_order_relaxed);
                uint32_t rk = lo5;
                for (uint32_t q = lo5; q < hi5; q++) {
                    uint32_t other = uint32_t(buf[256u + q]);
                    if (buf[other] < key5) rk++;
                }
                ro5[rk] = uint16_t(tid);
                tb5_b[rk] = b5_r;
                tb5_e0[rk] = e0_r;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 2: Parallel NLO-bin (<=64) bucket sort on bk_lo -> ZERO device bitonic barriers + parallel slot build!
            if (!f0) {
                for (int32_t j = int32_t(tid); j < Kcur; j += int32_t(NT)) E[j] = (bG[j] << uint32_t(kS)) * Cp;
                if (tid < NLO) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int32_t j = int32_t(tid); j < Kcur; j += int32_t(NT)) {
                    uint32_t bl = (bG[j] & (NBK - 1u)) & LO_MASK;
                    atomic_fetch_add_explicit(&hist[bl], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Reuse dead sq_c/sq_e1 as bin_cnt[64]/bin_off[64]
                threadgroup uint32_t* s2_cnt = &sq_c[0][0];
                threadgroup uint32_t* s2_off = (threadgroup uint32_t*)&sq_e1[0][0];
                if (tid < NLO) {
                    uint32_t c = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                    s2_cnt[tid] = c;
                    uint32_t ex = simd_prefix_exclusive_sum(c);
                    if (lane == 31) wofs[wid] = int32_t(ex + c);
                    s2_off[tid] = ex;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < NLO) {
                    uint32_t add_w = 0u;
                    for (uint32_t w = 0u; w < wid; w++) add_w += uint32_t(wofs[w]);
                    uint32_t off = s2_off[tid] + add_w;
                    s2_off[tid] = off;
                    atomic_store_explicit(&hist[tid], off, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int32_t j = int32_t(tid); j < Kcur; j += int32_t(NT)) {
                    uint32_t bk = bG[j] & (NBK - 1u);
                    uint32_t bl = bk & LO_MASK;
                    uint32_t bh = bk >> LO_BITS;
                    uint32_t pos = atomic_fetch_add_explicit(&hist[bl], 1u, memory_order_relaxed);
                    buf[pos] = (uint64_t(bh) << 32) | uint64_t(uint32_t(j));
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                // Sort each bk_lo bin (avg 8 entries!) and count distinct bk per bin in parallel
                if (tid < NLO) {
                    uint32_t off = s2_off[tid], c = s2_cnt[tid];
                    if (c > 1u && c <= 16u) {
                        sort_small16_dev_u64(buf + off, int32_t(c));
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                // Handle any bin with c > 16 via warp bitonic (<=32) or full bitonic (>32)
                for (uint32_t b_i = wid; b_i < NLO; b_i += NW) {
                    uint32_t c = s2_cnt[b_i];
                    if (c > 16u && c <= 32u) {
                        warp_bitonic_sort32_dev_u64(buf + s2_off[b_i], int32_t(c), lane);
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                for (uint32_t b_i = 0u; b_i < NLO; b_i++) {
                    uint32_t c = s2_cnt[b_i];
                    if (c > 32u) {
                        uint32_t off = s2_off[b_i];
                        int32_t P2b = 64; while (P2b < int32_t(c)) P2b <<= 1;
                        for (int32_t k = int32_t(tid); k < P2b; k += int32_t(NT)) spill[k] = (k < int32_t(c)) ? buf[off + uint32_t(k)] : ~0ull;
                        threadgroup_barrier(mem_flags::mem_device);
                        bitonic_sort_dev_u64(spill, P2b, tid, lane, NT);
                        for (int32_t k = int32_t(tid); k < int32_t(c); k += int32_t(NT)) buf[off + uint32_t(k)] = spill[k];
                        threadgroup_barrier(mem_flags::mem_device);
                    }
                }
                for (int32_t i = int32_t(tid); i < Kcur; i += int32_t(NT)) blist[i] = uint16_t(buf[i] & 0xFFFFull);
                // Parallel slot count per bk_lo bin -> prefix sum -> parallel sbk/sst/lo_mn write!
                threadgroup uint32_t* s2_ns = s2_ns_buf;
                if (tid < NLO) {
                    uint32_t off = s2_off[tid], c = s2_cnt[tid];
                    uint32_t ns = 0u;
                    uint32_t prev_bh = 0xFFFFFFFFu;
                    for (uint32_t k = 0u; k < c; k++) {
                        uint32_t bh = uint32_t(buf[off + k] >> 32);
                        if (k == 0u || bh != prev_bh) { ns++; prev_bh = bh; }
                    }
                    uint32_t ex = simd_prefix_exclusive_sum(ns);
                    if (lane == 31) wofs[wid] = int32_t(ex + ns);
                    s2_ns[tid] = ex;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid < NLO) {
                    uint32_t add_w = 0u;
                    for (uint32_t w = 0u; w < wid; w++) add_w += uint32_t(wofs[w]);
                    uint32_t sl_base = s2_ns[tid] + add_w;
                    lo_st[tid] = uint16_t(sl_base);
                    uint32_t off = s2_off[tid], c = s2_cnt[tid];
                    uint32_t sl = sl_base;
                    uint32_t prev_bh = 0xFFFFFFFFu;
                    float mn = QINF;
                    for (uint32_t k = 0u; k < c; k++) {
                        uint64_t kv = buf[off + k];
                        uint32_t bh = uint32_t(kv >> 32);
                        if (k == 0u || bh != prev_bh) {
                            sbk[sl] = uint16_t((bh << LO_BITS) | tid);
                            sst[sl] = uint16_t(off + k);
                            mn = fmin(mn, bM[uint32_t(kv & 0xFFFFull)]);
                            sl++;
                            prev_bh = bh;
                        }
                    }
                    lo_mn[tid] = mn;
                    if (tid == NLO - 1u) {
                        lo_st[NLO] = uint16_t(sl);
                        sst[sl] = uint16_t(Kcur);
                        atomic_store_explicit(&sc[1], int32_t(sl), memory_order_relaxed);
                        sf[0] = bM[0];
                    }
                }
            } else if (tid == 0) {
                atomic_store_explicit(&sc[1], 0, memory_order_relaxed);
                sf[0] = 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int32_t nslots = atomic_load_explicit(&sc[1], memory_order_relaxed);
            const float Mmin = sf[0];
            const bool cend_t = (en >= 0) && (t == n - 1);
            const int32_t cdd = n - 1 - t;
            const int32_t cbits = (en >= 0 && cdd >= 1) ? (LG - cdd * kS) : 0;
            const uint32_t cmask = (cbits > 0) ? ((cbits >= 32) ? 0xFFFFFFFFu : ((1u << uint32_t(cbits)) - 1u)) : 0u;
            const uint32_t cval = (cbits > 0) ? ((uint32_t(en) >> uint32_t(cdd * kS)) & cmask) : 0u;

            if (tid == 0) {
                sf[3] = sf[1 + (t & 1)];
                atomic_store_explicit(&sc[3], 0, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Step 3: L11 2-weight SIMD-compacted Stage-1 -> Stage-2 + L46 mid-pass tightening!
            const int32_t TOT_CAP = int32_t(BUF512 + SPILL512);
            for (int32_t pass = 0; pass < 24; pass++) {
                const float T = sf[3];
                const float cut_abs = Mmin + T;
                const float inv_T = (T < 1e30f && T > 0.0f) ? (256.0f / T) : 0.0f;
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                if (tid == 0) {
                    atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                    atomic_store_explicit(&sc[8], as_type<int32_t>(cut_abs), memory_order_relaxed);
                    atomic_store_explicit(&sc[9], K + 64, memory_order_relaxed);
                    atomic_store_explicit(&sc[10], 0, memory_order_relaxed);
                }

                if (!f0) {
                    // Parallel prefix sum over NLO <= 64 (2 warps!)
                    if (tid < NLO) {
                        int32_t nr = 0;
                        if (lo_st[tid] < lo_st[tid + 1]) {
                            float lim = cut_abs - lo_mn[tid];
                            if (lim > tb5_b[0]) {
                                int32_t lo = 0, hi = int32_t(NRS);
                                while (lo < hi) {
                                    int32_t mid = (lo + hi) >> 1;
                                    if (tb5_b[mid] < lim) lo = mid + 1;
                                    else hi = mid;
                                }
                                nr = lo;
                            }
                        }
                        int32_t ex = simd_prefix_exclusive_sum(nr);
                        if (lane == 31) wofs[wid] = ex + nr;
                        pf_lo[tid] = ex;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (tid < NLO) {
                        int32_t add_w = 0;
                        for (uint32_t w = 0u; w < wid; w++) add_w += wofs[w];
                        int32_t ex_tot = pf_lo[tid] + add_w;
                        pf_lo[tid] = ex_tot;
                        if (tid == NLO - 1u) {
                            int32_t nr_last = 0;
                            if (lo_st[tid] < lo_st[tid + 1]) {
                                float lim = cut_abs - lo_mn[tid];
                                if (lim > tb5_b[0]) {
                                    int32_t lo = 0, hi = int32_t(NRS);
                                    while (lo < hi) {
                                        int32_t mid = (lo + hi) >> 1;
                                        if (tb5_b[mid] < lim) lo = mid + 1;
                                        else hi = mid;
                                    }
                                    nr_last = lo;
                                }
                            }
                            pf_lo[NLO] = ex_tot + nr_last;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const int32_t tot_pairs = pf_lo[NLO];
                    if (cend_t) {
                        if (tid == 0) {
                            uint32_t target_u = uint32_t(en) & p.maskG;
                            uint32_t bk_t = target_u >> uint32_t(kS);
                            uint32_t c_t = target_u & (R - 1u);
                            uint32_t bl_t = bk_t & LO_MASK;
                            int32_t lo = int32_t(lo_st[bl_t]), hi = int32_t(lo_st[bl_t + 1]) - 1;
                            if (lo <= hi) {
                                while (lo < hi) {
                                    int32_t mid = (lo + hi) >> 1;
                                    if (uint32_t(sbk[mid]) < bk_t) lo = mid + 1;
                                    else hi = mid;
                                }
                                if (uint32_t(sbk[lo]) == bk_t) {
                                    uint16_t s0 = sst[lo], s1 = sst[lo + 1];
                                    uint32_t c_prod = c_t * Cp;
                                    float best = QINF;
                                    for (uint16_t q = s0; q < s1; q++) {
                                        uint16_t jj = blist[q];
                                        float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                                        if (cst < best) best = cst;
                                    }
                                    if (best < QINF) {
                                        buf[0] = (uint64_t(as_type<uint32_t>(best)) << 32) | uint64_t(target_u);
                                        atomic_store_explicit(&sc[0], 1, memory_order_relaxed);
                                    }
                                }
                            }
                        }
                    } else {
                        const int32_t tot_syms = tot_pairs * int32_t(M_SYMS);
                        const int32_t tot_pad = ((tot_syms + int32_t(NT) - 1) / int32_t(NT)) * int32_t(NT);
                        uint32_t q_len = 0u;
                        float cut_work = cut_abs;
                        const bool use_l46 = (inv_T > 0.0f);
                        const uint32_t m_sh = uint32_t(kS - 8);
                        const uint32_t m_msk = M_SYMS - 1u;
                        const int32_t my_pf0 = (lane < NLO) ? pf_lo[lane] : 0x7FFFFFFF;
                        const int32_t my_pf1 = (lane + 32u < NLO) ? pf_lo[lane + 32u] : 0x7FFFFFFF;
                        const float my_lmn0 = (lane < NLO) ? lo_mn[lane] : QINF;
                        const float my_lmn1 = (lane + 32u < NLO) ? lo_mn[lane + 32u] : QINF;

                        for (int32_t si = int32_t(tid); si < tot_pad; si += int32_t(NT)) {
                            uint32_t lo0 = 0u;
                            int32_t pf0_v = 0;
                            float lmn0_v = QINF;
                            bool same_lo = false;
                            if (NLO <= 64u) {
                                const int32_t si_base = si - int32_t(lane);
                                const int32_t pi0 = (si_base < tot_syms) ? (si_base >> m_sh) : 0;
                                const int32_t pi31 = (si_base + 31 < tot_syms) ? ((si_base + 31) >> m_sh) : pi0;
                                const uint32_t bm0 = uint32_t(uint64_t(simd_ballot(my_pf0 <= pi0)));
                                const uint32_t bm1 = uint32_t(uint64_t(simd_ballot(my_pf1 <= pi0)));
                                lo0 = popcount(bm0) + popcount(bm1) - 1u;
                                const uint32_t lo_next = lo0 + 1u;
                                const int32_t next_pf = (lo_next < NLO)
                                    ? ((lo_next < 32u) ? simd_shuffle(my_pf0, uint16_t(lo_next)) : simd_shuffle(my_pf1, uint16_t(lo_next - 32u)))
                                    : 0x7FFFFFFF;
                                pf0_v = (lo0 < 32u) ? simd_shuffle(my_pf0, uint16_t(lo0)) : simd_shuffle(my_pf1, uint16_t(lo0 - 32u));
                                lmn0_v = (lo0 < 32u) ? simd_shuffle(my_lmn0, uint16_t(lo0)) : simd_shuffle(my_lmn1, uint16_t(lo0 - 32u));
                                same_lo = (pi31 < next_pf);
                            }

                            bool surv = false;
                            uint32_t c_val = 0u, bk_lo_v = 0u;
                            float e1_val = 0.0f;
                            if (si < tot_syms) {
                                const int32_t pi = si >> m_sh;
                                const uint32_t m = uint32_t(si) & m_msk;
                                int32_t pf_base;
                                float lmn_v;
                                if (NLO <= 64u) {
                                    if (same_lo) {
                                        bk_lo_v = lo0;
                                        pf_base = pf0_v;
                                        lmn_v = lmn0_v;
                                    } else {
                                        uint32_t lo = lo0;
                                        while (lo + 1u < NLO && pf_lo[lo + 1u] <= pi) lo++;
                                        bk_lo_v = lo;
                                        pf_base = pf_lo[lo];
                                        lmn_v = lo_mn[lo];
                                    }
                                } else {
                                    uint32_t lo = 0u, hi = NLO;
                                    while (lo + 1u < hi) {
                                        uint32_t mid = (lo + hi) >> 1u;
                                        if (pf_lo[mid] <= pi) lo = mid; else hi = mid;
                                    }
                                    bk_lo_v = lo;
                                    pf_base = pf_lo[lo];
                                    lmn_v = lo_mn[lo];
                                }
                                const int32_t rk = pi - pf_base;
                                const uint32_t r = uint32_t(ro5[rk]);
                                const float e0_v = tb5_e0[rk];
                                c_val = r + (m << 8);
                                uint32_t r1_lo = ((bk_lo_v << uint32_t(kS)) | c_val) * Cp;
                                uint32_t w_lo = m6_word(r1_lo, M1);
                                float d1 = fma(-float((w_lo >> 8) & 255u), unit, xvc.y);
                                e1_val = fma(d1, d1, e0_v);
                                surv = (lmn_v + (e1_val + b_tail23) * 0.999999f < cut_work);
                            }

                            uint32_t s_bm = uint32_t(uint64_t(simd_ballot(surv)));
                            uint32_t s_off = popcount(s_bm & ((1u << lane) - 1u));
                            uint32_t s_tot = popcount(s_bm);

                            if (q_len + s_tot >= 32u) {
                                uint32_t rem = 32u - q_len;
                                if (surv && s_off < rem) {
                                    sq_c[wid][q_len + s_off] = (bk_lo_v << 16) | c_val;
                                    sq_e1[wid][q_len + s_off] = e1_val;
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                uint32_t pk = sq_c[wid][lane];
                                process_stage2_item_512(
                                    pk & 0xFFFFu, pk >> 16, sq_e1[wid][lane],
                                    Cp, M1, kS, cbits, cmask, cval, xvc, unit,
                                    Mmin, cut_work, inv_T, b_tail23,
                                    lo_st, sbk, sst, blist, E, bM, hist, &sc[0], buf, spill
                                );
                                if (use_l46) {
                                    int32_t c_n = 0, c_tr = 0;
                                    if (lane == 0) {
                                        c_n = atomic_load_explicit(&sc[0], memory_order_relaxed);
                                        c_tr = atomic_load_explicit(&sc[9], memory_order_relaxed);
                                    }
                                    if (simd_shuffle((c_n >= c_tr) ? 1 : 0, 0)) {
                                        int32_t won = 0;
                                        if (lane == 0) {
                                            int32_t z = 0;
                                            won = atomic_compare_exchange_weak_explicit(&sc[10], &z, 1, memory_order_relaxed, memory_order_relaxed) ? 1 : 0;
                                        }
                                        if (simd_shuffle(won, 0)) {
                                            uint32_t acc = 0u, eb = 255u;
                                            for (uint32_t b0 = 0u; b0 < 256u; b0 += 32u) {
                                                uint32_t hv = atomic_load_explicit(&hist[b0 + lane], memory_order_relaxed);
                                                uint32_t inc = simd_prefix_inclusive_sum(hv);
                                                uint32_t hb = uint32_t(uint64_t(simd_ballot(int32_t(acc + inc) >= K)));
                                                if (hb) { eb = b0 + ctz(hb); break; }
                                                acc += simd_shuffle(inc, 31);
                                            }
                                            if (lane == 0) {
                                                if (eb < 255u) {
                                                    float new_cut = Mmin + T * (float(eb + 1u) / 256.0f) * 1.00001f;
                                                    atomic_fetch_min_explicit(&sc[8], as_type<int32_t>(new_cut), memory_order_relaxed);
                                                }
                                                atomic_fetch_add_explicit(&sc[9], 128, memory_order_relaxed);
                                                atomic_store_explicit(&sc[10], 0, memory_order_relaxed);
                                            }
                                        }
                                    }
                                    int32_t cw_i = 0;
                                    if (lane == 0) cw_i = atomic_load_explicit(&sc[8], memory_order_relaxed);
                                    cut_work = as_type<float>(simd_shuffle(cw_i, 0));
                                }
                                simdgroup_barrier(mem_flags::mem_threadgroup);
                                if (surv && s_off >= rem) {
                                    sq_c[wid][s_off - rem] = (bk_lo_v << 16) | c_val;
                                    sq_e1[wid][s_off - rem] = e1_val;
                                }
                                q_len = q_len + s_tot - 32u;
                            } else {
                                if (surv) {
                                    sq_c[wid][q_len + s_off] = (bk_lo_v << 16) | c_val;
                                    sq_e1[wid][q_len + s_off] = e1_val;
                                }
                                q_len += s_tot;
                            }
                        }
                        if (q_len > 0u) {
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            if (lane < q_len) {
                                uint32_t pk = sq_c[wid][lane];
                                process_stage2_item_512(
                                    pk & 0xFFFFu, pk >> 16, sq_e1[wid][lane],
                                    Cp, M1, kS, cbits, cmask, cval, xvc, unit,
                                    Mmin, cut_work, inv_T, b_tail23,
                                    lo_st, sbk, sst, blist, E, bM, hist, &sc[0], buf, spill
                                );
                            }
                        }
                    }
                } else {
                    const uint32_t n_b0 = 1u << uint32_t(LG - kS);
                    const uint32_t n_m = 1u << uint32_t(kS - 8);
                    const uint32_t total = n_b0 * n_m;
                    for (int32_t r0 = 0; r0 < 256; r0 += 32) {
                        if (tb5_b[r0] >= cut_abs) break;
                        const int32_t rk = r0 + int32_t(lane);
                        const float b5_v = tb5_b[rk];
                        const bool r_ok = (b5_v < cut_abs);
                        const uint32_t r = uint32_t(ro5[rk]);
                        const float e0_v = tb5_e0[rk];
                        const uint32_t base_r = r * Cp;
                        for (uint32_t idx = wid; idx < total; idx += NW) {
                            uint32_t u = (idx << 8) | r;
                            bool hit = false;
                            float cst = QINF;
                            if (r_ok && (cbits == 0 || ((u & cmask) == cval))) {
                                uint32_t w = m6_word((idx << 8) * Cp + base_r, M1);
                                float d1 = fma(-float((w >> 8) & 255u), unit, xvc.y);
                                float e1 = fma(d1, d1, e0_v);
                                if ((e1 + b_tail23) * 0.999999f < cut_abs) {
                                    cst = m6_err_from_e1_xvc(w, e1, xvc, unit);
                                    hit = (cst < cut_abs);
                                }
                            }
                            uint32_t bm = uint32_t(uint64_t(simd_ballot(hit)));
                            if (bm) {
                                uint32_t nh = popcount(bm);
                                int32_t bw = 0;
                                if (lane == 0) bw = atomic_fetch_add_explicit(&sc[0], int32_t(nh), memory_order_relaxed);
                                bw = simd_shuffle(bw, 0);
                                if (hit) {
                                    int32_t pos = bw + int32_t(popcount(bm & ((1u << lane) - 1u)));
                                    uint64_t kv = (uint64_t(as_type<uint32_t>(cst)) << 32) | uint64_t(u);
                                    if (pos < int32_t(BUF512)) buf[pos] = kv;
                                    else if (pos < TOT_CAP) spill[pos - int32_t(BUF512)] = kv;
                                    if (inv_T > 0.0f) {
                                        uint32_t bi = uint32_t(clamp(int32_t((cst - Mmin) * inv_T), 0, 255));
                                        atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
                                    }
                                }
                            }
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);

                if (tid == 0) {
                    int32_t cnt = atomic_load_explicit(&sc[0], memory_order_relaxed);
                    if (cnt <= TOT_CAP && (cnt >= K || T >= 1e30f || cend_t)) {
                        atomic_store_explicit(&sc[3], 1, memory_order_relaxed);
                        if (cnt > 1024 && inv_T > 0.0f) {
                            uint32_t acc = 0u;
                            int32_t b_cut = 255;
                            for (int32_t bi = 0; bi < 256; bi++) {
                                acc += atomic_load_explicit(&hist[bi], memory_order_relaxed);
                                if (int32_t(acc) >= K) { b_cut = bi; break; }
                            }
                            if (int32_t(acc) <= int32_t(BUF512)) {
                                sf[4] = Mmin + T * (float(b_cut + 1) / 256.0f) * 1.00001f;
                                atomic_store_explicit(&sc[4], int32_t(acc), memory_order_relaxed);
                            } else if (cnt > int32_t(BUF512)) {
                                if (pass == 23) { status[b] = -100000 - t; atomic_store_explicit(&sc[3], -1, memory_order_relaxed); }
                                else { float scale = float(b_cut + 1) / 256.0f; if (b_cut == 255) scale = 0.5f; sf[3] = fmax(T * scale, 1e-7f); atomic_store_explicit(&sc[3], 0, memory_order_relaxed); }
                            } else atomic_store_explicit(&sc[4], 0, memory_order_relaxed);
                        } else if (cnt > int32_t(BUF512)) { sf[3] = 1.0f; atomic_store_explicit(&sc[3], 0, memory_order_relaxed); }
                        else atomic_store_explicit(&sc[4], 0, memory_order_relaxed);
                    } else if (cnt > TOT_CAP) {
                        if (pass == 23) { status[b] = -100000 - t; atomic_store_explicit(&sc[3], -1, memory_order_relaxed); }
                        else if (inv_T > 0.0f) {
                            uint32_t acc = 0u; int32_t b_cut = 255;
                            for (int32_t bi = 0; bi < 256; bi++) { acc += atomic_load_explicit(&hist[bi], memory_order_relaxed); if (int32_t(acc) >= K) { b_cut = bi; break; } }
                            float scale = float(b_cut + 1) / 256.0f; if (b_cut == 255) scale = 0.5f; sf[3] = fmax(T * scale, 1e-7f);
                        } else sf[3] = 1.0f;
                    } else {
                        if (pass == 23) { atomic_store_explicit(&sc[3], 1, memory_order_relaxed); atomic_store_explicit(&sc[4], 0, memory_order_relaxed); }
                        else sf[3] = (T >= 1e10f) ? QINF : fmax(T * 1.85f, 1e-3f);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                int32_t done_f = atomic_load_explicit(&sc[3], memory_order_relaxed);
                if (done_f != 0) { if (done_f < 0) aborted = true; break; }
            }
            if (aborted) break;

            int32_t cnt = atomic_load_explicit(&sc[0], memory_order_relaxed);
            const int32_t do_gather = atomic_load_explicit(&sc[4], memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (do_gather > 0) {
                const uint32_t cut_u32 = as_type<uint32_t>(sf[4]);
                if (tid == 0) atomic_store_explicit(&sc[0], 0, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int32_t i = int32_t(tid); i < cnt; i += int32_t(NT)) {
                    uint64_t kv = (i < int32_t(BUF512)) ? buf[i] : spill[i - int32_t(BUF512)];
                    if (uint32_t(kv >> 32) <= cut_u32) {
                        int32_t dst = atomic_fetch_add_explicit(&sc[0], 1, memory_order_relaxed);
                        if (dst < int32_t(BUF512)) spill[SPILL512 + uint32_t(dst)] = kv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                int32_t nkeep = min(atomic_load_explicit(&sc[0], memory_order_relaxed), int32_t(BUF512));
                for (int32_t i = int32_t(tid); i < nkeep; i += int32_t(NT)) buf[i] = spill[SPILL512 + uint32_t(i)];
                threadgroup_barrier(mem_flags::mem_device);
                cnt = nkeep;
            }

            // Step 4: 256-bin bucket-radix top-K + small/warp bin sort (replaces 66-barrier device bitonic!)
            if (cnt > 1) {
                uint32_t l_mn = 0xFFFFFFFFu, l_mx = 0u;
                for (int32_t i = int32_t(tid); i < cnt; i += int32_t(NT)) {
                    uint32_t hi = uint32_t(buf[i] >> 32);
                    l_mn = min(l_mn, hi);
                    l_mx = max(l_mx, hi);
                }
                l_mn = simd_min(l_mn);
                l_mx = simd_max(l_mx);
                if (lane == 0) { wofs[wid] = int32_t(l_mn); wofs[8u + wid] = int32_t(l_mx); }
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0) {
                    uint32_t gm = (lane < NW) ? uint32_t(wofs[lane]) : 0xFFFFFFFFu;
                    uint32_t gx = (lane < NW) ? uint32_t(wofs[8u + lane]) : 0u;
                    gm = simd_min(gm); gx = simd_max(gx);
                    if (lane == 0) { wofs[0] = int32_t(gm); wofs[1] = int32_t(gx); }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t mn_u = uint32_t(wofs[0]), mx_u = uint32_t(wofs[1]);
                const uint32_t span = mx_u - mn_u;
                const uint32_t sh_r = (span <= 255u) ? 0u : max(0u, (32u - clz(span)) - 8u);
                for (int32_t i = int32_t(tid); i < cnt; i += int32_t(NT)) {
                    uint32_t hi = uint32_t(buf[i] >> 32);
                    uint32_t bi = min(255u, (hi - mn_u) >> sh_r);
                    atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                // Reuse dead tb5_b/tb5_e0 as r_off[256]/r_cnt[256]; hist becomes atomic scatter cursor!
                threadgroup uint32_t* r_off = (threadgroup uint32_t*)tb5_b;
                threadgroup uint32_t* r_cnt = (threadgroup uint32_t*)tb5_e0;
                const uint32_t my_c = atomic_load_explicit(&hist[tid], memory_order_relaxed);
                r_cnt[tid] = my_c;
                const uint32_t w_ex = simd_prefix_exclusive_sum(my_c);
                if (lane == 31) wofs[wid] = int32_t(w_ex + my_c);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0) {
                    uint32_t wv = (lane < NW) ? uint32_t(wofs[lane]) : 0u;
                    uint32_t wx = simd_prefix_exclusive_sum(wv);
                    if (lane < NW) wofs[lane] = int32_t(wx);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t my_off = w_ex + uint32_t(wofs[wid]);
                r_off[tid] = my_off;
                atomic_store_explicit(&hist[tid], my_off, memory_order_relaxed);
                // Find cut_bin = first bin whose inclusive count >= min(cnt, K)
                const uint32_t need_k = uint32_t(min(cnt, K));
                const bool is_cut = (my_off < need_k) && (my_off + my_c >= need_k);
                if (tid == 0) wofs[8] = 255;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (is_cut) wofs[8] = int32_t(tid);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint32_t cut_bin = uint32_t(wofs[8]);
                device uint64_t* scratch = spill + SPILL512;
                for (int32_t i = int32_t(tid); i < cnt; i += int32_t(NT)) {
                    uint64_t kv = buf[i];
                    uint32_t bi = min(255u, (uint32_t(kv >> 32) - mn_u) >> sh_r);
                    if (bi <= cut_bin) {
                        uint32_t dst = atomic_fetch_add_explicit(&hist[bi], 1u, memory_order_relaxed);
                        scratch[dst] = kv;
                    }
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                // 1) Small bins (<=16): 1 thread per bin in parallel
                if (tid <= cut_bin) {
                    uint32_t c = r_cnt[tid];
                    if (c > 1u && c <= 16u) sort_small16_dev_u64(scratch + r_off[tid], int32_t(c));
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                // 2) Medium bins (17..32): 1 warp per bin
                for (uint32_t bi = wid; bi <= cut_bin; bi += NW) {
                    uint32_t c = r_cnt[bi];
                    if (c > 16u && c <= 32u) warp_bitonic_sort32_dev_u64(scratch + r_off[bi], int32_t(c), lane);
                }
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
                // 3) Rare large bins (>32): fallback bitonic via buf
                for (uint32_t bi = 0u; bi <= cut_bin; bi++) {
                    uint32_t c = r_cnt[bi];
                    if (c > 32u) {
                        uint32_t off = r_off[bi];
                        int32_t P2b = 64; while (P2b < int32_t(c)) P2b <<= 1;
                        for (int32_t k = int32_t(tid); k < P2b; k += int32_t(NT)) buf[k] = (k < int32_t(c)) ? scratch[off + uint32_t(k)] : ~0ull;
                        threadgroup_barrier(mem_flags::mem_device);
                        bitonic_sort_dev_u64(buf, P2b, tid, lane, NT);
                        for (int32_t k = int32_t(tid); k < int32_t(c); k += int32_t(NT)) scratch[off + uint32_t(k)] = buf[k];
                        threadgroup_barrier(mem_flags::mem_device);
                    }
                }
                for (int32_t i = int32_t(tid); i < int32_t(need_k); i += int32_t(NT)) buf[i] = scratch[i];
                threadgroup_barrier(mem_flags::mem_device);
            }

            const int32_t Kn = (cnt < K) ? cnt : K;
            for (int32_t j = int32_t(tid); j < K; j += int32_t(NT)) {
                uint32_t u_out = 0xFFFFFFFFu, par = 0u;
                if (j < Kn) {
                    u_out = uint32_t(buf[j] & 0xFFFFFFFFull);
                    if (!f0) {
                        uint32_t bk = u_out >> uint32_t(kS), c = u_out & (R - 1u);
                        uint32_t bl = bk & LO_MASK;
                        int32_t lo = int32_t(lo_st[bl]), hi = int32_t(lo_st[bl + 1]) - 1;
                        while (lo < hi) { int32_t mid = (lo + hi) >> 1; if (uint32_t(sbk[mid]) < bk) lo = mid + 1; else hi = mid; }
                        uint16_t s0 = sst[lo], s1 = sst[lo + 1];
                        if (s1 == s0 + 1u) par = uint32_t(blist[s0]);
                        else {
                            uint32_t c_prod = c * Cp; float best = QINF; uint32_t best_j = 0xFFFFFFFFu;
                            for (uint16_t q = s0; q < s1; q++) {
                                uint32_t jj = uint32_t(blist[q]);
                                float cst = bM[jj] + m6_err_full(E[jj] + c_prod, M1, xv, centre, unit);
                                if (cst < best || (cst == best && jj < best_j)) { best = cst; best_j = jj; }
                            }
                            par = best_j;
                        }
                    }
                }
                if (p.is_raw) { const uint64_t o = (uint64_t(b) * uint64_t(n) + uint64_t(t)) * uint64_t(K) + uint64_t(j); gl[o] = u_out; gp[o] = uint16_t(par); }
                else { const uint64_t o = uint64_t(t) * uint64_t(K) + uint64_t(j); bt_my[o] = (j < Kn) ? ((par << uint32_t(LG)) | (u_out & p.maskG)) : 0xFFFFFFFFu; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int32_t j = int32_t(tid); j < Kn; j += int32_t(NT)) {
                bG[j] = uint32_t(buf[j] & 0xFFFFFFFFull) & p.maskG;
                bM[j] = as_type<float>(uint32_t(buf[j] >> 32));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                atomic_store_explicit(&sc[2], Kn, memory_order_relaxed);
                if (Kn > 0) {
                    float step_span = bM[Kn - 1] - Mmin;
                    float nxt_T = (t == 0) ? fmax(step_span * 1.65f, 0.55f) : fmax(step_span * 1.38f, 1e-4f);
                    sf[1 + (t & 1)] = nxt_T;
                    if (t == 0) sf[2] = nxt_T;
                } else status[b] = -1 - t;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (atomic_load_explicit(&sc[2], memory_order_relaxed) == 0) { aborted = true; break; }
        }

        if (!aborted) {
            const int32_t Kfin = atomic_load_explicit(&sc[2], memory_order_relaxed);
            if (p.is_raw) {
                for (int32_t j = int32_t(tid); j < K; j += int32_t(NT)) gc[uint64_t(b) * uint64_t(K) + uint64_t(j)] = (j < Kfin) ? bM[j] : QINF;
            } else if (tid == 0) {
                uint32_t cur_j = 0u;
                for (int32_t t = n - 1; t >= 0; t--) { uint32_t w = bt_my[uint64_t(t) * uint64_t(K) + uint64_t(cur_j)]; uint32_t u = w & p.maskG; cur_j = w >> uint32_t(LG); buf[t] = uint64_t(u); }
                uint32_t prev = (st >= 0) ? (uint32_t(st) & p.maskG) : (uint32_t(buf[0]) >> uint32_t(kS));
                for (int32_t t = 0; t < n; t++) { uint32_t ut = uint32_t(buf[t]); uint32_t s = ((prev << uint32_t(kS)) | (ut & (R - 1u))) & p.maskL; states[uint64_t(b) * uint64_t(n) + uint64_t(t)] = int64_t(uint64_t(s)); prev = ut; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

struct ExtractOvParams {
    uint32_t n_tiles;
    uint32_t n_steps;
    uint32_t warm_step;
    uint32_t k_s;
    uint32_t mask_g;
};

// GPU seam extraction between Pass 1 and Pass 2 (eliminates Pass-1 CPU wakeup & ov upload).
kernel void fitq2_extract_ov_u64(
    device const int64_t* states_p1 [[buffer(0)]],
    device int32_t* ov_out          [[buffer(1)]],
    device int32_t* wq              [[buffer(2)]],
    device int32_t* status_p2       [[buffer(3)]],
    constant ExtractOvParams& p     [[buffer(4)]],
    uint tid                        [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        wq[0] = 0;
    }
    if (tid < p.n_tiles) {
        uint32_t s = uint32_t(uint64_t(states_p1[uint64_t(tid) * uint64_t(p.n_steps) + uint64_t(p.warm_step)]));
        ov_out[tid] = int32_t((s >> p.k_s) & p.mask_g);
    }
}

struct PackFast32Params {
    uint32_t n_tiles;
    uint32_t k_s;
    uint32_t w_cnt;
    uint32_t C0, C1, K2, K3, M1;
    float centre;
    float unit;
};

// GPU MSB-ring word packing + Zero-LDS SyAv SWAR decode (eliminates states2 download & CPU decode!).
kernel void fitq2_pack_and_decode_fast32(
    device const int64_t* states_p2 [[buffer(0)]],
    device uint32_t* out_words      [[buffer(1)]],
    device float* out_dec           [[buffer(2)]],
    constant PackFast32Params& p    [[buffer(3)]],
    uint b                          [[thread_position_in_grid]]
) {
    if (b >= p.n_tiles) return;
    const uint32_t k_s = p.k_s;
    const uint32_t w_cnt = p.w_cnt;
    const uint32_t mask = (1u << k_s) - 1u;
    uint32_t syms[64];
    device const int64_t* st_tile = states_p2 + uint64_t(b) * 64ull;
    device float* dst_d = out_dec + uint64_t(b) * 256ull;
    for (uint32_t t = 0u; t < 64u; ++t) {
        uint32_t s = uint32_t(uint64_t(st_tile[t]));
        syms[t] = s & mask;
        uint32_t ph = t & 3u;
        uint32_t Cp = (ph == 0u) ? p.C0 : ((ph == 1u) ? p.C1 : ((ph == 2u) ? p.K2 : p.K3));
        uint32_t packed = m6_word(s * Cp, p.M1);
        for (uint32_t v = 0u; v < 4u; ++v) {
            float q = float((packed >> (8u * v)) & 0xFFu);
            dst_d[t * 4u + v] = (q - p.centre) * p.unit;
        }
    }
    device uint32_t* dst_w = out_words + uint64_t(b) * uint64_t(w_cnt);
    for (uint32_t w = 0u; w < w_cnt; ++w) {
        uint64_t acc = 0ull;
        int32_t t0 = int32_t((32u * w) / k_s);
        int32_t t1 = min(int32_t((32u * w + 31u) / k_s + 1u), 64);
        for (int32_t t = t0; t < t1; ++t) {
            uint64_t sym = uint64_t(syms[t]) & uint64_t(mask);
            int32_t sh = int32_t(32u * (w + 1u)) - int32_t((uint32_t(t) + 1u) * k_s);
            if (sh >= 0) {
                acc |= (sym << uint32_t(sh));
            } else {
                acc |= (sym >> uint32_t(-sh));
            }
        }
        dst_w[w] = uint32_t(acc & 0xFFFFFFFFull);
    }
}

struct ExpTileMeta {
    uint32_t exp_id;
    uint32_t r_tile_in_exp;
    uint32_t row0_global;
    uint32_t blk_idx;
    uint32_t tw_exp_base;
    uint32_t m_exp_base;
};

struct ExpPackParams {
    uint32_t total_tiles;
    uint32_t cols;
    uint32_t step;
    uint32_t is_blk128;
};

// T2.3 GPU-resident expert LDLQ step pack: extracts & normalizes 16-col strip directly on GPU.
kernel void fitq2_exp_pack_16col(
    device const float* w_cur       [[buffer(0)]],
    device const float* inv_s_row   [[buffer(1)]],
    device const ExpTileMeta* meta  [[buffer(2)]],
    device float* x_out             [[buffer(3)]],
    device int32_t* wq              [[buffer(4)]],
    device int32_t* status_p1       [[buffer(5)]],
    constant ExpPackParams& p       [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (tgid == 0u && tid == 0u) wq[0] = 0;
    if (tgid >= p.total_tiles) return;
    ExpTileMeta m = meta[tgid];
    uint32_t c0 = p.is_blk128 ? (m.blk_idx * 128u + p.step * 16u) : (p.step * 16u);
    uint32_t lr = tid >> 4u;
    uint32_t lc = tid & 15u;
    uint32_t row = m.row0_global + lr;
    x_out[uint64_t(tgid) * 256ull + uint64_t(tid)] =
        w_cur[uint64_t(row) * uint64_t(p.cols) + uint64_t(c0 + lc)] * inv_s_row[row];
}

struct ExpObsParams {
    uint32_t total_tiles;
    uint32_t cols;
    uint32_t tc;
    uint32_t tw;
    uint32_t step;
    uint32_t is_blk128;
    uint32_t m_rel_off;
    uint32_t m_blk_stride;
    uint32_t rest;
};

// T2.3 GPU-resident expert LDLQ scatter + OBS rank-16 update directly in unified GPU memory.
kernel void fitq2_exp_scatter_obs(
    device const uint32_t* words_in [[buffer(0)]],
    device const float* dec_in      [[buffer(1)]],
    device const float* s_row       [[buffer(2)]],
    device const ExpTileMeta* meta  [[buffer(3)]],
    device const float* m_all       [[buffer(4)]],
    device uint32_t* tile_words_all [[buffer(5)]],
    device float* q_rot             [[buffer(6)]],
    device float* w_cur             [[buffer(7)]],
    constant ExpObsParams& p        [[buffer(8)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.total_tiles) return;
    ExpTileMeta m = meta[tgid];
    uint32_t c_tile = p.is_blk128 ? (m.blk_idx * 8u + p.step) : p.step;
    uint32_t c0 = c_tile * 16u;
    if (tid < p.tw) {
        uint64_t dst_w = uint64_t(m.tw_exp_base)
            + uint64_t(m.r_tile_in_exp * p.tc + c_tile) * uint64_t(p.tw)
            + uint64_t(tid);
        tile_words_all[dst_w] = words_in[uint64_t(tgid) * uint64_t(p.tw) + uint64_t(tid)];
    }
    threadgroup float err16[16][16];
    uint32_t lr = tid >> 4u;
    uint32_t lc = tid & 15u;
    uint32_t row = m.row0_global + lr;
    float qv = dec_in[uint64_t(tgid) * 256ull + uint64_t(tid)] * s_row[row];
    uint64_t w_idx = uint64_t(row) * uint64_t(p.cols) + uint64_t(c0 + lc);
    q_rot[w_idx] = qv;
    err16[lr][lc] = w_cur[w_idx] - qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.rest > 0u) {
        uint64_t m_base = uint64_t(m.m_exp_base)
            + (p.is_blk128 ? uint64_t(m.blk_idx) * uint64_t(p.m_blk_stride) : 0ull)
            + uint64_t(p.m_rel_off);
        uint64_t row_off = uint64_t(row) * uint64_t(p.cols) + uint64_t(c0 + 16u);
        for (uint32_t j = lc; j < p.rest; j += 16u) {
            float acc = 0.0f;
            for (uint32_t k = 0u; k < 16u; ++k) {
                acc = fma(err16[lr][k], m_all[m_base + uint64_t(k) * uint64_t(p.rest) + uint64_t(j)], acc);
            }
            w_cur[row_off + uint64_t(j)] -= acc;
        }
    }
}
