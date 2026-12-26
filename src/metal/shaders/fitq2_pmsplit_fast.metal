// SPDX-License-Identifier: Apache-2.0
// High-speed Apple Silicon Metal 3.2+ pruned split-trellis beam Viterbi encoder (t3p5, t4, t5, t6).
// Bit-identical with pmsplit_encode_ref (and pmsplit.cu encode_pass) on every finite input:
//   - All hot beam/slot/error tables resident in ~31.4 KB on-chip threadgroup RAM (< 32 KB limit)
//   - Ascending-M slot traversal + e0-sorted symbol pruning + m1==m0+1 2x-ILP fast path
//   - Dynamic L46 shift-binned threshold tightening + exact overflow fallback
//   - 256-bin bucket-radix + SIMD-32 register sort for both bkeys and top-K beam selection (4 barriers)
#include <metal_stdlib>
using namespace metal;

constant float QINF = as_type<float>(0x7F800000u);
constant uint NT = 256u;
constant uint NW = 8u;
constant uint NBIN = 256u;

struct SplitParams {
    uint K0[4];
    uint K1[4];
    uint maskL;
    uint maskG;
    uint maskB;
    int B, n, K, BUF;
    int L, kS_c, LG, LB, R, f_bits, is_q2, sc, delta, par0;
    float centre, unit;
    int has_cend;
    int skip_fine;
    int step_shift;
};


template <typename T, typename PtrT>
inline void sort_small8(PtrT ptr, int cnt) {
    if (cnt == 2) {
        T a = ptr[0], b = ptr[1];
        if (a > b) { ptr[0] = b; ptr[1] = a; }
    } else if (cnt == 3) {
        T a = ptr[0], b = ptr[1], c = ptr[2];
        if (a > b) { T t = a; a = b; b = t; }
        if (b > c) { T t = b; b = c; c = t; }
        if (a > b) { T t = a; a = b; b = t; }
        ptr[0] = a; ptr[1] = b; ptr[2] = c;
    } else if (cnt == 4) {
        T a = ptr[0], b = ptr[1], c = ptr[2], d = ptr[3];
        if (a > b) { T t = a; a = b; b = t; }
        if (c > d) { T t = c; c = d; d = t; }
        if (a > c) { T t = a; a = c; c = t; }
        if (b > d) { T t = b; b = d; d = t; }
        if (b > c) { T t = b; b = c; c = t; }
        ptr[0] = a; ptr[1] = b; ptr[2] = c; ptr[3] = d;
    } else {
        for (int i = 1; i < cnt; i++) {
            T key = ptr[i];
            int j = i - 1;
            while (j >= 0 && ptr[j] > key) {
                ptr[j + 1] = ptr[j];
                j--;
            }
            ptr[j + 1] = key;
        }
    }
}

inline uint fkey(float x) { return as_type<uint>(x); }
inline float u2f(uint u) { return as_type<float>(u); }

inline uint simd_ballot_u32(bool pred) {
    return uint(uint64_t(simd_ballot(pred)));
}

inline int hist_shift(uint span) {
    if (span < NBIN) return 0;
    return 24 - int(clz(span));
}

template <bool IS_Q2>
inline uint coarse_word_t(uint A, uint B) {
    uint c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if (!IS_Q2) c += (B & 0x0F0F0F0Fu);
    return c;
}

inline threadgroup float* select_t_err_buf(threadgroup ulong* buf, threadgroup ushort* /*sbk*/) {
    return (threadgroup float*)buf;
}
inline threadgroup float* select_t_err_buf(device ulong* /*buf*/, threadgroup ushort* sbk) {
    return (threadgroup float*)sbk;
}

inline float lane_err_q(float xv, int q, float centre, float unit) {
    const float d = xv - (float(q) - centre) * unit;
    return d * d;
}

template <bool IS_Q2>
inline float step_err_exact_t(uint c, threadgroup const float* tab_err) {
    constexpr uint STRIDE = IS_Q2 ? 32u : 64u;
    const float e0 = tab_err[c & 0xFFu];
    const float e1 = tab_err[STRIDE + ((c >> 8) & 0xFFu)];
    const float e2 = tab_err[2u * STRIDE + ((c >> 16) & 0xFFu)];
    const float e3 = tab_err[3u * STRIDE + (c >> 24)];
    return ((e0 + e1) + e2) + e3;
}

template <bool IS_Q2>
inline float step_err_tail3_t(uint c, float e0, threadgroup const float* tab_err) {
    constexpr uint STRIDE = IS_Q2 ? 32u : 64u;
    const float e1 = tab_err[STRIDE + ((c >> 8) & 0xFFu)];
    const float e2 = tab_err[2u * STRIDE + ((c >> 16) & 0xFFu)];
    const float e3 = tab_err[3u * STRIDE + (c >> 24)];
    return ((e0 + e1) + e2) + e3;
}

inline float step_err_tail3_reg_q2(uint c, float e0, float reg_t1, float reg_t2, float reg_t3) {
    const float e1 = simd_shuffle(reg_t1, ushort((c >> 8) & 0x1Fu));
    const float e2 = simd_shuffle(reg_t2, ushort((c >> 16) & 0x1Fu));
    const float e3 = simd_shuffle(reg_t3, ushort((c >> 24) & 0x1Fu));
    return ((e0 + e1) + e2) + e3;
}

// SIMD-32 bitonic step for uint and ulong (Metal simd_shuffle_xor supports 32-bit; split 64-bit into uint2)
inline uint shfl_xor_u32(uint v, ushort m) { return simd_shuffle_xor(v, m); }
inline ulong shfl_xor_u64(ulong v, ushort m) {
    uint lo = simd_shuffle_xor(uint(v), m);
    uint hi = simd_shuffle_xor(uint(v >> 32), m);
    return ulong(lo) | (ulong(hi) << 32);
}

inline void warp_bitonic_step_u32(thread uint& v, uint lane, ushort j2, bool asc) {
    const uint o = shfl_xor_u32(v, j2);
    const bool upper = (lane & j2) != 0u;
    v = (upper == asc) ? max(v, o) : min(v, o);
}

inline void warp_bitonic_step_u64(thread ulong& v, uint lane, ushort j2, bool asc) {
    const ulong o = shfl_xor_u64(v, j2);
    const bool upper = (lane & j2) != 0u;
    v = (upper == asc) ? max(v, o) : min(v, o);
}

template <typename PtrT>
inline void warp_bitonic_sort32_u32(PtrT ptr, int cnt, uint lane) {
    uint v = (int(lane) < cnt) ? ptr[lane] : 0xFFFFFFFFu;
    if (cnt <= 4) {
        warp_bitonic_step_u32(v, lane, 1, (lane & 2u) == 0u);
        warp_bitonic_step_u32(v, lane, 2, true);
        warp_bitonic_step_u32(v, lane, 1, true);
    } else if (cnt <= 8) {
        for (ushort k2 = 2; k2 <= 8; k2 <<= 1) {
            const bool asc = (k2 == 8) ? true : ((lane & k2) == 0u);
            for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step_u32(v, lane, j2, asc);
        }
    } else if (cnt <= 16) {
        for (ushort k2 = 2; k2 <= 16; k2 <<= 1) {
            const bool asc = (k2 == 16) ? true : ((lane & k2) == 0u);
            for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step_u32(v, lane, j2, asc);
        }
    } else {
        for (ushort k2 = 2; k2 <= 16; k2 <<= 1) {
            const bool asc = (lane & k2) == 0u;
            for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step_u32(v, lane, j2, asc);
        }
        for (ushort j2 = 16; j2 > 0; j2 >>= 1) warp_bitonic_step_u32(v, lane, j2, true);
    }
    if (int(lane) < cnt) ptr[lane] = v;
}

inline void warp_bitonic_sort64_u32(thread uint& ka, thread uint& kb, uint lane) {
    for (ushort k2 = 2; k2 <= 16; k2 <<= 1) {
        const bool asc = (lane & k2) == 0u;
        for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            warp_bitonic_step_u32(ka, lane, j2, asc);
            warp_bitonic_step_u32(kb, lane, j2, asc);
        }
    }
    for (ushort j2 = 16; j2 > 0; j2 >>= 1) {
        warp_bitonic_step_u32(ka, lane, j2, true);
        warp_bitonic_step_u32(kb, lane, j2, false);
    }
    uint lo = min(ka, kb), hi = max(ka, kb);
    ka = lo; kb = hi;
    for (ushort j2 = 16; j2 > 0; j2 >>= 1) {
        warp_bitonic_step_u32(ka, lane, j2, true);
        warp_bitonic_step_u32(kb, lane, j2, true);
    }
}

template <typename PtrT>
inline void warp_bitonic_sort32_u64(PtrT ptr, int cnt, uint lane) {
    ulong v = (int(lane) < cnt) ? ptr[lane] : ~0ul;
    if (cnt <= 4) {
        warp_bitonic_step_u64(v, lane, 1, (lane & 2u) == 0u);
        warp_bitonic_step_u64(v, lane, 2, true);
        warp_bitonic_step_u64(v, lane, 1, true);
    } else if (cnt <= 8) {
        for (ushort k2 = 2; k2 <= 8; k2 <<= 1) {
            const bool asc = (k2 == 8) ? true : ((lane & k2) == 0u);
            for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step_u64(v, lane, j2, asc);
        }
    } else if (cnt <= 16) {
        for (ushort k2 = 2; k2 <= 16; k2 <<= 1) {
            const bool asc = (k2 == 16) ? true : ((lane & k2) == 0u);
            for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step_u64(v, lane, j2, asc);
        }
    } else {
        for (ushort k2 = 2; k2 <= 16; k2 <<= 1) {
            const bool asc = (lane & k2) == 0u;
            for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step_u64(v, lane, j2, asc);
        }
        for (ushort j2 = 16; j2 > 0; j2 >>= 1) warp_bitonic_step_u64(v, lane, j2, true);
    }
    if (int(lane) < cnt) ptr[lane] = v;
}

inline void warp_bitonic_sort64_u64(thread ulong& ka, thread ulong& kb, uint lane) {
    for (ushort k2 = 2; k2 <= 16; k2 <<= 1) {
        const bool asc = (lane & k2) == 0u;
        for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) {
            warp_bitonic_step_u64(ka, lane, j2, asc);
            warp_bitonic_step_u64(kb, lane, j2, asc);
        }
    }
    for (ushort j2 = 16; j2 > 0; j2 >>= 1) {
        warp_bitonic_step_u64(ka, lane, j2, true);
        warp_bitonic_step_u64(kb, lane, j2, false);
    }
    ulong lo = min(ka, kb), hi = max(ka, kb);
    ka = lo; kb = hi;
    for (ushort j2 = 16; j2 > 0; j2 >>= 1) {
        warp_bitonic_step_u64(ka, lane, j2, true);
        warp_bitonic_step_u64(kb, lane, j2, true);
    }
}

template <mem_flags BAR, uint NT_T, typename PtrT>
inline void bitonic_fast_u32(PtrT keys, int m, int tid, uint lane) {
    if (m <= 1) return;
    if (m <= 32) {
        if (tid < 32) warp_bitonic_sort32_u32(keys, m, lane);
        threadgroup_barrier(BAR);
        return;
    }
    int P2 = 64;
    while (P2 < m) P2 <<= 1;
    for (int i = tid; i < P2; i += int(NT_T)) {
        uint v = (i < m) ? keys[i] : 0xFFFFFFFFu;
        for (ushort k2 = 2; k2 <= 16; k2 <<= 1) {
            const bool asc = (lane & k2) == 0u;
            for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step_u32(v, lane, j2, asc);
        }
        const bool asc32 = (i & 32) == 0;
        for (ushort j2 = 16; j2 > 0; j2 >>= 1) warp_bitonic_step_u32(v, lane, j2, asc32);
        keys[i] = v;
    }
    threadgroup_barrier(BAR);
    for (int k2 = 64; k2 <= P2; k2 <<= 1) {
        for (int j2 = k2 >> 1; j2 >= 32; j2 >>= 1) {
            for (int i = tid; i < P2; i += int(NT_T)) {
                const int ix = i ^ j2;
                if (ix > i) {
                    const uint A = keys[i], Bv = keys[ix];
                    if ((A > Bv) == ((i & k2) == 0)) { keys[i] = Bv; keys[ix] = A; }
                }
            }
            threadgroup_barrier(BAR);
        }
        for (int i = tid; i < P2; i += int(NT_T)) {
            uint v = keys[i];
            const bool asc = (i & k2) == 0;
            for (ushort j2 = 16; j2 > 0; j2 >>= 1) warp_bitonic_step_u32(v, lane, j2, asc);
            keys[i] = v;
        }
        threadgroup_barrier(BAR);
    }
}

template <mem_flags BAR, uint NT_T, typename PtrT>
inline void bitonic_fast_u64(PtrT keys, int m, int tid, uint lane) {
    if (m <= 1) return;
    if (m <= 32) {
        if (tid < 32) warp_bitonic_sort32_u64(keys, m, lane);
        threadgroup_barrier(BAR);
        return;
    }
    int P2 = 64;
    while (P2 < m) P2 <<= 1;
    for (int i = tid; i < P2; i += int(NT_T)) {
        ulong v = (i < m) ? keys[i] : ~0ul;
        for (ushort k2 = 2; k2 <= 16; k2 <<= 1) {
            const bool asc = (lane & k2) == 0u;
            for (ushort j2 = k2 >> 1; j2 > 0; j2 >>= 1) warp_bitonic_step_u64(v, lane, j2, asc);
        }
        const bool asc32 = (i & 32) == 0;
        for (ushort j2 = 16; j2 > 0; j2 >>= 1) warp_bitonic_step_u64(v, lane, j2, asc32);
        keys[i] = v;
    }
    threadgroup_barrier(BAR);
    for (int k2 = 64; k2 <= P2; k2 <<= 1) {
        for (int j2 = k2 >> 1; j2 >= 32; j2 >>= 1) {
            for (int i = tid; i < P2; i += int(NT_T)) {
                const int ix = i ^ j2;
                if (ix > i) {
                    const ulong A = keys[i], Bv = keys[ix];
                    if ((A > Bv) == ((i & k2) == 0)) { keys[i] = Bv; keys[ix] = A; }
                }
            }
            threadgroup_barrier(BAR);
        }
        for (int i = tid; i < P2; i += int(NT_T)) {
            ulong v = keys[i];
            const bool asc = (i & k2) == 0;
            for (ushort j2 = 16; j2 > 0; j2 >>= 1) warp_bitonic_step_u64(v, lane, j2, asc);
            keys[i] = v;
        }
        threadgroup_barrier(BAR);
    }
}

struct FastSmemQ3 {
    float tab_err[256];       // 1024 B
    float e0s[256];           // 1024 B
    uchar ro[256];            //  256 B
    atomic_uint hist[256];    // 1024 B
    atomic_uint sci[32];      //  128 B
    float scf[16];            //   64 B
    uint bG[1024];            // 4096 B
    float bM[1024];           // 4096 B
    ushort sbk[1024];         // 2048 B
    ushort sst[1026];         // 2052 B
    ushort mem[1024];         // 2048 B
    short j_slot[1024];       // 2048 B
    uint slotA[1024];         // 4096 B
    uint slotB[1024];         // 4096 B
}; // Total = 28,100 B

struct FastSmemQ2 {
    float tab_err[128];       //  512 B (4 lanes x 32, cmax=30)
    float e0s[256];           // 1024 B
    uchar ro[256];            //  256 B
    atomic_uint hist[256];    // 1024 B
    atomic_uint sci[32];      //  128 B
    float scf[16];            //   64 B
    uint bG[1024];            // 4096 B
    float bM[1024];           // 4096 B
    ushort sbk[1024];         // 2048 B
    ushort sst[1026];         // 2052 B
    ushort mem[1024];         // 2048 B
    short j_slot[1024];       // 2048 B
    uint slotA[1024];         // 4096 B
    uint slotB[4];            //   16 B
}; // Total = 23,508 B

struct FastSmemQ3_512 {
    ulong buf[2048];          // 16384 B on-chip candidate buffer
    float tab_err[256];       //  1024 B
    float e0s[256];           //  1024 B
    uchar ro[256];            //   256 B
    atomic_uint hist[256];    //  1024 B
    atomic_uint sci[32];      //   128 B
    float scf[16];            //    64 B
    uint bG[512];             //  2048 B
    float bM[512];            //  2048 B
    ushort sbk[512];          //  1024 B
    ushort sst[514];          //  1028 B
    ushort mem[512];          //  1024 B
    short j_slot[512];        //  1024 B
    uint slotA[512];          //  2048 B
    uint slotB[512];          //  2048 B
}; // Total = 32,196 B

struct FastSmemQ2_512 {
    ulong buf[2048];          // 16384 B on-chip candidate buffer
    float tab_err[128];       //   512 B (4 lanes x 32, cmax=30)
    float e0s[256];           //  1024 B
    uchar ro[256];            //   256 B
    atomic_uint hist[256];    //  1024 B
    atomic_uint sci[32];      //   128 B
    float scf[16];            //    64 B
    uint bG[512];             //  2048 B
    float bM[512];            //  2048 B
    ushort sbk[512];          //  1024 B
    ushort sst[514];          //  1028 B
    ushort mem[512];          //  1024 B
    short j_slot[512];        //  1024 B
    uint slotA[512];          //  2048 B
    uint slotB[4];            //    16 B
}; // Total = 29,652 B (1 TG/core on 32 KiB SRAM)

struct FastSmemQ2_256 {
    ulong buf[1024];          //  8192 B on-chip candidate buffer
    float tab_err[128];       //   512 B (4 lanes x 32, cmax=30)
    float e0s[256];           //  1024 B
    uchar ro[256];            //   256 B
    atomic_uint hist[256];    //  1024 B
    atomic_uint sci[32];      //   128 B
    float scf[16];            //    64 B
    uint bG[256];             //  1024 B
    float bM[256];            //  1024 B
    ushort sbk[256];          //   512 B
    ushort sst[258];          //   516 B
    ushort mem[256];          //   512 B
    short j_slot[256];        //   512 B
    uint slotA[256];          //  1024 B
    uint slotB[1];            //     4 B
}; // Total = 16,324 B <= 16,384 B (2 resident TGs/core on 32 KiB SRAM!)

struct FastSmemQ2_128 {
    ulong buf[512];           //  4096 B on-chip candidate buffer
    float tab_err[128];       //   512 B (4 lanes x 32, cmax=30)
    float e0s[256];           //  1024 B
    uchar ro[256];            //   256 B
    atomic_uint hist[256];    //  1024 B
    atomic_uint sci[32];      //   128 B
    float scf[16];            //    64 B
    uint bG[256];             //  1024 B (256 slots needed by KSC==6 Step 2b symK table + Step 4 bin_off!)
    float bM[128];            //   512 B
    ushort sbk[128];          //   256 B
    ushort sst[130];          //   260 B
    ushort mem[128];          //   256 B
    short j_slot[128];        //   256 B
    uint slotA[128];          //   512 B
    uint slotB[1];            //     4 B
}; // Total = 10,184 B <= 10,922 B (3 resident TGs/core on 32 KiB SRAM!)


template <bool IS_Q2, int KSC, bool ONCHIP_BUF, uint NT_T, typename SmemT, typename BufU64Ptr, typename BufU32Ptr, typename BufU8Ptr>
inline void pmsplit_fast_impl(
    threadgroup SmemT& sm,
    BufU64Ptr buf,
    device ulong* my_spill,
    device const float* X,
    device const int* cstart,
    device const int* cend,
    device uint* bt_all,
    device long* states_out,
    device int* status_out,
    constant SplitParams& p,
    int b, int tid, uint wid, uint lane) {
    if (b >= p.B) return;
    constexpr uint NW_T = NT_T >> 5;
    constexpr int MAX_REG = ONCHIP_BUF ? 8 : 16;
    constexpr int R = 1 << KSC;
    constexpr uint SYM_MASK = uint(R - 1);
    constexpr int cmax = IS_Q2 ? 30 : 45;
    const int K = p.K, n = p.n, BUF = p.BUF;
    const int nf = 1 << p.f_bits;

    threadgroup float* tab_err = sm.tab_err;
    threadgroup float* e0s = sm.e0s;
    threadgroup uchar* ro = sm.ro;
    threadgroup atomic_uint* hist = sm.hist;
    threadgroup atomic_uint* sci = sm.sci;
    threadgroup float* scf = sm.scf;
    threadgroup uint* bG = sm.bG;
    threadgroup float* bM = sm.bM;
    threadgroup ushort* sbk = sm.sbk;
    threadgroup ushort* sst = sm.sst;
    threadgroup ushort* mem = sm.mem;
    threadgroup short* j_slot = sm.j_slot;
    threadgroup uint* slotA = sm.slotA;
    threadgroup uint* slotB = sm.slotB;

    constexpr mem_flags BUF_BAR = ONCHIP_BUF ? mem_flags::mem_threadgroup : mem_flags::mem_device;
    constexpr mem_flags BUF_TG_BAR = ONCHIP_BUF ? mem_flags::mem_threadgroup : (mem_flags::mem_device | mem_flags::mem_threadgroup);
    device uint* bt_tbl = bt_all;
    device const float* xs = X + ulong(b) * ulong(p.step_shift > 0 ? 64 : n) * 4ul;

    const int st = cstart[b];
    const int en = p.has_cend ? cend[b] : -1;
    const bool fused_close = (en >= 0 && n >= 4 && p.LG == 3 * KSC);
    const int T_main = fused_close ? (n - 4) : n;

    if (tid == 0) {
        // Host zero-initializes status_out before dispatch so non-zero errors stay sticky across multi-step LDLQ.
        bG[0] = uint(st) & p.maskG;
        bM[0] = 0.0f;
        atomic_store_explicit(&sci[0], 1u, memory_order_relaxed);
        scf[6] = 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t = 0; t < T_main; t++) {
        const int Kcur = int(atomic_load_explicit(&sci[0], memory_order_relaxed));
        if (Kcur == 0) {
            if (tid == 0) status_out[b] = -1 - t;
            return;
        }
        const int ph = (t + p.par0) & 3;
        const uint K0p = p.K0[ph];
        const uint K1p = IS_Q2 ? 0u : p.K1[ph];

        // 1. Build tab_err (4 x 32 for IS_Q2, 4 x 64 for Q3) + per-lane min errors emin[0..3]
        if (IS_Q2) {
            if (tid < 128) {
                const int v = tid >> 5;
                const int cv = tid & 31;
                float best_e = QINF;
                if (cv <= cmax) {
                    const int xt = (p.step_shift > 0) ? ((t + p.step_shift) & 63) : t;
                    const float xv = xs[4 * xt + v];
                    const int base_q = p.sc * cv;
                    for (int f = 0; f < nf; f++) {
                        const float e = lane_err_q(xv, base_q + p.delta * f, p.centre, p.unit);
                        if (e < best_e) best_e = e;
                    }
                }
                tab_err[tid] = best_e;
                const float wmin = simd_min(best_e);
                if (lane == 0) scf[v] = wmin;
            }
            for (int hi = tid; hi < int(NBIN); hi += int(NT_T)) {
                atomic_store_explicit(&hist[hi], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float e0123 = scf[0] + scf[1]; e0123 += scf[2]; e0123 += scf[3];
                scf[4] = e0123;
                atomic_store_explicit(&sci[1], 0u, memory_order_relaxed);
            }
        } else {
            const int v = tid >> 6;
            const int cv = tid & 63;
            float best_e = QINF;
            if (cv <= cmax) {
                const int xt = (p.step_shift > 0) ? ((t + p.step_shift) & 63) : t;
                const float xv = xs[4 * xt + v];
                const int base_q = p.sc * cv;
                for (int f = 0; f < nf; f++) {
                    const float e = lane_err_q(xv, base_q + p.delta * f, p.centre, p.unit);
                    if (e < best_e) best_e = e;
                }
            }
            tab_err[tid] = best_e;
            const float wmin = simd_min(best_e);
            if (lane == 0) scf[8 + wid] = wmin;
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                const float em0 = min(scf[8], scf[9]);
                const float em1 = min(scf[10], scf[11]);
                const float em2 = min(scf[12], scf[13]);
                const float em3 = min(scf[14], scf[15]);
                scf[0] = em0; scf[1] = em1; scf[2] = em2; scf[3] = em3;
                float e0123 = em0 + em1; e0123 += em2; e0123 += em3;
                scf[4] = e0123;
                atomic_store_explicit(&sci[1], 0u, memory_order_relaxed);
            }
        }

        // 2. Group current beam via 256-bin bucket-radix sort on u32 bkeys32 = (bk << 12) | j + parallel slot build
        if (Kcur == 1) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                const uint g0_cur = bG[0];
                sbk[0] = ushort(g0_cur & p.maskB);
                sst[0] = 0; sst[1] = 1;
                mem[0] = 0; j_slot[0] = 0;
                const uint hi = (g0_cur << KSC) & p.maskL;
                slotA[0] = hi * K0p;
                if (!IS_Q2) slotB[0] = hi * K1p;
                atomic_store_explicit(&sci[1], 1u, memory_order_relaxed);
            }
        } else {
            BufU32Ptr bkeys32 = (BufU32Ptr)buf;
            if (Kcur <= 64 || NT_T == 128u) {
                for (int j = tid; j < Kcur; j += int(NT_T)) {
                    bkeys32[j] = ((bG[j] & p.maskB) << 12) | uint(j);
                    j_slot[j] = short(-1);
                }
                threadgroup_barrier(BUF_TG_BAR);
                bitonic_fast_u32<BUF_BAR, NT_T>(bkeys32, Kcur, tid, lane);
            } else {
                // 256-bin bucket-radix sort (NT_T == 256); for KSC==6, hist is unused in Step 2b!
                threadgroup atomic_uint* bin_cnt = (threadgroup atomic_uint*)slotA;
                threadgroup uint* bin_off = (sizeof(sm.slotA) >= 2048)
                    ? (((threadgroup uint*)slotA) + 256)
                    : ((KSC == 6) ? (threadgroup uint*)hist : slotB);
                threadgroup atomic_uint* bin_cur = (threadgroup atomic_uint*)e0s;
                const int bk_shift = (p.LB > 8) ? (p.LB - 8) : 0;
                atomic_store_explicit(&bin_cnt[tid], 0u, memory_order_relaxed);
                for (int j = tid; j < Kcur; j += int(NT_T)) j_slot[j] = short(-1);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int j = tid; j < Kcur; j += int(NT_T)) {
                    const uint bk = bG[j] & p.maskB;
                    atomic_fetch_add_explicit(&bin_cnt[bk >> bk_shift], 1u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                {
                    const uint c_my = atomic_load_explicit(&bin_cnt[tid], memory_order_relaxed);
                    const uint ex_my = simd_prefix_exclusive_sum(c_my);
                    const uint w_mx = simd_max(c_my);
                    if (lane == 31) atomic_store_explicit(&sci[16 + wid], ex_my + c_my, memory_order_relaxed);
                    if (lane == 0) atomic_store_explicit(&sci[24 + wid], w_mx, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0) {
                        const uint ws = (lane < NW_T) ? atomic_load_explicit(&sci[16 + lane], memory_order_relaxed) : 0u;
                        const uint wx = (lane < NW_T) ? atomic_load_explicit(&sci[24 + lane], memory_order_relaxed) : 0u;
                        const uint wex = simd_prefix_exclusive_sum(ws);
                        const uint gmx = simd_max(wx);
                        if (lane < NW_T) atomic_store_explicit(&sci[16 + lane], wex, memory_order_relaxed);
                        if (lane == 0) atomic_store_explicit(&sci[15], gmx, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint off_v = atomic_load_explicit(&sci[16 + wid], memory_order_relaxed) + ex_my;
                    bin_off[tid] = off_v;
                    atomic_store_explicit(&bin_cur[tid], off_v, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int j = tid; j < Kcur; j += int(NT_T)) {
                    const uint bk = bG[j] & p.maskB;
                    const uint pos = atomic_fetch_add_explicit(&bin_cur[bk >> bk_shift], 1u, memory_order_relaxed);
                    bkeys32[pos] = (bk << 12) | uint(j);
                }
                threadgroup_barrier(BUF_TG_BAR);
                const uint mx = atomic_load_explicit(&sci[15], memory_order_relaxed);
                if (mx <= 64u) {
                    {
                        const int cnt_t = int(atomic_load_explicit(&bin_cnt[tid], memory_order_relaxed));
                        if (cnt_t >= 2 && cnt_t <= 8) {
                            sort_small8<uint>(bkeys32 + bin_off[tid], cnt_t);
                        }
                    }
                    if (mx > 8u) {
                        for (int bi = int(wid); bi < int(NBIN); bi += int(NW_T)) {
                            const int cnt_b = int(atomic_load_explicit(&bin_cnt[bi], memory_order_relaxed));
                            if (cnt_b <= 8) continue;
                            BufU32Ptr ptr = bkeys32 + bin_off[bi];
                            if (cnt_b <= 32) {
                                warp_bitonic_sort32_u32(ptr, cnt_b, lane);
                            } else {
                                uint ka = ptr[lane];
                                uint kb = (int(lane) + 32 < cnt_b) ? ptr[lane + 32] : 0xFFFFFFFFu;
                                warp_bitonic_sort64_u32(ka, kb, lane);
                                ptr[lane] = ka;
                                if (int(lane) + 32 < cnt_b) ptr[lane + 32] = kb;
                            }
                        }
                    }
                    threadgroup_barrier(BUF_BAR);
                } else {
                    bitonic_fast_u32<BUF_BAR, NT_T>(bkeys32, Kcur, tid, lane);
                }
            }

            // Parallel slot build
            int ns_base = 0;
            for (int base = 0; base < Kcur; base += int(NT_T)) {
                const int i = base + tid;
                bool is_new = false;
                uint bk = 0;
                ushort j_val = 0;
                if (i < Kcur) {
                    const uint kv = bkeys32[i];
                    bk = kv >> 12;
                    j_val = ushort(kv & 0xFFFu);
                    mem[i] = j_val;
                    const uint hi = (bG[j_val] << KSC) & p.maskL;
                    slotA[i] = hi * K0p;
                    if (!IS_Q2) slotB[i] = hi * K1p;
                    is_new = (i == 0) || (bk != (bkeys32[i - 1] >> 12));
                }
                const uint bm = simd_ballot_u32(is_new);
                const uint r_in_w = popcount(bm & ((1u << lane) - 1u));
                if (lane == 0) atomic_store_explicit(&sci[16 + wid], popcount(bm), memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (wid == 0) {
                    const uint v = (lane < NW_T) ? atomic_load_explicit(&sci[16 + lane], memory_order_relaxed) : 0u;
                    const uint excl = simd_prefix_exclusive_sum(v);
                    if (lane < NW_T) atomic_store_explicit(&sci[16 + lane], uint(ns_base) + excl, memory_order_relaxed);
                    if (lane == NW_T - 1u) atomic_store_explicit(&sci[1], uint(ns_base) + excl + v, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (is_new) {
                    const uint s = atomic_load_explicit(&sci[16 + wid], memory_order_relaxed) + r_in_w;
                    sbk[s] = ushort(bk);
                    sst[s] = ushort(i);
                    j_slot[j_val] = short(s);
                }
                ns_base = int(atomic_load_explicit(&sci[1], memory_order_relaxed));
                if (base + int(NT_T) < Kcur) threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) sst[ns_base] = ushort(Kcur);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. Precompute e0-sorted symbol tables (symK, e0s, e0lb, ro)
        if (KSC == 8) {
            threadgroup uchar* sym_c0_tmp = ((threadgroup uchar*)hist) + 512;
            {
                const uint A0 = uint(tid) * K0p;
                const uint B0 = IS_Q2 ? 0u : (uint(tid) * K1p);
                const uint c0 = (A0 & 0x0Fu) + ((A0 >> 4) & 0x0Fu) + (IS_Q2 ? 0u : (B0 & 0x0Fu));
                sym_c0_tmp[tid] = uchar(c0);
                atomic_fetch_add_explicit(&hist[c0], 1u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (wid == 0) {
                const float ea = (int(lane) <= cmax) ? tab_err[lane] : QINF;
                const float eb = (int(lane) + 32 <= cmax) ? tab_err[lane + 32] : QINF;
                ulong ka = (ulong(fkey(ea)) << 8) | ulong(lane);
                ulong kb = (ulong(fkey(eb)) << 8) | ulong(lane + 32);
                warp_bitonic_sort64_u64(ka, kb, lane);
                const uint c0_a = uint(ka & 63ul);
                const uint c0_b = uint(kb & 63ul);
                const uint cnt_a = (int(lane) <= cmax) ? atomic_load_explicit(&hist[c0_a], memory_order_relaxed) : 0u;
                const uint cnt_b = (int(lane) + 32 <= cmax) ? atomic_load_explicit(&hist[c0_b], memory_order_relaxed) : 0u;
                const uint off_a = simd_prefix_exclusive_sum(cnt_a);
                const uint tot_a = simd_shuffle(off_a + cnt_a, 31);
                const uint off_b = tot_a + simd_prefix_exclusive_sum(cnt_b);
                if (int(lane) <= cmax) atomic_store_explicit(&hist[64 + c0_a], off_a, memory_order_relaxed);
                if (int(lane) + 32 <= cmax) atomic_store_explicit(&hist[64 + c0_b], off_b, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                threadgroup uint2* symK = (threadgroup uint2*)bG;
                const uint c0 = uint(sym_c0_tmp[tid]);
                const uint pos = atomic_fetch_add_explicit(&hist[64 + c0], 1u, memory_order_relaxed);
                ro[pos] = uchar(tid);
                e0s[pos] = tab_err[c0];
                symK[pos] = uint2(uint(tid) * K0p, IS_Q2 ? 0u : (uint(tid) * K1p));
            }
        } else {
            // KSC == 6: 4 warp-groups q=0..3 sort their 64 symbols each by e0 ascending!
            if (wid < 4u) {
                const uint q = wid;
                const uint sym_a = lane, sym_b = lane + 32u;
                const uint x_a = (q << 6) | sym_a, x_b = (q << 6) | sym_b;
                const uint Aa = x_a * K0p, Ba = IS_Q2 ? 0u : (x_a * K1p);
                const uint Ab = x_b * K0p, Bb = IS_Q2 ? 0u : (x_b * K1p);
                const uint c0_a = (Aa & 0x0Fu) + ((Aa >> 4) & 0x0Fu) + (IS_Q2 ? 0u : (Ba & 0x0Fu));
                const uint c0_b = (Ab & 0x0Fu) + ((Ab >> 4) & 0x0Fu) + (IS_Q2 ? 0u : (Bb & 0x0Fu));
                ulong ka = (ulong(fkey(tab_err[c0_a])) << 8) | ulong(sym_a);
                ulong kb = (ulong(fkey(tab_err[c0_b])) << 8) | ulong(sym_b);
                warp_bitonic_sort64_u64(ka, kb, lane);
                const uint base_q = q << 6;
                const uint sa = uint(ka & 63ul), sb = uint(kb & 63ul);
                const float e0a = u2f(uint(ka >> 8)), e0b = u2f(uint(kb >> 8));
                threadgroup uint2* symK = (threadgroup uint2*)bG;
                ro[base_q + lane] = uchar(sa);
                ro[base_q + lane + 32u] = uchar(sb);
                e0s[base_q + lane] = e0a; e0s[base_q + lane + 32u] = e0b;
                if (IS_Q2) { bG[base_q + lane] = sa * K0p; bG[base_q + lane + 32u] = sb * K0p; } else { symK[base_q + lane] = uint2(sa * K0p, sa * K1p); symK[base_q + lane + 32u] = uint2(sb * K0p, sb * K1p); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int nslots = int(atomic_load_explicit(&sci[1], memory_order_relaxed));
        const float em1_r = scf[1], em2_r = scf[2], em3_r = scf[3];
        const float emin0123 = scf[4];
        const float Mmin = bM[0];
        const int cdd = n - 1 - t;
        const bool end_exact = (!fused_close && en >= 0 && t == n - 1);
        const uint end_u = uint(en) & p.maskG;
        const int cbits = (!fused_close && en >= 0 && cdd >= 1 && p.LG - cdd * KSC > 0) ? (p.LG - cdd * KSC) : 0;
        const uint cmask = cbits > 0 ? ((1u << cbits) - 1u) : 0u;
        const uint cval = cbits > 0 ? ((uint(en) >> (cdd * KSC)) & cmask) : 0u;
        const bool no_end_filter = (!end_exact) && (cbits == 0);

        // 3. Ascending-M pruned candidate collection with dynamic L46 threshold tightening!
        const float base_f = Mmin + emin0123;
        const uint u_base_step = fkey(max(base_f, 0.0f));
        if (tid == 0) {
            const bool small_step = (nslots * R <= BUF) || end_exact;
            if (small_step) {
                scf[7] = QINF;
            } else {
                const float tmul_use = (KSC == 8) ? 2.3f : ((BUF <= 1024) ? 1.85f : 2.5f);
                const float sp = max(scf[6] * tmul_use, max(1e-4f, base_f * 1e-6f));
                float T0 = base_f + sp;
                if (!(T0 > base_f)) T0 = u2f(min(u_base_step + 1u, 0x7F800000u));
                scf[7] = T0;
            }
            atomic_store_explicit(&sci[5], u_base_step, memory_order_relaxed);
            atomic_store_explicit(&sci[6], 0x7F800000u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float reg_t1 = IS_Q2 ? tab_err[32u + lane] : 0.0f;
        const float reg_t2 = IS_Q2 ? tab_err[64u + lane] : 0.0f;
        const float reg_t3 = IS_Q2 ? tab_err[96u + lane] : 0.0f;

        int n_collected = 0;
        for (int pass = 0; pass < 24; pass++) {
            const float T = scf[7];
            const uint u_T0 = fkey(T);
            const bool use_l46 = (T < QINF) && (u_T0 > u_base_step + 256u);
            const int sh_l46 = use_l46 ? hist_shift(u_T0 - u_base_step) : 0;
            if (use_l46) {
                for (int hi = tid; hi < int(NBIN); hi += int(NT_T)) {
                    atomic_store_explicit(&hist[hi], 0u, memory_order_relaxed);
                }
            }
            if (tid == 0) {
                atomic_store_explicit(&sci[2], 0u, memory_order_relaxed); // cnt
                atomic_store_explicit(&sci[3], 0u, memory_order_relaxed); // j cursor
                atomic_store_explicit(&sci[11], u_T0, memory_order_relaxed); // dynamic u_Twork
                atomic_store_explicit(&sci[12], uint(K), memory_order_relaxed); // next L46 tighten trigger
                atomic_store_explicit(&sci[13], 0u, memory_order_relaxed); // L46 lock
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const int j_chunk = (NT_T == 128u || BUF <= 1024) ? ((Kcur >= 64) ? 4 : 1) : ((Kcur >= 256) ? 8 : 1);
            const int cap_tot = 2 * BUF;

            while (true) {
                int j0 = 0;
                uint u_tw = u_T0;
                if (lane == 0) {
                    j0 = int(atomic_fetch_add_explicit(&sci[3], uint(j_chunk), memory_order_relaxed));
                    if (use_l46) u_tw = atomic_load_explicit(&sci[11], memory_order_relaxed);
                }
                j0 = simd_shuffle(j0, 0);
                if (j0 >= Kcur) break;
                float T_work = use_l46 ? u2f(simd_shuffle(u_tw, 0)) : T;
                if (bM[j0] + emin0123 >= T_work) break;
                const int j_end = min(j0 + j_chunk, Kcur);

                threadgroup const uint2* symK = (threadgroup const uint2*)bG;
                const float em123_sum = (em1_r + em2_r) + em3_r;
                for (int j = j0; j < j_end; j++) {
                    const int s = int(j_slot[j]);
                    if (s < 0) continue;
                    if (use_l46 && j > j0) {
                        uint uw_j = 0u;
                        if (lane == 0) uw_j = atomic_load_explicit(&sci[11], memory_order_relaxed);
                        T_work = u2f(simd_shuffle(uw_j, 0));
                    }
                    const float m_min = bM[j];
                    if (m_min + emin0123 >= T_work) break;
                    const float gap_j = T_work - m_min;
                    float e0_cap = (T_work >= QINF) ? QINF : ((gap_j - em123_sum) + fmax(gap_j, 1e-30f) * 1e-5f);
                    const int m0 = int(sst[s]), m1 = int(sst[s + 1]);
                    const uint bk = uint(sbk[s]);
                    const int q_base = (KSC == 6) ? (int(bk & 3u) << 6) : 0;

                    if (m1 == m0 + 1 && no_end_filter) {
                        // Ultra-fast 2x-ILP single-member slot path (64 symbols/iter, zero multiplies, hoisted e0_cap!)
                        const uint sA = slotA[m0];
                        const uint sB = IS_Q2 ? 0u : slotB[m0];
                        for (int i0 = 0; i0 < R; i0 += 64) {
                            const int idx_g = q_base + i0;
                            if (e0s[idx_g] >= e0_cap) break;
                            const bool do_b = (e0s[idx_g + 32] < e0_cap);
                            bool ha = false, hb = false;
                            float csta = QINF, cstb = QINF;
                            const int ia = idx_g + int(lane);
                            const int ib = idx_g + 32 + int(lane);
                            if (do_b && (e0s[idx_g + 63] < e0_cap)) {
                                // Full 64-lane unpredicated 2x-ILP hot path!
                                const float e0a = e0s[ia];
                                const float e0b = e0s[ib];
                                uint ca, cb;
                                if (IS_Q2) {
                                    ca = coarse_word_t<true>(sA + bG[ia], 0u);
                                    cb = coarse_word_t<true>(sA + bG[ib], 0u);
                                } else {
                                    const uint2 ka = symK[ia];
                                    const uint2 kb = symK[ib];
                                    ca = coarse_word_t<false>(sA + ka.x, sB + ka.y);
                                    cb = coarse_word_t<false>(sA + kb.x, sB + kb.y);
                                }
                                if (IS_Q2) {
                                    csta = m_min + step_err_tail3_reg_q2(ca, e0a, reg_t1, reg_t2, reg_t3);
                                    cstb = m_min + step_err_tail3_reg_q2(cb, e0b, reg_t1, reg_t2, reg_t3);
                                } else {
                                    const float e1a = tab_err[64u + ((ca >> 8) & 0xFFu)];
                                    const float e1b = tab_err[64u + ((cb >> 8) & 0xFFu)];
                                    const float e2a = tab_err[128u + ((ca >> 16) & 0xFFu)];
                                    const float e2b = tab_err[128u + ((cb >> 16) & 0xFFu)];
                                    const float e3a = tab_err[192u + (ca >> 24)];
                                    const float e3b = tab_err[192u + (cb >> 24)];
                                    csta = m_min + (((e0a + e1a) + e2a) + e3a);
                                    cstb = m_min + (((e0b + e1b) + e2b) + e3b);
                                }
                                ha = (csta < T_work);
                                hb = (cstb < T_work);
                            } else if (do_b) {
                                const float e0a = e0s[ia];
                                const uint ca = IS_Q2 ? coarse_word_t<true>(sA + bG[ia], 0u) : coarse_word_t<false>(sA + symK[ia].x, sB + symK[ia].y);
                                csta = m_min + (IS_Q2 ? step_err_tail3_reg_q2(ca, e0a, reg_t1, reg_t2, reg_t3) : step_err_tail3_t<false>(ca, e0a, tab_err));
                                ha = (csta < T_work);
                                const float e0b = e0s[ib];
                                if (e0b < e0_cap) {
                                    const uint cb = IS_Q2 ? coarse_word_t<true>(sA + bG[ib], 0u) : coarse_word_t<false>(sA + symK[ib].x, sB + symK[ib].y);
                                    cstb = m_min + step_err_tail3_t<IS_Q2>(cb, e0b, tab_err);
                                    hb = (cstb < T_work);
                                }
                            } else {
                                const float e0a = e0s[ia];
                                if (e0a < e0_cap) {
                                    const uint ca = IS_Q2 ? coarse_word_t<true>(sA + bG[ia], 0u) : coarse_word_t<false>(sA + symK[ia].x, sB + symK[ia].y);
                                    csta = m_min + step_err_tail3_t<IS_Q2>(ca, e0a, tab_err);
                                    ha = (csta < T_work);
                                }
                            }
                            const uint bma = simd_ballot_u32(ha);
                            const uint bmb = simd_ballot_u32(hb);
                            if (bma | bmb) {
                                const uint na = popcount(bma);
                                const uint nb = popcount(bmb);
                                const uint n_h = na + nb;
                                uint bw = 0;
                                if (lane == 0) bw = atomic_fetch_add_explicit(&sci[2], n_h, memory_order_relaxed);
                                bw = simd_shuffle(bw, 0);
                                if (ha) {
                                    const uint pos = bw + popcount(bma & ((1u << lane) - 1u));
                                    const uint uc = fkey(csta);
                                    const uint u = (bk << KSC) | uint(ro[ia]);
                                    const ulong kv = (KSC == 6)
                                        ? ((ulong(uc) << 32) | (ulong(u) << 12) | ulong(mem[m0]))
                                        : ((ulong(uc) << 32) | ulong(u));
                                    if (int(pos) < BUF) buf[pos] = kv;
                                    else if (int(pos) < cap_tot) my_spill[int(pos) - BUF] = kv;
                                    if (use_l46 && uc < u_T0) {
                                        const uint hbin = (uc > u_base_step) ? ((uc - u_base_step) >> sh_l46) : 0u;
                                        atomic_fetch_add_explicit(&hist[min(hbin, NBIN - 1u)], 1u, memory_order_relaxed);
                                    }
                                }
                                if (hb) {
                                    const uint pos = bw + na + popcount(bmb & ((1u << lane) - 1u));
                                    const uint uc = fkey(cstb);
                                    const uint u = (bk << KSC) | uint(ro[ib]);
                                    const ulong kv = (KSC == 6)
                                        ? ((ulong(uc) << 32) | (ulong(u) << 12) | ulong(mem[m0]))
                                        : ((ulong(uc) << 32) | ulong(u));
                                    if (int(pos) < BUF) buf[pos] = kv;
                                    else if (int(pos) < cap_tot) my_spill[int(pos) - BUF] = kv;
                                    if (use_l46 && uc < u_T0) {
                                        const uint hbin = (uc > u_base_step) ? ((uc - u_base_step) >> sh_l46) : 0u;
                                        atomic_fetch_add_explicit(&hist[min(hbin, NBIN - 1u)], 1u, memory_order_relaxed);
                                    }
                                }
                                // L46 mid-pass T_work tightening!
                                if (use_l46 && int(bw + n_h) >= int(atomic_load_explicit(&sci[12], memory_order_relaxed))) {
                                    bool won = false;
                                    if (lane == 0) {
                                        uint zero = 0u;
                                        won = atomic_compare_exchange_weak_explicit(&sci[13], &zero, 1u, memory_order_relaxed, memory_order_relaxed);
                                    }
                                    if (simd_shuffle(won ? 1 : 0, 0)) {
                                        uint acc = 0, eb = NBIN - 1u;
                                        for (int b0 = 0; b0 < int(NBIN); b0 += 32) {
                                            const uint hv = atomic_load_explicit(&hist[b0 + lane], memory_order_relaxed);
                                            const uint inc = simd_prefix_inclusive_sum(hv);
                                            const uint hb2 = simd_ballot_u32(int(acc + inc) >= K);
                                            if (hb2) { eb = uint(b0) + ctz(hb2); break; }
                                            acc += simd_shuffle(inc, 31);
                                        }
                                        if (lane == 0) {
                                            if (eb < NBIN - 1u) {
                                                const uint u_new = u_base_step + ((eb + 1u) << sh_l46);
                                                if (u_new > u_base_step && u_new < u_T0) {
                                                    atomic_fetch_min_explicit(&sci[11], u_new, memory_order_relaxed);
                                                }
                                            }
                                            atomic_fetch_add_explicit(&sci[12], uint(max(64, K >> 3)), memory_order_relaxed);
                                            atomic_store_explicit(&sci[13], 0u, memory_order_relaxed);
                                        }
                                        uint uw = 0;
                                        if (lane == 0) uw = atomic_load_explicit(&sci[11], memory_order_relaxed);
                                        T_work = u2f(simd_shuffle(uw, 0));
                                        const float gap_n = T_work - m_min;
                                        e0_cap = (T_work >= QINF) ? QINF : ((gap_n - em123_sum) + fmax(gap_n, 1e-30f) * 1e-5f);
                                    }
                                }
                            }
                            if (!do_b) break;
                        }
                    } else {
                        // Multi-member slot or end-constrained path (with precomputed symK & hoisted e0_cap!)
                        for (int i0 = 0; i0 < R; i0 += 32) {
                            const int idx_g = q_base + i0;
                            if (e0s[idx_g] >= e0_cap) break;
                            const int ii = idx_g + int(lane);
                            const uint sym_v = uint(ro[ii]);
                            const uint u = (bk << KSC) | sym_v;
                            bool ok = true;
                            if (end_exact && u != end_u) ok = false;
                            if (cbits > 0 && (u & cmask) != cval) ok = false;
                            float best = T_work;
                            int best_pj = 0x7FFF;
                            if (ok) {
                                const float e0v = e0s[ii];
                                if (e0v < e0_cap) {
                                    const uint skx = IS_Q2 ? bG[ii] : symK[ii].x;
                                    const uint sky = IS_Q2 ? 0u : symK[ii].y;
                                    const float e0_em = e0v + em123_sum * 0.999999f;
                                    for (int m = m0; m < m1; m++) {
                                        const int pj = int(mem[m]);
                                        const float M = bM[pj];
                                        if (M + e0_em > best) break;
                                        const uint c = coarse_word_t<IS_Q2>(slotA[m] + skx, IS_Q2 ? 0u : (slotB[m] + sky));
                                        const float cst = M + step_err_tail3_t<IS_Q2>(c, e0v, tab_err);
                                        if (cst < best || (cst == best && pj < best_pj)) { best = cst; best_pj = pj; }
                                    }
                                }
                            }
                            const bool hit = ok && (best < T_work);
                            const uint bm = simd_ballot_u32(hit);
                            if (bm) {
                                const uint n_h = popcount(bm);
                                uint bw = 0;
                                if (lane == 0) bw = atomic_fetch_add_explicit(&sci[2], n_h, memory_order_relaxed);
                                bw = simd_shuffle(bw, 0);
                                if (hit) {
                                    const uint pos = bw + popcount(bm & ((1u << lane) - 1u));
                                    const uint uc = fkey(best);
                                    const ulong kv = (KSC == 6)
                                        ? ((ulong(uc) << 32) | (ulong(u) << 12) | ulong(best_pj))
                                        : ((ulong(uc) << 32) | ulong(u));
                                    if (int(pos) < BUF) buf[pos] = kv;
                                    else if (int(pos) < cap_tot) my_spill[int(pos) - BUF] = kv;
                                    if (use_l46 && uc < u_T0) {
                                        const uint hbin = (uc > u_base_step) ? ((uc - u_base_step) >> sh_l46) : 0u;
                                        atomic_fetch_add_explicit(&hist[min(hbin, NBIN - 1u)], 1u, memory_order_relaxed);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(BUF_TG_BAR);

            const int cnt = int(atomic_load_explicit(&sci[2], memory_order_relaxed));
            const uint u_Tfinal = use_l46 ? atomic_load_explicit(&sci[11], memory_order_relaxed) : u_T0;

            if (cnt <= BUF && (cnt >= K || T == QINF)) {
                n_collected = cnt;
                break;
            }
            if (cnt > BUF && cnt <= cap_tot) {
                if (ONCHIP_BUF) threadgroup_barrier(mem_flags::mem_device);
                // Fast in-buffer spill filter using 256-bin histogram over buf + my_spill (ZERO re-evaluation!)
                uint g_lo = u_base_step;
                uint g_hi = min(u_Tfinal, 0x7F800000u);
                bool resolved = false;
                for (int gi = 0; gi < 6 && g_lo + 1u < g_hi; gi++) {
                    const int sh = hist_shift(g_hi - g_lo);
                    for (int hi = tid; hi < int(NBIN); hi += int(NT_T)) {
                        atomic_store_explicit(&hist[hi], 0u, memory_order_relaxed);
                    }
                    if (tid == 0) atomic_store_explicit(&sci[9], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint nlt = 0;
                    for (int i = tid; i < cnt; i += int(NT_T)) {
                        const ulong kv = (i < BUF) ? buf[i] : my_spill[i - BUF];
                        const uint uc = uint(kv >> 32);
                        if (uc < g_hi) {
                            if (uc < g_lo) nlt++;
                            else atomic_fetch_add_explicit(&hist[(uc - g_lo) >> sh], 1u, memory_order_relaxed);
                        }
                    }
                    nlt = simd_sum(nlt);
                    if (lane == 0 && nlt) atomic_fetch_add_explicit(&sci[9], nlt, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0) {
                        uint acc = atomic_load_explicit(&sci[9], memory_order_relaxed);
                        uint eb = NBIN - 1u, prev = acc;
                        for (int b0 = 0; b0 < int(NBIN); b0 += 32) {
                            const uint hv = atomic_load_explicit(&hist[b0 + lane], memory_order_relaxed);
                            const uint inc = simd_prefix_inclusive_sum(hv);
                            const uint hb = simd_ballot_u32(int(acc + inc) >= K);
                            if (hb) {
                                const uint lh = ctz(hb);
                                eb = uint(b0) + lh;
                                prev = acc + simd_shuffle(inc - hv, lh);
                                break;
                            }
                            acc += simd_shuffle(inc, 31);
                        }
                        if (lane == 0) {
                            atomic_store_explicit(&sci[7], eb, memory_order_relaxed);
                            atomic_store_explicit(&sci[8], prev + atomic_load_explicit(&hist[eb], memory_order_relaxed), memory_order_relaxed);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint eb = atomic_load_explicit(&sci[7], memory_order_relaxed);
                    const int c_le = int(atomic_load_explicit(&sci[8], memory_order_relaxed));
                    const uint nlo = g_lo + (eb << sh);
                    uint nhi = g_lo + ((eb + 1u) << sh);
                    if (nhi <= nlo) nhi = nlo + 1u;
                    if (nhi > g_hi) nhi = g_hi;
                    g_lo = nlo; g_hi = nhi;
                    if (c_le >= K && c_le <= BUF) {
                        // Compact all < g_hi from buf + my_spill into buf[0..c_le)
                        ulong k_reg[MAX_REG];
                        uint km = 0u;
                        const int n_buf = min(cnt, BUF);
                        const int n_reg = (n_buf + int(NT_T) - 1) / int(NT_T);
                        for (int r = 0; r < n_reg && r < MAX_REG; r++) {
                            const int idx = r * int(NT_T) + tid;
                            if (idx < n_buf) {
                                const ulong kv = buf[idx];
                                k_reg[r] = kv;
                                if (uint(kv >> 32) < g_hi) km |= (1u << r);
                            }
                        }
                        threadgroup_barrier(BUF_BAR);
                        if (tid == 0) atomic_store_explicit(&sci[2], 0u, memory_order_relaxed);
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                        for (int r = 0; r < n_reg && r < MAX_REG; r++) {
                            const bool keep = ((km >> r) & 1u) != 0u;
                            const uint bm = simd_ballot_u32(keep);
                            if (bm) {
                                uint bw = 0;
                                if (lane == 0) bw = atomic_fetch_add_explicit(&sci[2], popcount(bm), memory_order_relaxed);
                                bw = simd_shuffle(bw, 0);
                                if (keep) buf[bw + popcount(bm & ((1u << lane) - 1u))] = k_reg[r];
                            }
                        }
                        for (int i0 = BUF; i0 < cnt; i0 += int(NT_T)) {
                            const int idx = i0 + tid;
                            ulong kv = 0ul;
                            bool keep = false;
                            if (idx < cnt) {
                                kv = my_spill[idx - BUF];
                                keep = (uint(kv >> 32) < g_hi);
                            }
                            const uint bm = simd_ballot_u32(keep);
                            if (bm) {
                                uint bw = 0;
                                if (lane == 0) bw = atomic_fetch_add_explicit(&sci[2], popcount(bm), memory_order_relaxed);
                                bw = simd_shuffle(bw, 0);
                                if (keep) buf[bw + popcount(bm & ((1u << lane) - 1u))] = kv;
                            }
                        }
                        threadgroup_barrier(BUF_TG_BAR);
                        n_collected = int(atomic_load_explicit(&sci[2], memory_order_relaxed));
                        resolved = true;
                        break;
                    }
                }
                if (resolved) break;
                // Narrow next pass to g_hi
                if (tid == 0) {
                    scf[7] = u2f(g_hi);
                    atomic_store_explicit(&sci[5], g_lo, memory_order_relaxed);
                    atomic_store_explicit(&sci[6], g_hi, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                continue;
            }
            // Underflow (< K) or massive overflow (> 2*BUF): exact monotonic [u_lo, u_hi] bracket + 256-bin histogram!
            if (cnt < K) {
                if (tid == 0) {
                    const uint old_lo = atomic_load_explicit(&sci[5], memory_order_relaxed);
                    atomic_store_explicit(&sci[5], max(old_lo, u_T0), memory_order_relaxed);
                    const uint cur_hi = atomic_load_explicit(&sci[6], memory_order_relaxed);
                    if (cur_hi < 0x7F800000u && cur_hi > u_T0) {
                        const uint mid = u_T0 + ((cur_hi - u_T0) >> 1);
                        scf[7] = u2f(max(mid, u_T0 + 1u));
                    } else {
                        const float sp = max((T - base_f) * 4.0f, max(1e-3f, base_f * 1e-4f));
                        scf[7] = (pass >= 8) ? QINF : (base_f + sp);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            } else {
                // Massive overflow (> 2*BUF): tighten u_hi = min(u_hi, u_Tfinal), then run 1 exact 256-bin histogram pass!
                if (tid == 0) {
                    const uint old_hi = atomic_load_explicit(&sci[6], memory_order_relaxed);
                    atomic_store_explicit(&sci[6], min(old_hi, u_Tfinal), memory_order_relaxed);
                    atomic_store_explicit(&sci[9], 0u, memory_order_relaxed);
                }
                for (int hi = tid; hi < int(NBIN); hi += int(NT_T)) {
                    atomic_store_explicit(&hist[hi], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                const uint u_lo_b = atomic_load_explicit(&sci[5], memory_order_relaxed);
                const uint u_hi_b = atomic_load_explicit(&sci[6], memory_order_relaxed);
                const float T_hi_f = u2f(u_hi_b);
                if (u_lo_b + 1u < u_hi_b) {
                    const int sh_u = hist_shift(u_hi_b - u_lo_b);
                    for (int sl = int(wid); sl < nslots; sl += int(NW_T)) {
                        const uint bk = uint(sbk[sl]);
                        const int m0 = int(sst[sl]), m1 = int(sst[sl + 1]);
                        const float m_min = bM[mem[m0]];
                        if (m_min + emin0123 >= T_hi_f) continue;
                        const int q_base = (KSC == 6) ? (int(bk & 3u) << 6) : 0;
                        for (int i0 = 0; i0 < R; i0 += 32) {
                            const int ii = q_base + i0 + int(lane);
                            const float e0v = e0s[ii];
                            float lbv = e0v + em1_r; lbv += em2_r; lbv += em3_r;
                            if (m_min + lbv >= T_hi_f) break;
                            const uint sym_v = uint(ro[ii]);
                            const uint u = (bk << KSC) | sym_v;
                            bool ok = true;
                            if (end_exact && u != end_u) ok = false;
                            if (cbits > 0 && (u & cmask) != cval) ok = false;
                            if (!ok) continue;
                            const uint skx = sym_v * K0p;
                            const uint sky = IS_Q2 ? 0u : (sym_v * K1p);
                            float best = T_hi_f;
                            for (int m = m0; m < m1; m++) {
                                const float M = bM[mem[m]];
                                if (M + lbv >= best) break;
                                const uint c = coarse_word_t<IS_Q2>(slotA[m] + skx, IS_Q2 ? 0u : (slotB[m] + sky));
                                const float cst = M + step_err_tail3_t<IS_Q2>(c, e0v, tab_err);
                                if (cst < best) best = cst;
                            }
                            if (best < T_hi_f) {
                                const uint uc = fkey(best);
                                if (uc < u_lo_b) atomic_fetch_add_explicit(&sci[9], 1u, memory_order_relaxed);
                                else atomic_fetch_add_explicit(&hist[min((uc - u_lo_b) >> sh_u, NBIN - 1u)], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0) {
                        uint acc = atomic_load_explicit(&sci[9], memory_order_relaxed);
                        uint eb = NBIN - 1u;
                        for (int b0 = 0; b0 < int(NBIN); b0 += 32) {
                            const uint hv = atomic_load_explicit(&hist[b0 + lane], memory_order_relaxed);
                            const uint inc = simd_prefix_inclusive_sum(hv);
                            const uint hb = simd_ballot_u32(int(acc + inc) >= K);
                            if (hb) { eb = uint(b0) + ctz(hb); break; }
                            acc += simd_shuffle(inc, 31);
                        }
                        if (lane == 0) {
                            const uint nlo = u_lo_b + (eb << sh_u);
                            uint nhi = u_lo_b + ((eb + 1u) << sh_u);
                            if (nhi <= nlo) nhi = nlo + 1u;
                            if (nhi > u_hi_b) nhi = u_hi_b;
                            atomic_store_explicit(&sci[5], nlo, memory_order_relaxed);
                            atomic_store_explicit(&sci[6], nhi, memory_order_relaxed);
                            scf[7] = u2f(nhi);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                } else {
                    // u_lo + 1 >= u_hi: exact ties at u_lo! Jump straight to tie-fill (never loop if already at 23!)
                    if (pass < 22) pass = 22;
                }
            }
            if (pass == 23) {
                // Exact tie-fill fallback if extreme ties at single cost ulp
                const uint u_lo = atomic_load_explicit(&sci[5], memory_order_relaxed);
                const float T_cut = u2f(u_lo);
                if (tid == 0) atomic_store_explicit(&sci[2], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (int sl = 0; sl < nslots; sl++) {
                    const uint bk = uint(sbk[sl]);
                    const int m0 = int(sst[sl]), m1 = int(sst[sl + 1]);
                    for (int sym_v = tid; sym_v < R; sym_v += int(NT_T)) {
                        const uint u = (bk << KSC) | uint(sym_v);
                        bool ok = true;
                        if (end_exact && u != end_u) ok = false;
                        if (cbits > 0 && (u & cmask) != cval) ok = false;
                        float best = T_cut;
                        int best_pj = 0x7FFF;
                        if (ok) {
                            const uint sK0 = uint(sym_v) * K0p;
                            const uint sK1 = IS_Q2 ? 0u : (uint(sym_v) * K1p);
                            for (int m = m0; m < m1; m++) {
                                const int pj = int(mem[m]);
                                const uint c = coarse_word_t<IS_Q2>(slotA[m] + sK0, IS_Q2 ? 0u : (slotB[m] + sK1));
                                const float cst = bM[pj] + step_err_exact_t<IS_Q2>(c, tab_err);
                                if (cst < best || (cst == best && pj < best_pj)) { best = cst; best_pj = pj; }
                            }
                        }
                        if (ok && best < T_cut) {
                            const uint pos = atomic_fetch_add_explicit(&sci[2], 1u, memory_order_relaxed);
                            if (int(pos) < BUF) buf[pos] = (KSC == 6)
                                ? ((ulong(fkey(best)) << 32) | (ulong(u) << 12) | ulong(best_pj))
                                : ((ulong(fkey(best)) << 32) | ulong(u));
                        }
                    }
                }
                threadgroup_barrier(BUF_TG_BAR);
                const int n_lt = int(atomic_load_explicit(&sci[2], memory_order_relaxed));
                if (wid == 0 && n_lt < K) {
                    int out_idx = n_lt;
                    for (int sl = 0; sl < nslots && out_idx < K; sl++) {
                        const uint bk = uint(sbk[sl]);
                        const int m0 = int(sst[sl]), m1 = int(sst[sl + 1]);
                        for (int sym0 = 0; sym0 < R && out_idx < K; sym0 += 32) {
                            const int sv = sym0 + int(lane);
                            bool hit = false;
                            uint u = 0u;
                            if (sv < R) {
                                u = (bk << KSC) | uint(sv);
                                bool ok = true;
                                if (end_exact && u != end_u) ok = false;
                                if (cbits > 0 && (u & cmask) != cval) ok = false;
                                if (ok) {
                                    float best = QINF;
                                    int best_pj = 0x7FFF;
                                    const uint sK0 = uint(sv) * K0p;
                                    const uint sK1 = IS_Q2 ? 0u : (uint(sv) * K1p);
                                    for (int m = m0; m < m1; m++) {
                                        const int pj = int(mem[m]);
                                        const uint c = coarse_word_t<IS_Q2>(slotA[m] + sK0, IS_Q2 ? 0u : (slotB[m] + sK1));
                                        const float cst = bM[pj] + step_err_exact_t<IS_Q2>(c, tab_err);
                                        if (cst < best || (cst == best && pj < best_pj)) { best = cst; best_pj = pj; }
                                    }
                                    hit = (fkey(best) == u_lo);
                                    if (hit && KSC == 6) u = (u << 12) | uint(best_pj);
                                }
                            }
                            const uint bm = simd_ballot_u32(hit);
                            if (bm) {
                                if (hit) {
                                    const int pos = out_idx + int(popcount(bm & ((1u << lane) - 1u)));
                                    if (pos < K) buf[pos] = (ulong(u_lo) << 32) | ulong(u);
                                }
                                out_idx += int(popcount(bm));
                            }
                        }
                    }
                    if (lane == 0) atomic_store_explicit(&sci[2], uint(min(out_idx, K)), memory_order_relaxed);
                }
                threadgroup_barrier(BUF_TG_BAR);
                n_collected = int(atomic_load_explicit(&sci[2], memory_order_relaxed));
            }
        }

        // 4. Fast 256-bin bucket-radix top-K selection + exact ascending sort of buf[0..n_collected)!
        if (n_collected <= 64) {
            bitonic_fast_u64<BUF_BAR, NT_T>(buf, n_collected, tid, lane);
        } else {
            threadgroup atomic_uint* bin_cnt = hist;
            threadgroup uint* bin_off = (IS_Q2 && KSC == 6)
                ? (threadgroup uint*)bG
                : ((sizeof(sm.j_slot) >= 1024) ? (threadgroup uint*)j_slot : (threadgroup uint*)slotA);
            threadgroup atomic_uint* bin_cur = (threadgroup atomic_uint*)e0s;

            ulong k_reg[MAX_REG];
            uint l_min = 0x7F800000u, l_max = 0u;
            const int n_reg = (n_collected + int(NT_T) - 1) / int(NT_T);
            for (int r = 0; r < n_reg && r < MAX_REG; r++) {
                const int idx = r * int(NT_T) + tid;
                if (idx < n_collected) {
                    const ulong kv = buf[idx];
                    k_reg[r] = kv;
                    const uint uc = uint(kv >> 32);
                    l_min = min(l_min, uc);
                    l_max = max(l_max, uc);
                }
            }
            l_min = simd_min(l_min);
            l_max = simd_max(l_max);
            if (lane == 0) {
                atomic_store_explicit(&sci[16 + wid], l_min, memory_order_relaxed);
                atomic_store_explicit(&sci[24 + wid], l_max, memory_order_relaxed);
            }
            for (int hi = tid; hi < int(NBIN); hi += int(NT_T)) {
                atomic_store_explicit(&bin_cnt[hi], 0u, memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (wid == 0) {
                uint mn = (lane < NW_T) ? atomic_load_explicit(&sci[16 + lane], memory_order_relaxed) : 0x7F800000u;
                uint mx = (lane < NW_T) ? atomic_load_explicit(&sci[24 + lane], memory_order_relaxed) : 0u;
                mn = simd_min(mn); mx = simd_max(mx);
                if (lane == 0) {
                    atomic_store_explicit(&sci[16], mn, memory_order_relaxed);
                    atomic_store_explicit(&sci[17], mx, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint umin = atomic_load_explicit(&sci[16], memory_order_relaxed);
            const uint umax = atomic_load_explicit(&sci[17], memory_order_relaxed);
            if (umin == umax) {
                bitonic_fast_u64<BUF_BAR, NT_T>(buf, n_collected, tid, lane);
            } else {
                const int sh = hist_shift(umax - umin);
                for (int r = 0; r < n_reg && r < MAX_REG; r++) {
                    if (r * int(NT_T) + tid < n_collected) {
                        const uint b_i = (uint(k_reg[r] >> 32) - umin) >> sh;
                        atomic_fetch_add_explicit(&bin_cnt[min(b_i, NBIN - 1u)], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (NT_T == 128u) {
                    const uint c0 = atomic_load_explicit(&bin_cnt[2u * uint(tid)], memory_order_relaxed);
                    const uint c1 = atomic_load_explicit(&bin_cnt[2u * uint(tid) + 1u], memory_order_relaxed);
                    const uint csum = c0 + c1;
                    const uint ex_my = simd_prefix_exclusive_sum(csum);
                    const uint w_mx = simd_max(max(c0, c1));
                    if (lane == 31) atomic_store_explicit(&sci[16 + wid], ex_my + csum, memory_order_relaxed);
                    if (lane == 0) atomic_store_explicit(&sci[24 + wid], w_mx, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0) {
                        const uint ws = (lane < NW_T) ? atomic_load_explicit(&sci[16 + lane], memory_order_relaxed) : 0u;
                        const uint wex = simd_prefix_exclusive_sum(ws);
                        const uint winc = wex + ws;
                        if (lane < NW_T) atomic_store_explicit(&sci[16 + lane], wex, memory_order_relaxed);
                        const uint wb = simd_ballot_u32(lane < NW_T && int(winc) >= K);
                        const uint ew = wb ? ctz(wb) : (NW_T - 1u);
                        if (lane == 0) {
                            atomic_store_explicit(&sci[7], NBIN - 1u, memory_order_relaxed);
                            atomic_store_explicit(&sci[14], ew, memory_order_relaxed);
                        }
                        const uint wx = (lane < ew) ? atomic_load_explicit(&sci[24 + lane], memory_order_relaxed) : 0u;
                        const uint pmx = simd_max(wx);
                        if (lane == 0) atomic_store_explicit(&sci[15], pmx, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint wbase = atomic_load_explicit(&sci[16 + wid], memory_order_relaxed);
                    const uint off0 = wbase + ex_my;
                    const uint off1 = off0 + c0;
                    bin_off[2u * uint(tid)] = off0;
                    bin_off[2u * uint(tid) + 1u] = off1;
                    atomic_store_explicit(&bin_cur[2u * uint(tid)], off0, memory_order_relaxed);
                    atomic_store_explicit(&bin_cur[2u * uint(tid) + 1u], off1, memory_order_relaxed);
                    const uint ew = atomic_load_explicit(&sci[14], memory_order_relaxed);
                    if (wid == ew) {
                        const uint hb = simd_ballot_u32(int(off1 + c1) >= K);
                        const uint lh = hb ? ctz(hb) : 31u;
                        const bool hit0 = (int(off0 + c0) >= K);
                        const uint my_c_lim = (lane < lh) ? max(c0, c1) : ((lane == lh) ? (hit0 ? c0 : max(c0, c1)) : 0u);
                        const uint emx = simd_max(my_c_lim);
                        if (lane == lh) {
                            const uint eb_v = hit0 ? (2u * uint(tid)) : (2u * uint(tid) + 1u);
                            const uint cle_v = hit0 ? (off0 + c0) : (off1 + c1);
                            atomic_store_explicit(&sci[7], eb_v, memory_order_relaxed);
                            atomic_store_explicit(&sci[8], cle_v, memory_order_relaxed);
                            atomic_fetch_max_explicit(&sci[15], emx, memory_order_relaxed);
                        }
                    }
                } else {
                    const uint c_my = atomic_load_explicit(&bin_cnt[tid], memory_order_relaxed);
                    const uint ex_my = simd_prefix_exclusive_sum(c_my);
                    const uint w_mx = simd_max(c_my);
                    if (lane == 31) atomic_store_explicit(&sci[16 + wid], ex_my + c_my, memory_order_relaxed);
                    if (lane == 0) atomic_store_explicit(&sci[24 + wid], w_mx, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (wid == 0) {
                        const uint ws = (lane < NW_T) ? atomic_load_explicit(&sci[16 + lane], memory_order_relaxed) : 0u;
                        const uint wex = simd_prefix_exclusive_sum(ws);
                        const uint winc = wex + ws;
                        if (lane < NW_T) atomic_store_explicit(&sci[16 + lane], wex, memory_order_relaxed);
                        const uint wb = simd_ballot_u32(lane < NW_T && int(winc) >= K);
                        const uint ew = wb ? ctz(wb) : (NW_T - 1u);
                        if (lane == 0) {
                            atomic_store_explicit(&sci[7], NBIN - 1u, memory_order_relaxed);
                            atomic_store_explicit(&sci[14], ew, memory_order_relaxed);
                        }
                        const uint wx = (lane < ew) ? atomic_load_explicit(&sci[24 + lane], memory_order_relaxed) : 0u;
                        const uint pmx = simd_max(wx);
                        if (lane == 0) atomic_store_explicit(&sci[15], pmx, memory_order_relaxed);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    const uint wbase = atomic_load_explicit(&sci[16 + wid], memory_order_relaxed);
                    const uint off_v = wbase + ex_my;
                    bin_off[tid] = off_v;
                    atomic_store_explicit(&bin_cur[tid], off_v, memory_order_relaxed);
                    const uint ew = atomic_load_explicit(&sci[14], memory_order_relaxed);
                    if (wid == ew) {
                        const uint hb = simd_ballot_u32(int(off_v + c_my) >= K);
                        const uint lh = hb ? ctz(hb) : 31u;
                        const uint emx = simd_max((lane <= lh) ? c_my : 0u);
                        if (lane == lh) {
                            atomic_store_explicit(&sci[7], uint(tid), memory_order_relaxed);
                            atomic_store_explicit(&sci[8], off_v + c_my, memory_order_relaxed);
                            atomic_fetch_max_explicit(&sci[15], emx, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(BUF_TG_BAR);
                const uint eb = atomic_load_explicit(&sci[7], memory_order_relaxed);
                const int cnt_le = int(atomic_load_explicit(&sci[8], memory_order_relaxed));
                const uint mx = atomic_load_explicit(&sci[15], memory_order_relaxed);
                for (int r = 0; r < n_reg && r < MAX_REG; r++) {
                    if (r * int(NT_T) + tid < n_collected) {
                        const uint b_i = min((uint(k_reg[r] >> 32) - umin) >> sh, NBIN - 1u);
                        if (b_i <= eb) {
                            const uint pos = atomic_fetch_add_explicit(&bin_cur[b_i], 1u, memory_order_relaxed);
                            buf[pos] = k_reg[r];
                        }
                    }
                }
                threadgroup_barrier(BUF_BAR);
                if (mx <= 64u) {
                    for (uint bi = uint(tid); bi <= eb; bi += NT_T) {
                        const int cnt_t = int(atomic_load_explicit(&bin_cnt[bi], memory_order_relaxed));
                        if (cnt_t >= 2 && cnt_t <= 8) {
                            sort_small8<ulong>(buf + bin_off[bi], cnt_t);
                        }
                    }
                    if (mx > 8u) {
                        for (uint bi = wid; bi <= eb; bi += NW_T) {
                            const int cnt_b = int(atomic_load_explicit(&bin_cnt[bi], memory_order_relaxed));
                            if (cnt_b <= 8) continue;
                            BufU64Ptr ptr = buf + bin_off[bi];
                            if (cnt_b <= 32) {
                                warp_bitonic_sort32_u64(ptr, cnt_b, lane);
                            } else {
                                ulong ka = ptr[lane];
                                ulong kb = (int(lane) + 32 < cnt_b) ? ptr[lane + 32] : ~0ul;
                                warp_bitonic_sort64_u64(ka, kb, lane);
                                ptr[lane] = ka;
                                if (int(lane) + 32 < cnt_b) ptr[lane + 32] = kb;
                            }
                        }
                    }
                    threadgroup_barrier(BUF_BAR);
                } else {
                    bitonic_fast_u64<BUF_BAR, NT_T>(buf, cnt_le, tid, lane);
                }
            }
        }

        // 5. Extract new beam (top K) + exact backtrack parent (ZERO bsearch for KSC==6!)
        const int Knew = min(n_collected, K);
        const ulong step_off = (ulong(t) * ulong(K));
        if (KSC == 6) {
            for (int j = tid; j < Knew; j += int(NT_T)) {
                const ulong kv = buf[j];
                const uint lo32 = uint(kv & 0xFFFFFFFFul);
                const uint best_j = lo32 & 0xFFFu;
                const uint u = lo32 >> 12;
                bt_tbl[step_off + ulong(j)] = (best_j << 8) | (u & SYM_MASK);
                bG[j] = u;
                bM[j] = u2f(uint(kv >> 32));
            }
        } else {
            for (int j = tid; j < Knew; j += int(NT_T)) {
                const ulong kv = buf[j];
                const uint u = uint(kv & 0xFFFFFFFFul);
                const uint bk = u >> KSC;
                const uint sym = u & SYM_MASK;
                int lo = 0, hi = nslots - 1;
                while (lo < hi) {
                    const int mid = (lo + hi) >> 1;
                    if (uint(sbk[mid]) < bk) lo = mid + 1; else hi = mid;
                }
                const int m0 = int(sst[lo]), m1 = int(sst[lo + 1]);
                int best_j = int(mem[m0]);
                if (m1 > m0 + 1) {
                    const uint sK0 = sym * K0p;
                    const uint sK1 = IS_Q2 ? 0u : (sym * K1p);
                    float best_c = QINF;
                    for (int m = m0; m < m1; m++) {
                        const uint c = coarse_word_t<IS_Q2>(slotA[m] + sK0, IS_Q2 ? 0u : (slotB[m] + sK1));
                        const float cst = bM[mem[m]] + step_err_exact_t<IS_Q2>(c, tab_err);
                        const int pj = int(mem[m]);
                        if (cst < best_c || (cst == best_c && pj < best_j)) { best_c = cst; best_j = pj; }
                    }
                }
                bt_tbl[step_off + ulong(j)] = (uint(best_j) << 8) | sym;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int j = tid; j < Knew; j += int(NT_T)) {
                const ulong kv = buf[j];
                bG[j] = uint(kv & 0xFFFFFFFFul);
                bM[j] = u2f(uint(kv >> 32));
            }
        }
        if (tid == 0) {
            atomic_store_explicit(&sci[0], uint(Knew), memory_order_relaxed);
            if (Knew > 0) scf[6] = max(bM[Knew - 1] - bM[0], 1e-4f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 6. Finalize (fused 4-step tail closure or standard backtrack) + exact fine-bit reconstruction
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    BufU32Ptr us_out = (BufU32Ptr)buf;
    BufU8Ptr syms_out = ((BufU8Ptr)buf) + 512;

    if (fused_close) {
        const int t0 = n - 4;
        const int Kcur = int(atomic_load_explicit(&sci[0], memory_order_relaxed));
        const uint g_end = uint(en) & p.maskG;
        const uint sym_fix0 = (g_end >> (2 * KSC)) & SYM_MASK;
        const uint sym_fix1 = (g_end >> KSC) & SYM_MASK;
        const uint sym_fix2 = g_end & SYM_MASK;
        const uint K0_0 = p.K0[(t0 + 0 + p.par0) & 3], K1_0 = IS_Q2 ? 0u : p.K1[(t0 + 0 + p.par0) & 3];
        const uint K0_1 = p.K0[(t0 + 1 + p.par0) & 3], K1_1 = IS_Q2 ? 0u : p.K1[(t0 + 1 + p.par0) & 3];
        const uint K0_2 = p.K0[(t0 + 2 + p.par0) & 3], K1_2 = IS_Q2 ? 0u : p.K1[(t0 + 2 + p.par0) & 3];
        const uint K0_3 = p.K0[(t0 + 3 + p.par0) & 3], K1_3 = IS_Q2 ? 0u : p.K1[(t0 + 3 + p.par0) & 3];

        // Place 4-step error table safely in dead `buf` (IS_Q2: 512 floats = 2048 B; Q3: 1024 floats = 4096 B)
        // when ONCHIP_BUF is true, or in `sbk` when buf is in device memory (`sizeof(sbk..slotA) >= 4096 B`)!
        constexpr uint STEP_STRIDE = IS_Q2 ? 128u : 256u;
        threadgroup float* t_err_all = select_t_err_buf(buf, sbk);
        if (IS_Q2) {
            for (int idx = tid; idx < 512; idx += int(NT_T)) {
                const int r = idx >> 7;
                const int v = (idx >> 5) & 3;
                const int cv = idx & 31;
                float best_e = QINF;
                if (cv <= cmax) {
                    const int xt = (p.step_shift > 0) ? ((t0 + r + p.step_shift) & 63) : (t0 + r);
                    const float xv = xs[4 * xt + v];
                    const int base_q = p.sc * cv;
                    for (int f = 0; f < nf; f++) {
                        const float e = lane_err_q(xv, base_q + p.delta * f, p.centre, p.unit);
                        if (e < best_e) best_e = e;
                    }
                }
                t_err_all[idx] = best_e;
                const float wmin = simd_min(best_e);
                if (lane == 0) scf[r * 4 + v] = wmin;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            for (int pass_r = 0; pass_r < 4; pass_r++) {
                const int idx = pass_r * int(NT_T) + tid;
                const int r = idx >> 8;
                const int v = (idx >> 6) & 3;
                const int cv = idx & 63;
                float best_e = QINF;
                if (cv <= cmax) {
                    const int xt = (p.step_shift > 0) ? ((t0 + r + p.step_shift) & 63) : (t0 + r);
                    const float xv = xs[4 * xt + v];
                    const int base_q = p.sc * cv;
                    for (int f = 0; f < nf; f++) {
                        const float e = lane_err_q(xv, base_q + p.delta * f, p.centre, p.unit);
                        if (e < best_e) best_e = e;
                    }
                }
                t_err_all[idx] = best_e;
                const float wmin = simd_min(best_e);
                if (lane == 0) atomic_store_explicit(&hist[pass_r * int(NW_T) + int(wid)], fkey(wmin), memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 16) {
                scf[tid] = min(u2f(atomic_load_explicit(&hist[2 * tid], memory_order_relaxed)),
                               u2f(atomic_load_explicit(&hist[2 * tid + 1], memory_order_relaxed)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const float em_r0 = ((scf[0] + scf[1]) + scf[2]) + scf[3];
        const float em_r1 = ((scf[4] + scf[5]) + scf[6]) + scf[7];
        const float em_r2 = ((scf[8] + scf[9]) + scf[10]) + scf[11];
        const float em_r3 = ((scf[12] + scf[13]) + scf[14]) + scf[15];

        float best_cost = QINF;
        uint best_pair = 0xFFFFFFFFu;
        const int total_pairs = Kcur * R;
        for (int idx = tid; idx < total_pairs; idx += int(NT_T)) {
            const int j = idx >> KSC;
            const uint sym_v = uint(idx & (R - 1));
            const float mj = bM[j];
            float lb4 = mj + em_r0; lb4 += em_r1; lb4 += em_r2; lb4 += em_r3;
            if (lb4 > best_cost) break;
            const uint s0 = ((bG[j] << KSC) | sym_v) & p.maskL;
            const uint s1 = ((s0 << KSC) | sym_fix0) & p.maskL;
            const uint s2 = ((s1 << KSC) | sym_fix1) & p.maskL;
            const uint s3 = ((s2 << KSC) | sym_fix2) & p.maskL;
            float tot = mj + step_err_exact_t<IS_Q2>(coarse_word_t<IS_Q2>(s0 * K0_0, IS_Q2 ? 0u : (s0 * K1_0)), t_err_all);
            tot += step_err_exact_t<IS_Q2>(coarse_word_t<IS_Q2>(s1 * K0_1, IS_Q2 ? 0u : (s1 * K1_1)), t_err_all + STEP_STRIDE);
            tot += step_err_exact_t<IS_Q2>(coarse_word_t<IS_Q2>(s2 * K0_2, IS_Q2 ? 0u : (s2 * K1_2)), t_err_all + 2u * STEP_STRIDE);
            tot += step_err_exact_t<IS_Q2>(coarse_word_t<IS_Q2>(s3 * K0_3, IS_Q2 ? 0u : (s3 * K1_3)), t_err_all + 3u * STEP_STRIDE);
            const uint pair = (uint(j) << 8) | sym_v;
            if (tot < best_cost || (tot == best_cost && pair < best_pair)) {
                best_cost = tot; best_pair = pair;
            }
        }
        ulong win = (ulong(fkey(best_cost)) << 32) | ulong(best_pair);
        for (ushort off = 16; off > 0; off >>= 1) win = min(win, shfl_xor_u64(win, off));
        threadgroup ulong* wbuf = (threadgroup ulong*)tab_err;
        if (lane == 0) wbuf[wid] = win;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (wid == 0) {
            win = (lane < NW_T) ? wbuf[lane] : ~0ul;
            for (ushort off = NW_T >> 1; off > 0; off >>= 1) win = min(win, shfl_xor_u64(win, off));
            if (lane == 0) {
                const uint wp = uint(win & 0xFFFFFFFFul);
                const int bj = int(wp >> 8);
                const uint bsym = wp & 0xFFu;
                if (bj >= Kcur) {
                    status_out[b] = -1 - t0;
                    atomic_store_explicit(&sci[4], 1u, memory_order_relaxed);
                } else {
                    syms_out[t0 + 0] = uchar(bsym);
                    syms_out[t0 + 1] = uchar(sym_fix0);
                    syms_out[t0 + 2] = uchar(sym_fix1);
                    syms_out[t0 + 3] = uchar(sym_fix2);
                    int jj = bj;
                    for (int t = t0 - 1; t >= 0; t--) {
                        const uint entry = bt_tbl[ulong(t) * ulong(K) + ulong(jj)];
                        syms_out[t] = uchar(entry & 0xFFu);
                        jj = int(entry >> 8);
                    }
                    uint g = uint(st) & p.maskG;
                    for (int t = 0; t < n; t++) {
                        g = ((g << KSC) | uint(syms_out[t])) & p.maskG;
                        us_out[t] = g;
                    }
                    atomic_store_explicit(&sci[4], 0u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(BUF_TG_BAR);
        if (atomic_load_explicit(&sci[4], memory_order_relaxed) != 0u) return;
    } else {
        if (tid == 0) {
            int jj = 0;
            for (int t = n - 1; t >= 0; t--) {
                const uint entry = bt_tbl[ulong(t) * ulong(K) + ulong(jj)];
                syms_out[t] = uchar(entry & 0xFFu);
                jj = int(entry >> 8);
            }
            uint g = uint(st) & p.maskG;
            for (int t = 0; t < n; t++) {
                g = ((g << KSC) | uint(syms_out[t])) & p.maskG;
                us_out[t] = g;
            }
        }
        threadgroup_barrier(BUF_BAR);
    }

    const uint g0 = uint(st) & p.maskG;
    if (p.skip_fine != 0) {
        for (int t = tid; t < n; t += int(NT_T)) {
            const uint prev_g = (t == 0) ? g0 : us_out[t - 1];
            const uint x_t = ((prev_g << KSC) | (us_out[t] & SYM_MASK)) & p.maskL;
            states_out[ulong(b) * ulong(n) + ulong(t)] = long(ulong(x_t));
        }
        return;
    }
    for (int t = tid; t < n; t += int(NT_T)) {
        const uint prev_g = (t == 0) ? g0 : us_out[t - 1];
        const uint x_t = ((prev_g << KSC) | (us_out[t] & SYM_MASK)) & p.maskL;
        const int ph = (t + p.par0) & 3;
        const uint c = coarse_word_t<IS_Q2>(x_t * p.K0[ph], IS_Q2 ? 0u : (x_t * p.K1[ph]));
        uint f_pack = 0u;
        for (int v = 0; v < 4; v++) {
            const int cv = int((c >> (8 * v)) & 0xFFu);
            const int xt = (p.step_shift > 0) ? ((t + p.step_shift) & 63) : t;
            const float xv = xs[4 * xt + v];
            const int base_q = p.sc * cv;
            float best_e = QINF;
            int best_f = 0;
            for (int f = 0; f < nf; f++) {
                const float e = lane_err_q(xv, base_q + p.delta * f, p.centre, p.unit);
                if (e < best_e) { best_e = e; best_f = f; }
            }
            f_pack |= (uint(best_f) << (4 * v));
        }
        states_out[ulong(b) * ulong(n) + ulong(t)] = long(ulong(x_t) | (ulong(f_pack) << 32));
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void pmsplit_fast_q3_k8(
    device const float* X [[buffer(0)]],
    device const int* cstart [[buffer(1)]],
    device const int* cend [[buffer(2)]],
    device uint* bt_all [[buffer(3)]],
    device ulong* scratch_all [[buffer(4)]],
    device long* states_out [[buffer(5)]],
    device int* status_out [[buffer(6)]],
    constant SplitParams& p [[buffer(7)]],
    constant ulong& scratch_u64_stride [[buffer(8)]],
    device atomic_int* work_q [[buffer(9)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid_u [[thread_position_in_threadgroup]],
    uint wid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup FastSmemQ3 sm;
    device uint* bt_my = bt_all + ulong(b_u) * ulong(p.n) * ulong(p.K);
    device ulong* buf = scratch_all + ulong(b_u) * scratch_u64_stride;
    threadgroup int cur_b;
    for (;;) {
        if (tid_u == 0) cur_b = atomic_fetch_add_explicit(work_q, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur_b >= p.B) break;
        pmsplit_fast_impl<false, 8, false, 256u, FastSmemQ3, device ulong*, device uint*, device uchar*>(sm, buf, buf + p.BUF, X, cstart, cend, bt_my, states_out, status_out, p, cur_b, int(tid_u), wid, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void pmsplit_fast_q2_k6(
    device const float* X [[buffer(0)]],
    device const int* cstart [[buffer(1)]],
    device const int* cend [[buffer(2)]],
    device uint* bt_all [[buffer(3)]],
    device ulong* scratch_all [[buffer(4)]],
    device long* states_out [[buffer(5)]],
    device int* status_out [[buffer(6)]],
    constant SplitParams& p [[buffer(7)]],
    constant ulong& scratch_u64_stride [[buffer(8)]],
    device atomic_int* work_q [[buffer(9)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid_u [[thread_position_in_threadgroup]],
    uint wid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup FastSmemQ2 sm;
    device uint* bt_my = bt_all + ulong(b_u) * ulong(p.n) * ulong(p.K);
    device ulong* buf = scratch_all + ulong(b_u) * scratch_u64_stride;
    threadgroup int cur_b;
    for (;;) {
        if (tid_u == 0) cur_b = atomic_fetch_add_explicit(work_q, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur_b >= p.B) break;
        pmsplit_fast_impl<true, 6, false, 256u, FastSmemQ2, device ulong*, device uint*, device uchar*>(sm, buf, buf + p.BUF, X, cstart, cend, bt_my, states_out, status_out, p, cur_b, int(tid_u), wid, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void pmsplit_fast_q3_k8_512(
    device const float* X [[buffer(0)]],
    device const int* cstart [[buffer(1)]],
    device const int* cend [[buffer(2)]],
    device uint* bt_all [[buffer(3)]],
    device ulong* scratch_all [[buffer(4)]],
    device long* states_out [[buffer(5)]],
    device int* status_out [[buffer(6)]],
    constant SplitParams& p [[buffer(7)]],
    constant ulong& scratch_u64_stride [[buffer(8)]],
    device atomic_int* work_q [[buffer(9)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid_u [[thread_position_in_threadgroup]],
    uint wid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup FastSmemQ3_512 sm;
    device uint* bt_my = bt_all + ulong(b_u) * ulong(p.n) * ulong(p.K);
    device ulong* spill = scratch_all + ulong(b_u) * scratch_u64_stride + p.BUF;
    threadgroup int cur_b;
    for (;;) {
        if (tid_u == 0) cur_b = atomic_fetch_add_explicit(work_q, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur_b >= p.B) break;
        pmsplit_fast_impl<false, 8, true, 256u, FastSmemQ3_512, threadgroup ulong*, threadgroup uint*, threadgroup uchar*>(sm, sm.buf, spill, X, cstart, cend, bt_my, states_out, status_out, p, cur_b, int(tid_u), wid, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void pmsplit_fast_q2_k6_512(
    device const float* X [[buffer(0)]],
    device const int* cstart [[buffer(1)]],
    device const int* cend [[buffer(2)]],
    device uint* bt_all [[buffer(3)]],
    device ulong* scratch_all [[buffer(4)]],
    device long* states_out [[buffer(5)]],
    device int* status_out [[buffer(6)]],
    constant SplitParams& p [[buffer(7)]],
    constant ulong& scratch_u64_stride [[buffer(8)]],
    device atomic_int* work_q [[buffer(9)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid_u [[thread_position_in_threadgroup]],
    uint wid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup FastSmemQ2_512 sm;
    device uint* bt_my = bt_all + ulong(b_u) * ulong(p.n) * ulong(p.K);
    device ulong* spill = scratch_all + ulong(b_u) * scratch_u64_stride + p.BUF;
    threadgroup int cur_b;
    for (;;) {
        if (tid_u == 0) cur_b = atomic_fetch_add_explicit(work_q, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur_b >= p.B) break;
        pmsplit_fast_impl<true, 6, true, 256u, FastSmemQ2_512, threadgroup ulong*, threadgroup uint*, threadgroup uchar*>(sm, sm.buf, spill, X, cstart, cend, bt_my, states_out, status_out, p, cur_b, int(tid_u), wid, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void pmsplit_fast_q2_k6_256(
    device const float* X [[buffer(0)]],
    device const int* cstart [[buffer(1)]],
    device const int* cend [[buffer(2)]],
    device uint* bt_all [[buffer(3)]],
    device ulong* scratch_all [[buffer(4)]],
    device long* states_out [[buffer(5)]],
    device int* status_out [[buffer(6)]],
    constant SplitParams& p [[buffer(7)]],
    constant ulong& scratch_u64_stride [[buffer(8)]],
    device atomic_int* work_q [[buffer(9)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid_u [[thread_position_in_threadgroup]],
    uint wid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup FastSmemQ2_256 sm;
    device uint* bt_my = bt_all + ulong(b_u) * ulong(p.n) * ulong(p.K);
    device ulong* spill = scratch_all + ulong(b_u) * scratch_u64_stride + p.BUF;
    threadgroup int cur_b;
    for (;;) {
        if (tid_u == 0) cur_b = atomic_fetch_add_explicit(work_q, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur_b >= p.B) break;
        pmsplit_fast_impl<true, 6, true, 128u, FastSmemQ2_256, threadgroup ulong*, threadgroup uint*, threadgroup uchar*>(sm, sm.buf, spill, X, cstart, cend, bt_my, states_out, status_out, p, cur_b, int(tid_u), wid, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void pmsplit_fast_q2_k6_128(
    device const float* X [[buffer(0)]],
    device const int* cstart [[buffer(1)]],
    device const int* cend [[buffer(2)]],
    device uint* bt_all [[buffer(3)]],
    device ulong* scratch_all [[buffer(4)]],
    device long* states_out [[buffer(5)]],
    device int* status_out [[buffer(6)]],
    constant SplitParams& p [[buffer(7)]],
    constant ulong& scratch_u64_stride [[buffer(8)]],
    device atomic_int* work_q [[buffer(9)]],
    uint b_u [[threadgroup_position_in_grid]],
    uint tid_u [[thread_position_in_threadgroup]],
    uint wid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup FastSmemQ2_128 sm;
    device uint* bt_my = bt_all + ulong(b_u) * ulong(p.n) * ulong(p.K);
    device ulong* spill = scratch_all + ulong(b_u) * scratch_u64_stride + p.BUF;
    threadgroup int cur_b;
    for (;;) {
        if (tid_u == 0) cur_b = atomic_fetch_add_explicit(work_q, 1, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (cur_b >= p.B) break;
        pmsplit_fast_impl<true, 6, true, 128u, FastSmemQ2_128, threadgroup ulong*, threadgroup uint*, threadgroup uchar*>(sm, sm.buf, spill, X, cstart, cend, bt_my, states_out, status_out, p, cur_b, int(tid_u), wid, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    }
}

struct SplitExtractOvParams {
    uint n_tiles;
    uint n_steps;
    uint warm_step;
    uint k_s_c;
    uint mask_g;
};

kernel void fitq2_extract_ov_split(
    device const long* states_p1      [[buffer(0)]],
    device int* ov_out                [[buffer(1)]],
    device int* wq                    [[buffer(2)]],
    device int* status_p2             [[buffer(3)]],
    constant SplitExtractOvParams& p  [[buffer(4)]],
    uint tid                          [[thread_position_in_grid]]
) {
    if (tid == 0u) {
        wq[0] = 0;
    }
    if (tid < p.n_tiles) {
        uint s = uint(ulong(states_p1[ulong(tid) * ulong(p.n_steps) + ulong(p.warm_step)]));
        ov_out[tid] = int((s >> p.k_s_c) & p.mask_g);
    }
}

struct PackSplitParams {
    uint n_tiles;
    uint tw;
    uint is_t3p5;
    uint K0[4];
    float centre;
    float unit;
};

// GPU MSB-ring coarse packing + planar f2 fine packing + Zero-LDS SWAR decode (T1p5 & T3p5).
kernel void fitq2_pack_and_decode_split(
    device const long* states_p2 [[buffer(0)]],
    device uint* out_words       [[buffer(1)]],
    device float* out_dec        [[buffer(2)]],
    constant PackSplitParams& p  [[buffer(3)]],
    uint b                       [[thread_position_in_grid]]
) {
    if (b >= p.n_tiles) return;
    device const long* st_tile = states_p2 + ulong(b) * 64ul;
    device uint* dst_w = out_words + ulong(b) * ulong(p.tw);
    device float* dst_d = out_dec + ulong(b) * 256ul;

    uint syms_c[64];
    uint x_c_arr[64];
    uint f_pack[64];
    for (uint t = 0u; t < 64u; ++t) {
        ulong raw = ulong(st_tile[t]);
        uint xc = uint(raw & 0x00FFFFFFul);
        x_c_arr[t] = xc;
        syms_c[t] = xc & 63u;
        f_pack[t] = uint((raw >> 32) & 0xFFFFul);
    }

    // Pack 12 coarse MSB-first ring u32 words (k_s = 6).
    for (uint w = 0u; w < 12u; ++w) {
        ulong acc = 0ul;
        int t0 = int((32u * w) / 6u);
        int t1 = min(int((32u * w + 31u) / 6u + 1u), 64);
        for (int t = t0; t < t1; ++t) {
            ulong sym = ulong(syms_c[t]) & 63ul;
            int sh = int(32u * (w + 1u)) - int((uint(t) + 1u) * 6u);
            if (sh >= 0) {
                acc |= (sym << uint(sh));
            } else {
                acc |= (sym >> uint(-sh));
            }
        }
        dst_w[w] = uint(acc & 0xFFFFFFFFul);
    }

    if (p.is_t3p5 != 0u) {
        uint wf[16];
        for (uint g = 0u; g < 16u; ++g) {
            uint word = 0u;
            for (uint s = 0u; s < 4u; ++s) {
                uint fp = f_pack[g * 4u + s];
                uint lanes = (fp & 0x3u)
                    | (((fp >> 4u) & 0x3u) << 8u)
                    | (((fp >> 8u) & 0x3u) << 16u)
                    | (((fp >> 12u) & 0x3u) << 24u);
                word |= (lanes << (2u * s));
            }
            wf[g] = word;
            dst_w[12u + g] = word;
        }
        for (uint t = 0u; t < 64u; ++t) {
            uint a = x_c_arr[t] * p.K0[t & 3u];
            uint c = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
            uint f = (wf[t >> 2u] >> (2u * (t & 3u))) & 0x03030303u;
            uint packed = c + (f << 2u);
            for (uint v = 0u; v < 4u; ++v) {
                float q = float((packed >> (8u * v)) & 0xFFu);
                dst_d[t * 4u + v] = (q - p.centre) * p.unit;
            }
        }
    } else {
        for (uint t = 0u; t < 64u; ++t) {
            uint a = x_c_arr[t] * p.K0[t & 3u];
            uint packed = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
            for (uint v = 0u; v < 4u; ++v) {
                float q = float((packed >> (8u * v)) & 0xFFu);
                dst_d[t * 4u + v] = (q - p.centre) * p.unit;
            }
        }
    }
}

struct ExpTileMeta {
    uint exp_id;
    uint r_tile_in_exp;
    uint row0_global;
    uint blk_idx;
    uint tw_exp_base;
    uint m_exp_base;
};

struct ExpPackParams {
    uint total_tiles;
    uint cols;
    uint step;
    uint is_blk128;
};

// T2.3 GPU-resident expert LDLQ step pack for split-trellis (T1p5 / T3p5).
kernel void fitq2_exp_pack_16col(
    device const float* w_cur       [[buffer(0)]],
    device const float* inv_s_row   [[buffer(1)]],
    device const ExpTileMeta* meta  [[buffer(2)]],
    device float* x_out             [[buffer(3)]],
    device int* wq                  [[buffer(4)]],
    device int* status_p1           [[buffer(5)]],
    constant ExpPackParams& p       [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (tgid == 0u && tid == 0u) wq[0] = 0;
    if (tgid >= p.total_tiles) return;
    ExpTileMeta m = meta[tgid];
    uint c0 = p.is_blk128 ? (m.blk_idx * 128u + p.step * 16u) : (p.step * 16u);
    uint lr = tid >> 4u;
    uint lc = tid & 15u;
    uint row = m.row0_global + lr;
    x_out[ulong(tgid) * 256ul + ulong(tid)] =
        w_cur[ulong(row) * ulong(p.cols) + ulong(c0 + lc)] * inv_s_row[row];
}

struct ExpObsParams {
    uint total_tiles;
    uint cols;
    uint tc;
    uint tw;
    uint step;
    uint is_blk128;
    uint m_rel_off;
    uint m_blk_stride;
    uint rest;
};

// T2.3 GPU-resident expert LDLQ scatter + OBS rank-16 update for split-trellis (T1p5 / T3p5).
kernel void fitq2_exp_scatter_obs(
    device const uint* words_in     [[buffer(0)]],
    device const float* dec_in      [[buffer(1)]],
    device const float* s_row       [[buffer(2)]],
    device const ExpTileMeta* meta  [[buffer(3)]],
    device const float* m_all       [[buffer(4)]],
    device uint* tile_words_all     [[buffer(5)]],
    device float* q_rot             [[buffer(6)]],
    device float* w_cur             [[buffer(7)]],
    constant ExpObsParams& p        [[buffer(8)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.total_tiles) return;
    ExpTileMeta m = meta[tgid];
    uint c_tile = p.is_blk128 ? (m.blk_idx * 8u + p.step) : p.step;
    uint c0 = c_tile * 16u;
    if (tid < p.tw) {
        ulong dst_w = ulong(m.tw_exp_base)
            + ulong(m.r_tile_in_exp * p.tc + c_tile) * ulong(p.tw)
            + ulong(tid);
        tile_words_all[dst_w] = words_in[ulong(tgid) * ulong(p.tw) + ulong(tid)];
    }
    threadgroup float err16[16][16];
    uint lr = tid >> 4u;
    uint lc = tid & 15u;
    uint row = m.row0_global + lr;
    float qv = dec_in[ulong(tgid) * 256ul + ulong(tid)] * s_row[row];
    ulong w_idx = ulong(row) * ulong(p.cols) + ulong(c0 + lc);
    q_rot[w_idx] = qv;
    err16[lr][lc] = w_cur[w_idx] - qv;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (p.rest > 0u) {
        ulong m_base = ulong(m.m_exp_base)
            + (p.is_blk128 ? ulong(m.blk_idx) * ulong(p.m_blk_stride) : 0ul)
            + ulong(p.m_rel_off);
        ulong row_off = ulong(row) * ulong(p.cols) + ulong(c0 + 16u);
        for (uint j = lc; j < p.rest; j += 16u) {
            float acc = 0.0f;
            for (uint k = 0u; k < 16u; ++k) {
                acc = fma(err16[lr][k], m_all[m_base + ulong(k) * ulong(p.rest) + ulong(j)], acc);
            }
            w_cur[row_off + ulong(j)] -= acc;
        }
    }
}
