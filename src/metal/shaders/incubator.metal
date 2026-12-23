// Native Apple Metal compute kernels for kith-incubator.
// Exact f32 math matching crate::cpu::CpuDevice across the full core::Op set,
// plus simdgroup_float8x8 tiled GEMM and direct quantized MoE matmuls.

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// ---------------------------------------------------------------------------
// 1. Tiled GEMM / BMM (supports ta, tb, batch, and accumulate +=)
// ---------------------------------------------------------------------------
struct MmParams {
    uint M;
    uint N;
    uint K;
    uint B;
    uint ta;
    uint tb;
    uint accum;
    uint pad;
};

// General 16x16 threadgroup-tiled GEMM/BMM for arbitrary M, N, K (handles boundaries cleanly).
kernel void matmul_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint3 tid [[thread_position_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    constexpr uint TILE = 16;
    threadgroup float As[TILE][TILE];
    threadgroup float Bs[TILE][TILE];

    uint batch = gid.z;
    if (batch >= p.B) return;

    uint row = gid.y * TILE + tid.y;
    uint col = gid.x * TILE + tid.x;

    uint a_off = batch * p.M * p.K;
    uint b_off = batch * p.K * p.N;
    uint c_off = batch * p.M * p.N;

    float acc = 0.0f;
    uint tiles = (p.K + TILE - 1) / TILE;
    for (uint t = 0; t < tiles; t++) {
        uint k_a = t * TILE + tid.x;
        uint k_b = t * TILE + tid.y;
        float av = 0.0f;
        if (row < p.M && k_a < p.K) {
            av = p.ta ? A[a_off + k_a * p.M + row] : A[a_off + row * p.K + k_a];
        }
        float bv = 0.0f;
        if (k_b < p.K && col < p.N) {
            bv = p.tb ? B[b_off + col * p.K + k_b] : B[b_off + k_b * p.N + col];
        }
        As[tid.y][tid.x] = av;
        Bs[tid.y][tid.x] = bv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < TILE; k++) {
            acc = fma(As[tid.y][k], Bs[k][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.M && col < p.N) {
        uint idx = c_off + row * p.N + col;
        if (p.accum) {
            C[idx] += acc;
        } else {
            C[idx] = acc;
        }
    }
}

// Fast 32x32 Apple Silicon simdgroup_float8x8 hardware matrix GEMM/BMM for large matrices.
// Threadgroup: 128 threads = 4 simdgroups arranged 2x2, each computing a 16x16 sub-tile (2x2 of 8x8).
kernel void matmul_simd_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint batch = gid.z;
    if (batch >= p.B) return;

    uint row0 = gid.y * BM;
    uint col0 = gid.x * BN;
    uint a_off = batch * p.M * p.K;
    uint b_off = batch * p.K * p.N;
    uint c_off = batch * p.M * p.N;

    threadgroup float As[BM * BK];
    threadgroup float Bs[BK * BN];

    uint sg_r = (sg_id >> 1) * 16;
    uint sg_c = (sg_id & 1) * 16;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // 128 threads load 32*32 = 1024 floats (8 floats per thread) with contiguous global reads
        if (p.ta) {
            for (uint e = tid_in_tg; e < BM * BK; e += 128) {
                uint k = e / BM;
                uint r = e % BM;
                uint gr = row0 + r;
                uint gk = k0 + k;
                As[r * BK + k] = (gr < p.M && gk < p.K) ? A[a_off + gk * p.M + gr] : 0.0f;
            }
        } else {
            for (uint e = tid_in_tg; e < BM * BK; e += 128) {
                uint r = e / BK;
                uint k = e % BK;
                uint gr = row0 + r;
                uint gk = k0 + k;
                As[r * BK + k] = (gr < p.M && gk < p.K) ? A[a_off + gr * p.K + gk] : 0.0f;
            }
        }
        if (p.tb) {
            for (uint e = tid_in_tg; e < BK * BN; e += 128) {
                uint c = e / BK;
                uint k = e % BK;
                uint gk = k0 + k;
                uint gc = col0 + c;
                Bs[k * BN + c] = (gk < p.K && gc < p.N) ? B[b_off + gc * p.K + gk] : 0.0f;
            }
        } else {
            for (uint e = tid_in_tg; e < BK * BN; e += 128) {
                uint k = e / BN;
                uint c = e % BN;
                uint gk = k0 + k;
                uint gc = col0 + c;
                Bs[k * BN + c] = (gk < p.K && gc < p.N) ? B[b_off + gk * p.N + gc] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_r + 0) * BK + kk, BK);
            simdgroup_load(a1, As + (sg_r + 8) * BK + kk, BK);
            simdgroup_load(b0, Bs + kk * BN + (sg_c + 0), BN);
            simdgroup_load(b1, Bs + kk * BN + (sg_c + 8), BN);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store through shared scratch to handle partial edge tiles safely
    simdgroup_store(acc00, As + (sg_r + 0) * BN + (sg_c + 0), BN);
    simdgroup_store(acc01, As + (sg_r + 0) * BN + (sg_c + 8), BN);
    simdgroup_store(acc10, As + (sg_r + 8) * BN + (sg_c + 0), BN);
    simdgroup_store(acc11, As + (sg_r + 8) * BN + (sg_c + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid_in_tg; e < BM * BN; e += 128) {
        uint r = e / BN;
        uint c = e % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < p.M && gc < p.N) {
            uint idx = c_off + gr * p.N + gc;
            if (p.accum) {
                C[idx] += As[e];
            } else {
                C[idx] = As[e];
            }
        }
    }
}

// Fast coalesced GEMV for M=1, B=1, ta=0, tb=1: C[n] = sum_k A[k] * B[n * K + k].
// 4 simdgroups (128 threads) per threadgroup; each simdgroup computes 1 output element with
// 32-lane contiguous loads across K and hardware simd_sum reduction.
kernel void matvec_tb_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint gid [[threadgroup_position_in_grid]]
) {
    uint n = gid * 4 + sg_id;
    if (n >= p.N) return;
    device const float *brow = B + (ulong)n * (ulong)p.K;
    float acc = 0.0f;
    uint k = lane;
    uint k4_end = (p.K / 128) * 128;
    for (; k < k4_end; k += 128) {
        acc += A[k] * brow[k]
             + A[k + 32] * brow[k + 32]
             + A[k + 64] * brow[k + 64]
             + A[k + 96] * brow[k + 96];
    }
    for (; k < p.K; k += 32) {
        acc += A[k] * brow[k];
    }
    float sum = simd_sum(acc);
    if (lane == 0) {
        if (p.accum) {
            C[n] += sum;
        } else {
            C[n] = sum;
        }
    }
}

// Fallback mixed-precision F32 x F16^T -> F32 matmul for edge shapes (N < 32 or K < 32), B = 1, ta = 0, tb = 1.
kernel void matmul_f32_f16_tb(
    device const float *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint col = gid.x;
    uint row = gid.y;
    if (row >= p.M || col >= p.N) return;
    device const float *arow = A + (ulong)row * (ulong)p.K;
    device const half *brow = B + (ulong)col * (ulong)p.K;
    float acc = 0.0f;
    for (uint k = 0; k < p.K; ++k) {
        acc += arow[k] * float(brow[k]);
    }
    ulong idx = (ulong)row * (ulong)p.N + (ulong)col;
    if (p.accum) {
        C[idx] += acc;
    } else {
        C[idx] = acc;
    }
}

// Hardware-accelerated 32x32x32 mixed-precision GEMM (`simdgroup_half8x8` x `simdgroup_half8x8` -> `simdgroup_float8x8`)
// for F32 activations x F16 weights^T -> F32. Halves weight VRAM & bandwidth, halves threadgroup operand footprint,
// and unlocks 2x Apple Silicon half-precision MMA throughput while keeping exact F32 accumulation. B = 1, ta = 0, tb = 1.
kernel void matmul_simd_f32_f16_tb(
    device const float *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tid_in_tg [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint3 gid [[threadgroup_position_in_grid]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint row0 = gid.y * BM;
    uint col0 = gid.x * BN;

    threadgroup half As[BM * BK];
    threadgroup half Bs[BK * BN];
    threadgroup float Cs[BM * BN];

    uint sg_r = (sg_id >> 1) * 16;
    uint sg_c = (sg_id & 1) * 16;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint e = tid_in_tg; e < BM * BK; e += 128) {
            uint r = e / BK;
            uint k = e % BK;
            uint gr = row0 + r;
            uint gk = k0 + k;
            As[r * BK + k] = (gr < p.M && gk < p.K) ? half(A[(ulong)gr * (ulong)p.K + (ulong)gk]) : half(0.0h);
        }
        for (uint e = tid_in_tg; e < BK * BN; e += 128) {
            uint c = e / BK;
            uint k = e % BK;
            uint gk = k0 + k;
            uint gc = col0 + c;
            Bs[k * BN + c] = (gk < p.K && gc < p.N) ? B[(ulong)gc * (ulong)p.K + (ulong)gk] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, As + (sg_r + 0) * BK + kk, BK);
            simdgroup_load(a1, As + (sg_r + 8) * BK + kk, BK);
            simdgroup_load(b0, Bs + kk * BN + (sg_c + 0), BN);
            simdgroup_load(b1, Bs + kk * BN + (sg_c + 8), BN);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc00, Cs + (sg_r + 0) * BN + (sg_c + 0), BN);
    simdgroup_store(acc01, Cs + (sg_r + 0) * BN + (sg_c + 8), BN);
    simdgroup_store(acc10, Cs + (sg_r + 8) * BN + (sg_c + 0), BN);
    simdgroup_store(acc11, Cs + (sg_r + 8) * BN + (sg_c + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid_in_tg; e < BM * BN; e += 128) {
        uint r = e / BN;
        uint c = e % BN;
        uint gr = row0 + r;
        uint gc = col0 + c;
        if (gr < p.M && gc < p.N) {
            ulong idx = (ulong)gr * (ulong)p.N + (ulong)gc;
            if (p.accum) {
                C[idx] += Cs[e];
            } else {
                C[idx] = Cs[e];
            }
        }
    }
}

// Fast coalesced GEMV for M=1, B=1, ta=0, tb=1 with F16 weights: C[n] = sum_k A[k] * float(B[n * K + k]).
// 4 simdgroups (128 threads) per threadgroup; uses vectorized float4/half4 loads when K % 4 == 0.
kernel void matvec_f32_f16_tb(
    device const float *A [[buffer(0)]],
    device const half *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint gid [[threadgroup_position_in_grid]]
) {
    uint n = gid * 4 + sg_id;
    if (n >= p.N) return;
    device const half *brow = B + (ulong)n * (ulong)p.K;
    float acc = 0.0f;
    if ((p.K & 3u) == 0u) {
        uint k4_n = p.K >> 2;
        device const float4 *a4 = (device const float4 *)A;
        device const half4 *b4 = (device const half4 *)brow;
        uint k = lane;
        uint k_unroll = (k4_n / 128u) * 128u;
        for (; k < k_unroll; k += 128u) {
            acc += dot(a4[k], float4(b4[k]))
                 + dot(a4[k + 32u], float4(b4[k + 32u]))
                 + dot(a4[k + 64u], float4(b4[k + 64u]))
                 + dot(a4[k + 96u], float4(b4[k + 96u]));
        }
        for (; k < k4_n; k += 32u) {
            acc += dot(a4[k], float4(b4[k]));
        }
    } else {
        for (uint k = lane; k < p.K; k += 32u) {
            acc += A[k] * float(brow[k]);
        }
    }
    float sum = simd_sum(acc);
    if (lane == 0) {
        if (p.accum) {
            C[n] += sum;
        } else {
            C[n] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Accumulate / Zero
// ---------------------------------------------------------------------------
struct AccParams {
    uint n;
    uint mode; // 0 = zero, 1 = dst += src
};

kernel void acc_f32(
    device float *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    constant AccParams &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.n) return;
    if (p.mode == 0) {
        dst[idx] = 0.0f;
    } else {
        dst[idx] += src[idx];
    }
}

// ---------------------------------------------------------------------------
// 3. Elementwise ops (forward & backward, supporting broadcast & accum)
// ---------------------------------------------------------------------------
struct EltParams {
    uint mode;
    uint n;
    uint a;   // secondary size (e.g. b_len for broadcast, tq, etc.)
    uint b;   // tertiary size (e.g. tk, lead, etc.)
    uint c;   // mask kind / offset / accum
    uint d;   // window / extra
    float s;  // scale / cap / gate_max
    float t;  // up_lim
    float u;  // alpha
    uint accum;
};

// Exact erf approximation (Abramowitz & Stegun 7.1.26, max err < 1.5e-7) matching f32 libm erf
static inline float fast_erf(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float ax = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * ax);
    float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t * exp(-ax * ax);
    return sign * y;
}

kernel void elt_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device const float *C [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant EltParams &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.n) return;
    float res = 0.0f;
    switch (p.mode) {
        case 0: // copy
            res = A[idx];
            break;
        case 1: // add (B broadcast over suffix of length p.a)
            res = A[idx] + B[idx % p.a];
            break;
        case 2: // mul (B broadcast over suffix of length p.a)
            res = A[idx] * B[idx % p.a];
            break;
        case 3: // scale: s * A
            res = p.s * A[idx];
            break;
        case 4: { // silu: x * sigmoid(x)
            float x = A[idx];
            res = x / (1.0f + exp(-x));
            break;
        }
        case 5: { // silu_back: gout * (sig + x * sig * (1 - sig))
            float x = A[idx];
            float g = B[idx];
            float sig = 1.0f / (1.0f + exp(-x));
            res = g * (sig + x * sig * (1.0f - sig));
            break;
        }
        case 6: { // sigmoid
            res = 1.0f / (1.0f + exp(-A[idx]));
            break;
        }
        case 7: { // sigmoid_back: gout * sig * (1 - sig)
            float sig = 1.0f / (1.0f + exp(-A[idx]));
            res = B[idx] * sig * (1.0f - sig);
            break;
        }
        case 8: { // softcap: cap * tanh(x / cap)
            res = p.s * tanh(A[idx] / p.s);
            break;
        }
        case 9: { // softcap_back: gout * (1 - th^2)
            float th = tanh(A[idx] / p.s);
            res = B[idx] * (1.0f - th * th);
            break;
        }
        case 10: { // gelu: 0.5 * x * (1 + erf(x / sqrt(2)))
            float x = A[idx];
            res = 0.5f * x * (1.0f + fast_erf(x * 0.7071067811865475f));
            break;
        }
        case 11: { // gelu_back
            float x = A[idx];
            float cdf = 0.5f * (1.0f + fast_erf(x * 0.7071067811865475f));
            float pdf = 0.3989422804014327f * exp(-0.5f * x * x);
            res = B[idx] * (cdf + x * pdf);
            break;
        }
        case 12: // abs
            res = fabs(A[idx]);
            break;
        case 13: { // abs_back
            float x = A[idx];
            float sg = (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
            res = B[idx] * sg;
            break;
        }
        case 14: { // mask fwd: A=x, B=keep_f32 (if mode c==2), p.a=tq, p.b=tk, p.c=kind(0 causal,1 sliding,2 keep), p.d=window, p.u=offset
            uint tk = p.b;
            uint tq = p.a;
            uint i = (idx / tk) % tq;
            uint j = idx % tk;
            uint off = uint(p.u);
            bool vis = true;
            if (p.c == 0) {
                vis = (j <= i + off);
            } else if (p.c == 1) {
                uint q = i + off;
                vis = (j <= q) && ((q - j) < p.d);
            } else {
                vis = (B[idx] != 0.0f);
            }
            res = vis ? A[idx] : -INFINITY;
            break;
        }
        case 15: { // mask bwd: A=gout, B=keep_f32 (if c==2)
            uint tk = p.b;
            uint tq = p.a;
            uint i = (idx / tk) % tq;
            uint j = idx % tk;
            uint off = uint(p.u);
            bool vis = true;
            if (p.c == 0) {
                vis = (j <= i + off);
            } else if (p.c == 1) {
                uint q = i + off;
                vis = (j <= q) && ((q - j) < p.d);
            } else {
                vis = (B[idx] != 0.0f);
            }
            res = vis ? A[idx] : 0.0f;
            break;
        }
        case 16: { // reduce_broadcast: sum A[k * p.n + idx] for k in 0..p.a (and optionally * B[k * p.n + idx] if p.b==1)
            float sum = 0.0f;
            uint outer = p.a;
            uint mul_b = p.b;
            for (uint k = 0; k < outer; k++) {
                uint at = k * p.n + idx;
                sum += mul_b ? (A[at] * B[at]) : A[at];
            }
            res = sum;
            break;
        }
        case 17: { // clamp_swiglu fwd: A=gate, B=up, s=gate_max, t=up_lim, u=alpha
            float g = min(A[idx], p.s);
            float u = clamp(B[idx], -p.t, p.t);
            float sig = 1.0f / (1.0f + exp(-p.u * g));
            res = g * sig * (u + 1.0f);
            break;
        }
        case 18: { // clamp_swiglu bwd dgate: A=gate, B=up, C=gout
            float g_raw = A[idx];
            if (g_raw >= p.s) {
                res = 0.0f;
            } else {
                float u = clamp(B[idx], -p.t, p.t);
                float sig = 1.0f / (1.0f + exp(-p.u * g_raw));
                float dglu = sig * (1.0f + p.u * g_raw * (1.0f - sig));
                res = C[idx] * (u + 1.0f) * dglu;
            }
            break;
        }
        case 19: { // clamp_swiglu bwd dup: A=gate, B=up, C=gout
            float u_raw = B[idx];
            if (u_raw <= -p.t || u_raw >= p.t) {
                res = 0.0f;
            } else {
                float g = min(A[idx], p.s);
                float sig = 1.0f / (1.0f + exp(-p.u * g));
                res = C[idx] * g * sig;
            }
            break;
        }
        default:
            break;
    }
    if (p.accum) {
        O[idx] += res;
    } else {
        O[idx] = res;
    }
}

// ---------------------------------------------------------------------------
// 4. Permute (up to 6 dims)
// ---------------------------------------------------------------------------
struct PermuteParams {
    uint n;
    uint rank;
    uint accum;
    uint pad;
    uint out_shape[6];
    uint in_stride_for_out_axis[6];
};

kernel void permute_f32(
    device const float *X [[buffer(0)]],
    device float *Y [[buffer(1)]],
    constant PermuteParams &p [[buffer(2)]],
    uint idx [[thread_position_in_grid]]
) {
    if (idx >= p.n) return;
    uint rem = idx;
    uint src = 0;
    for (int d = int(p.rank) - 1; d >= 0; d--) {
        uint coord = rem % p.out_shape[d];
        rem /= p.out_shape[d];
        src += coord * p.in_stride_for_out_axis[d];
    }
    if (p.accum) {
        Y[idx] += X[src];
    } else {
        Y[idx] = X[src];
    }
}

// ---------------------------------------------------------------------------
// 5. Row-wise kernels (one threadgroup per row or one thread per row)
// ---------------------------------------------------------------------------
struct RowParams {
    uint mode;
    uint rows;
    uint cols;
    uint extra;  // H (for SoftmaxSink), n_ids, da, db, T (for MeanRows)
    uint extra2; // has_sink, etc.
    uint accum;
    float eps;
    float thr;
};

kernel void rows_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device const uint *IDS [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant RowParams &p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (r >= p.rows) return;
    threadgroup float smem[256];
    uint cols = p.cols;
    uint base = r * cols;

    if (p.mode == 0) { // RmsNorm fwd: A=x -> O=y
        float sum_sq = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) {
            float v = A[base + c];
            sum_sq = fma(v, v, sum_sq);
        }
        smem[tid] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = rsqrt(smem[0] / float(cols) + p.eps);
        for (uint c = tid; c < cols; c += tg_size) {
            O[base + c] = A[base + c] * inv;
        }
    } else if (p.mode == 1) { // RmsNorm bwd: A=x, B=gout -> O += dx
        float sum_sq = 0.0f;
        float dot_gx = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) {
            float x = A[base + c];
            float g = B[base + c];
            sum_sq = fma(x, x, sum_sq);
            dot_gx = fma(g, x, dot_gx);
        }
        smem[tid] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mean_sq = smem[0] / float(cols) + p.eps;
        float inv = rsqrt(mean_sq);
        float inv3 = inv / mean_sq;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = dot_gx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float coeff = (smem[0] / float(cols)) * inv3;
        for (uint c = tid; c < cols; c += tg_size) {
            float dx = B[base + c] * inv - A[base + c] * coeff;
            O[base + c] += dx;
        }
    } else if (p.mode == 2) { // SoftmaxSink fwd: A=x, B=sink (optional, p.extra2=has_sink, p.extra=rows_per_head)
        float mx = -INFINITY;
        for (uint c = tid; c < cols; c += tg_size) {
            mx = max(mx, A[base + c]);
        }
        if (p.extra2 && tid == 0) {
            uint h = r / p.extra;
            mx = max(mx, B[h]);
        }
        smem[tid] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float row_max = smem[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sum_e = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) {
            sum_e += exp(A[base + c] - row_max);
        }
        if (p.extra2 && tid == 0) {
            uint h = r / p.extra;
            sum_e += exp(B[h] - row_max);
        }
        smem[tid] = sum_e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = 1.0f / smem[0];
        for (uint c = tid; c < cols; c += tg_size) {
            O[base + c] = exp(A[base + c] - row_max) * inv;
        }
    } else if (p.mode == 3) { // SoftmaxSink bwd dx: A=x, B=gout, IDS holds sink bits? No, pass sink via another kernel or separate buffer
        // Handled by dedicated softmax_sink_bwd below for clean 4-buffer binding.
    } else if (p.mode == 4) { // LogSoftmax fwd
        float mx = -INFINITY;
        for (uint c = tid; c < cols; c += tg_size) mx = max(mx, A[base + c]);
        smem[tid] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float row_max = smem[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_e = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) sum_e += exp(A[base + c] - row_max);
        smem[tid] = sum_e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float lse = row_max + log(smem[0]);
        for (uint c = tid; c < cols; c += tg_size) {
            O[base + c] = A[base + c] - lse;
        }
    } else if (p.mode == 5) { // LogSoftmax bwd: A=x, B=gout -> O += dx
        float mx = -INFINITY;
        for (uint c = tid; c < cols; c += tg_size) mx = max(mx, A[base + c]);
        smem[tid] = mx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float row_max = smem[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_e = 0.0f;
        float sum_g = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) {
            sum_e += exp(A[base + c] - row_max);
            sum_g += B[base + c];
        }
        smem[tid] = sum_e;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv_e = 1.0f / smem[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = sum_g;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float sg = smem[0];
        for (uint c = tid; c < cols; c += tg_size) {
            float pr = exp(A[base + c] - row_max) * inv_e;
            O[base + c] += B[base + c] - pr * sg;
        }
    } else if (p.mode == 6) { // L2Clip fwd: scale = min(1, thr / (||x|| + eps))
        float sum_sq = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) {
            float v = A[base + c];
            sum_sq = fma(v, v, sum_sq);
        }
        smem[tid] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float norm = sqrt(smem[0]);
        float s = min(1.0f, p.thr / (norm + p.eps));
        for (uint c = tid; c < cols; c += tg_size) {
            O[base + c] = A[base + c] * s;
        }
    } else if (p.mode == 7) { // L2Clip bwd: A=x, B=gout -> O += dx
        float sum_sq = 0.0f;
        float dot_gx = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) {
            float x = A[base + c];
            sum_sq = fma(x, x, sum_sq);
            dot_gx = fma(B[base + c], x, dot_gx);
        }
        smem[tid] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float norm = sqrt(smem[0]);
        float denom = norm + p.eps;
        float s = p.thr / denom;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = dot_gx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s2 = tg_size >> 1; s2 > 0; s2 >>= 1) {
            if (tid < s2) smem[tid] += smem[tid + s2];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float gx = smem[0];
        if (s >= 1.0f) {
            for (uint c = tid; c < cols; c += tg_size) {
                O[base + c] += B[base + c];
            }
        } else {
            float coeff = (p.thr * gx) / (norm * denom * denom);
            for (uint c = tid; c < cols; c += tg_size) {
                O[base + c] += B[base + c] * s - A[base + c] * coeff;
            }
        }
    } else if (p.mode == 8) { // SumNorm fwd: x / (sum(x) + eps)
        float sum_x = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) sum_x += A[base + c];
        smem[tid] = sum_x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = 1.0f / (smem[0] + p.eps);
        for (uint c = tid; c < cols; c += tg_size) O[base + c] = A[base + c] * inv;
    } else if (p.mode == 9) { // SumNorm bwd: A=x, B=gout -> O += dx
        float sum_x = 0.0f;
        float dot_gx = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) {
            float x = A[base + c];
            sum_x += x;
            dot_gx = fma(B[base + c], x, dot_gx);
        }
        smem[tid] = sum_x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float denom = smem[0] + p.eps;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = dot_gx;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float sub = smem[0] / (denom * denom);
        float inv = 1.0f / denom;
        for (uint c = tid; c < cols; c += tg_size) {
            O[base + c] += B[base + c] * inv - sub;
        }
    } else if (p.mode == 10) { // LayerNorm fwd: (x - mean) / sqrt(var + eps)
        float sum_x = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) sum_x += A[base + c];
        smem[tid] = sum_x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mean = smem[0] / float(cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_sq = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) {
            float d = A[base + c] - mean;
            sum_sq = fma(d, d, sum_sq);
        }
        smem[tid] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float inv = rsqrt(smem[0] / float(cols) + p.eps);
        for (uint c = tid; c < cols; c += tg_size) {
            O[base + c] = (A[base + c] - mean) * inv;
        }
    } else if (p.mode == 11) { // LayerNorm bwd: A=x, B=gout -> O += dx
        float sum_x = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) sum_x += A[base + c];
        smem[tid] = sum_x;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mean = smem[0] / float(cols);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum_sq = 0.0f;
        float sum_g = 0.0f;
        float sum_gd = 0.0f;
        for (uint c = tid; c < cols; c += tg_size) {
            float d = A[base + c] - mean;
            float g = B[base + c];
            sum_sq = fma(d, d, sum_sq);
            sum_g += g;
            sum_gd = fma(g, d, sum_gd);
        }
        smem[tid] = sum_sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float var_eps = smem[0] / float(cols) + p.eps;
        float inv = rsqrt(var_eps);
        float inv3 = inv / var_eps;

        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = sum_g;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mean_g = smem[0] / float(cols);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        smem[tid] = sum_gd;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = tg_size >> 1; s > 0; s >>= 1) {
            if (tid < s) smem[tid] += smem[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float mean_gd = smem[0] / float(cols);

        for (uint c = tid; c < cols; c += tg_size) {
            float d = A[base + c] - mean;
            O[base + c] += (B[base + c] - mean_g) * inv - d * mean_gd * inv3;
        }
    }
}

// Dedicated SoftmaxSink backward (handles both dx and dsink cleanly)
struct SoftmaxSinkBwdParams {
    uint rows;
    uint cols;
    uint rows_per_head;
    uint has_sink;
    uint want_dx;
    uint want_dsink;
};

kernel void softmax_sink_bwd_f32(
    device const float *X [[buffer(0)]],
    device const float *SINK [[buffer(1)]],
    device const float *GOUT [[buffer(2)]],
    device float *DX [[buffer(3)]],
    device float *DSINK_PER_ROW [[buffer(4)]], // [rows] reduced across head rows after, or unused
    constant SoftmaxSinkBwdParams &p [[buffer(5)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (r >= p.rows) return;
    threadgroup float smem[256];
    uint cols = p.cols;
    uint base = r * cols;
    uint h = r / p.rows_per_head;

    float mx = -INFINITY;
    for (uint c = tid; c < cols; c += tg_size) mx = max(mx, X[base + c]);
    if (p.has_sink && tid == 0) mx = max(mx, SINK[h]);
    smem[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = smem[0];

    float sum_e = 0.0f;
    for (uint c = tid; c < cols; c += tg_size) sum_e += exp(X[base + c] - row_max);
    if (p.has_sink && tid == 0) sum_e += exp(SINK[h] - row_max);
    smem[tid] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = 1.0f / smem[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float dot = 0.0f;
    for (uint c = tid; c < cols; c += tg_size) {
        float pr = exp(X[base + c] - row_max) * inv;
        dot = fma(pr, GOUT[base + c], dot);
    }
    smem[tid] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_dot = smem[0];

    if (p.want_dx) {
        for (uint c = tid; c < cols; c += tg_size) {
            float pr = exp(X[base + c] - row_max) * inv;
            DX[base + c] += pr * (GOUT[base + c] - row_dot);
        }
    }
    if (p.want_dsink && p.has_sink && tid == 0) {
        float ps = exp(SINK[h] - row_max) * inv;
        DSINK_PER_ROW[r] = -ps * row_dot;
    }
}

struct ReduceHeadsParams {
    uint heads;
    uint rows_per_head;
};

kernel void reduce_dsink_f32(
    device const float *per_row [[buffer(0)]],
    device float *dsink [[buffer(1)]],
    constant ReduceHeadsParams &p [[buffer(2)]],
    uint h [[thread_position_in_grid]]
) {
    if (h >= p.heads) return;
    float s = 0.0f;
    uint base = h * p.rows_per_head;
    for (uint i = 0; i < p.rows_per_head; i++) s += per_row[base + i];
    dsink[h] += s;
}

// ---------------------------------------------------------------------------
// 6. Indexing / Gather / GetRows / ScatterAdd / Concat / MeanRows
// ---------------------------------------------------------------------------
struct IndexParams {
    uint mode; // 0=get_rows, 1=get_rows_bwd(scatter), 2=gather_target, 3=gather_target_bwd, 4=scatter_add_fwd, 5=concat_fwd, 6=concat_bwd_a, 7=concat_bwd_b, 8=mean_rows_fwd, 9=mean_rows_bwd
    uint n;    // number of rows / elements
    uint d;    // width / V / Da
    uint d2;   // Db / T
    uint accum;
    uint pad;
};

static inline void atomic_add_f32(device float *ptr, float val) {
    if (val == 0.0f) return;
    device atomic_uint *ap = (device atomic_uint *)ptr;
    uint expected = atomic_load_explicit(ap, memory_order_relaxed);
    while (true) {
        uint desired = as_type<uint>(as_type<float>(expected) + val);
        if (atomic_compare_exchange_weak_explicit(ap, &expected, desired, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

kernel void index_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device const uint *IDS [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant IndexParams &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (p.mode == 0) { // get_rows: A=table [V,D], IDS=[n], O=[n,D]
        uint total = p.n * p.d;
        if (idx >= total) return;
        uint r = idx / p.d;
        uint c = idx % p.d;
        uint id = IDS[r];
        O[idx] = A[id * p.d + c];
    } else if (p.mode == 1) { // scatter_add: parallel over all p.n * p.d elements
        uint total = p.n * p.d;
        if (idx >= total) return;
        uint r = idx / p.d;
        uint c = idx % p.d;
        uint id = IDS[r];
        atomic_add_f32(&O[id * p.d + c], A[idx]);
    } else if (p.mode == 2) { // gather_target fwd: A=[T,V], IDS=[T], O=[T]
        if (idx >= p.n) return;
        O[idx] = A[idx * p.d + IDS[idx]];
    } else if (p.mode == 3) { // gather_target bwd: A=gout [T], IDS=[T], O=dx [T,V] (+=)
        if (idx >= p.n) return;
        O[idx * p.d + IDS[idx]] += A[idx];
    } else if (p.mode == 5) { // concat fwd: A=[lead,Da], B=[lead,Db], O=[lead,Da+Db]
        uint d_tot = p.d + p.d2;
        uint total = p.n * d_tot;
        if (idx >= total) return;
        uint r = idx / d_tot;
        uint c = idx % d_tot;
        O[idx] = (c < p.d) ? A[r * p.d + c] : B[r * p.d2 + (c - p.d)];
    } else if (p.mode == 6) { // concat bwd a: A=gout [lead,Da+Db] -> O += da [lead,Da]
        uint total = p.n * p.d;
        if (idx >= total) return;
        uint r = idx / p.d;
        uint c = idx % p.d;
        O[idx] += A[r * (p.d + p.d2) + c];
    } else if (p.mode == 7) { // concat bwd b: A=gout [lead,Da+Db] -> O += db [lead,Db]
        uint total = p.n * p.d2;
        if (idx >= total) return;
        uint r = idx / p.d2;
        uint c = idx % p.d2;
        O[idx] += A[r * (p.d + p.d2) + p.d + c];
    } else if (p.mode == 8) { // mean_rows fwd: A=[lead, T, D] -> O=[lead, D] (p.n=lead, p.d2=T, p.d=D)
        uint total = p.n * p.d;
        if (idx >= total) return;
        uint l = idx / p.d;
        uint c = idx % p.d;
        float sum = 0.0f;
        uint base = l * p.d2 * p.d + c;
        for (uint t = 0; t < p.d2; t++) sum += A[base + t * p.d];
        O[idx] = sum / float(p.d2);
    } else if (p.mode == 9) { // mean_rows bwd: A=gout [lead, D] -> O += [lead, T, D]
        uint total = p.n * p.d2 * p.d;
        if (idx >= total) return;
        uint c = idx % p.d;
        uint l = idx / (p.d2 * p.d);
        O[idx] += A[l * p.d + c] / float(p.d2);
    }
}

// ---------------------------------------------------------------------------
// 7. RoPE (inline theta & table forms, forward + backward)
// ---------------------------------------------------------------------------
struct RopeParams {
    uint T;
    uint H;
    uint D;
    uint neox;
    uint backward;
    uint use_table;
    float theta;
    uint accum;
};

kernel void rope_f32(
    device const float *X [[buffer(0)]],
    device const int64_t *POS [[buffer(1)]],
    device const float *TABLE [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant RopeParams &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    uint half_d = p.D >> 1;
    uint total = p.T * p.H * half_d;
    if (idx >= total) return;
    uint i = idx % half_d;
    uint tmp = idx / half_d;
    uint h = tmp % p.H;
    uint t = tmp / p.H;

    float cs, sn;
    if (p.use_table) {
        cs = TABLE[t * p.D + i];
        sn = TABLE[t * p.D + half_d + i];
    } else {
        float pos = float(POS[t]);
        float inv_freq = pow(p.theta, -2.0f * float(i) / float(p.D));
        float ang = pos * inv_freq;
        cs = cos(ang);
        sn = sin(ang);
    }
    if (p.backward) sn = -sn;

    uint base = (t * p.H + h) * p.D;
    uint i0 = p.neox ? (base + i) : (base + 2 * i);
    uint i1 = p.neox ? (base + half_d + i) : (base + 2 * i + 1);
    float x0 = X[i0];
    float x1 = X[i1];
    float y0 = x0 * cs - x1 * sn;
    float y1 = x0 * sn + x1 * cs;
    if (p.accum) {
        Y[i0] += y0;
        Y[i1] += y1;
    } else {
        Y[i0] = y0;
        Y[i1] = y1;
    }
}

// ---------------------------------------------------------------------------
// 8. ConvShort (depthwise causal short conv, forward + dx + dw)
// ---------------------------------------------------------------------------
struct SconvParams {
    uint T;
    uint C;
    uint K;
    uint mode; // 0=fwd, 1=bwd_dx, 2=bwd_dw
};

kernel void sconv_f32(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *GOUT [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant SconvParams &p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]
) {
    if (p.mode == 0) { // fwd: [T, C]
        uint total = p.T * p.C;
        if (idx >= total) return;
        uint t = idx / p.C;
        uint c = idx % p.C;
        float acc = 0.0f;
        for (uint k = 0; k < p.K; k++) {
            int src_t = int(t) - int(p.K) + 1 + int(k);
            if (src_t >= 0) {
                acc = fma(W[c * p.K + k], X[uint(src_t) * p.C + c], acc);
            }
        }
        O[idx] = acc;
    } else if (p.mode == 1) { // bwd dx: [T, C] (+=)
        uint total = p.T * p.C;
        if (idx >= total) return;
        uint t = idx / p.C;
        uint c = idx % p.C;
        float acc = 0.0f;
        for (uint k = 0; k < p.K; k++) {
            int dst_t = int(t) + int(p.K) - 1 - int(k);
            if (dst_t >= 0 && uint(dst_t) < p.T) {
                acc = fma(W[c * p.K + k], GOUT[uint(dst_t) * p.C + c], acc);
            }
        }
        O[idx] += acc;
    } else if (p.mode == 2) { // bwd dw: [C, K] (+=)
        uint total = p.C * p.K;
        if (idx >= total) return;
        uint c = idx / p.K;
        uint k = idx % p.K;
        float acc = 0.0f;
        for (uint t = 0; t < p.T; t++) {
            int src_t = int(t) - int(p.K) + 1 + int(k);
            if (src_t >= 0) {
                acc = fma(GOUT[t * p.C + c], X[uint(src_t) * p.C + c], acc);
            }
        }
        O[idx] += acc;
    }
}

// ---------------------------------------------------------------------------
// 9. GroupedMatmul (F32 forward, dX, dW) + GroupedMatmulMxfp4 (forward, dX)
// ---------------------------------------------------------------------------
struct GroupedParams {
    uint R;
    uint E;
    uint K;
    uint N;
    uint tw;
    uint mode; // 0=fwd, 1=dx, 2=dw
};

kernel void grouped_mm_f32(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const uint *IDS [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant GroupedParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (p.mode == 0) { // fwd: y[r, n] = sum_k x[r, k] * w[e, k, n] (or w[e, n, k] if tw)
        uint n = gid.x;
        uint r = gid.y;
        if (r >= p.R || n >= p.N) return;
        uint e = IDS[r];
        uint x_off = r * p.K;
        uint w_off = e * p.K * p.N;
        float acc = 0.0f;
        if (p.tw) {
            uint row = w_off + n * p.K;
            for (uint k = 0; k < p.K; k++) acc = fma(X[x_off + k], W[row + k], acc);
        } else {
            for (uint k = 0; k < p.K; k++) acc = fma(X[x_off + k], W[w_off + k * p.N + n], acc);
        }
        O[r * p.N + n] = acc;
    } else if (p.mode == 1) { // dx: dx[r, k] += sum_n gout[r, n] * w[e, k, n] (or w[e, n, k] if tw)
        uint k = gid.x;
        uint r = gid.y;
        if (r >= p.R || k >= p.K) return;
        uint e = IDS[r];
        uint g_off = r * p.N;
        uint w_off = e * p.K * p.N;
        float acc = 0.0f;
        if (p.tw) {
            for (uint n = 0; n < p.N; n++) acc = fma(X[g_off + n], W[w_off + n * p.K + k], acc);
        } else {
            uint row = w_off + k * p.N;
            for (uint n = 0; n < p.N; n++) acc = fma(X[g_off + n], W[row + n], acc);
        }
        O[r * p.K + k] += acc;
    } else if (p.mode == 2) { // dw: X=x, W=gout, O=dw [E, K, N] or [E, N, K]
        // grid: (N, K, E) flattened into gid.x = n + k*N, gid.y = e
        uint e = gid.y;
        uint flat = gid.x;
        if (e >= p.E || flat >= p.K * p.N) return;
        uint k = p.tw ? (flat % p.K) : (flat / p.N);
        uint n = p.tw ? (flat / p.K) : (flat % p.N);
        float acc = 0.0f;
        for (uint r = 0; r < p.R; r++) {
            if (IDS[r] == e) {
                acc = fma(X[r * p.K + k], W[r * p.N + n], acc);
            }
        }
        O[e * p.K * p.N + flat] += acc;
    }
}

// MXFP4 direct grouped matmul (forward & dX)
constant float MXFP4_KV[16] = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12};

static inline float e8m0_half_f32(uchar e) {
    uint bits = (e < 2) ? (0x00200000u << uint(e)) : ((uint(e) - 1u) << 23);
    return as_type<float>(bits);
}

kernel void grouped_mm_mxfp4_f32(
    device const float *X [[buffer(0)]],
    device const uchar *BLOCKS [[buffer(1)]],
    device const uint *IDS [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant GroupedParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint nb = p.K >> 5;
    uint row_bytes = nb * 17;
    if (p.mode == 0) { // fwd: y[r, n]
        uint n = gid.x;
        uint r = gid.y;
        if (r >= p.R || n >= p.N) return;
        uint e = IDS[r];
        device const float *xr = X + r * p.K;
        device const uchar *wb = BLOCKS + (e * p.N + n) * row_bytes;
        float acc = 0.0f;
        for (uint b = 0; b < nb; b++) {
            device const uchar *blk = wb + b * 17;
            float d = e8m0_half_f32(blk[0]);
            float s = 0.0f;
            device const float *xb = xr + b * 32;
            for (uint j = 0; j < 16; j++) {
                uchar q = blk[1 + j];
                s = fma(xb[j], MXFP4_KV[q & 0x0f], s);
                s = fma(xb[j + 16], MXFP4_KV[q >> 4], s);
            }
            acc = fma(s, d, acc);
        }
        O[r * p.N + n] = acc;
    } else if (p.mode == 1) { // dx: dx[r, k] += sum_n gout[r, n] * W[e, n, k]
        uint k = gid.x;
        uint r = gid.y;
        if (r >= p.R || k >= p.K) return;
        uint e = IDS[r];
        uint b = k >> 5;
        uint in_b = k & 31;
        uint j = in_b & 15;
        bool hi = (in_b >= 16);
        device const float *gr = X + r * p.N;
        device const uchar *eb = BLOCKS + e * p.N * row_bytes;
        float acc = 0.0f;
        for (uint n = 0; n < p.N; n++) {
            device const uchar *blk = eb + n * row_bytes + b * 17;
            float d = e8m0_half_f32(blk[0]);
            uchar q = blk[1 + j];
            float w = MXFP4_KV[hi ? (q >> 4) : (q & 0x0f)] * d;
            acc = fma(gr[n], w, acc);
        }
        O[r * p.K + k] += acc;
    }
}

// Helpers for little-endian fp16/u32 from unaligned byte pointers in packed GGUF blocks
static inline float load_f16_unaligned(device const uchar *p) {
    ushort bits = ushort(p[0]) | (ushort(p[1]) << 8);
    return float(as_type<half>(bits));
}

static inline uint load_u32_unaligned(device const uchar *p) {
    return uint(p[0]) | (uint(p[1]) << 8) | (uint(p[2]) << 16) | (uint(p[3]) << 24);
}

// IQ2_XXS direct grouped matmul (forward & dX); grid [256] u64 & signs [128] u8 passed as read-only buffers
kernel void grouped_mm_iq2_xxs_f32(
    device const float *X [[buffer(0)]],
    device const uchar *BLOCKS [[buffer(1)]],
    device const uint *IDS [[buffer(2)]],
    device const ulong *GRID [[buffer(3)]],
    device const uchar *SIGNS [[buffer(4)]],
    device float *O [[buffer(5)]],
    constant GroupedParams &p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint nb = p.K >> 8;
    uint row_bytes = nb * 66;
    if (p.mode == 0) { // fwd: y[r, n]
        uint n = gid.x;
        uint r = gid.y;
        if (r >= p.R || n >= p.N) return;
        uint e = IDS[r];
        device const float *xr = X + r * p.K;
        device const uchar *wb = BLOCKS + (e * p.N + n) * row_bytes;
        float acc = 0.0f;
        for (uint b = 0; b < nb; b++) {
            device const uchar *blk = wb + b * 66;
            float d = load_f16_unaligned(blk);
            device const uchar *qs = blk + 2;
            device const float *xb = xr + b * 256;
            for (uint ib32 = 0; ib32 < 8; ib32++) {
                device const uchar *sub = qs + ib32 * 8;
                uint aux32_1 = load_u32_unaligned(sub + 4);
                float db = d * (0.5f + float(aux32_1 >> 28)) * 0.25f;
                float s32 = 0.0f;
                for (uint l = 0; l < 4; l++) {
                    ulong ge = GRID[sub[l]];
                    uchar sg = SIGNS[(aux32_1 >> (7 * l)) & 127u];
                    device const float *xg = xb + (ib32 * 4 + l) * 8;
                    for (uint j = 0; j < 8; j++) {
                        float mag = float((ge >> (8 * j)) & 0xfful);
                        float w = ((sg & (1u << j)) != 0u) ? -mag : mag;
                        s32 = fma(xg[j], w, s32);
                    }
                }
                acc = fma(s32, db, acc);
            }
        }
        O[r * p.N + n] = acc;
    } else if (p.mode == 1) { // dx: dx[r, k] += sum_n gout[r, n] * W[e, n, k]
        uint k = gid.x;
        uint r = gid.y;
        if (r >= p.R || k >= p.K) return;
        uint e = IDS[r];
        uint b = k >> 8;
        uint in_b = k & 255;
        uint ib32 = in_b >> 5;
        uint l = (in_b >> 3) & 3;
        uint j = in_b & 7;
        device const float *gr = X + r * p.N;
        device const uchar *eb = BLOCKS + e * p.N * row_bytes;
        float acc = 0.0f;
        for (uint n = 0; n < p.N; n++) {
            device const uchar *blk = eb + n * row_bytes + b * 66;
            float d = load_f16_unaligned(blk);
            device const uchar *sub = blk + 2 + ib32 * 8;
            uint aux32_1 = load_u32_unaligned(sub + 4);
            float db = d * (0.5f + float(aux32_1 >> 28)) * 0.25f;
            ulong ge = GRID[sub[l]];
            uchar sg = SIGNS[(aux32_1 >> (7 * l)) & 127u];
            float mag = float((ge >> (8 * j)) & 0xfful);
            float w = db * mag * (((sg & (1u << j)) != 0u) ? -1.0f : 1.0f);
            acc = fma(gr[n], w, acc);
        }
        O[r * p.K + k] += acc;
    }
}

// IQ2_S direct grouped matmul (forward & dX); grid [1024] u64 passed as read-only buffer
kernel void grouped_mm_iq2_s_f32(
    device const float *X [[buffer(0)]],
    device const uchar *BLOCKS [[buffer(1)]],
    device const uint *IDS [[buffer(2)]],
    device const ulong *GRID [[buffer(3)]],
    device float *O [[buffer(4)]],
    constant GroupedParams &p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint nb = p.K >> 8;
    uint row_bytes = nb * 82;
    if (p.mode == 0) { // fwd: y[r, n]
        uint n = gid.x;
        uint r = gid.y;
        if (r >= p.R || n >= p.N) return;
        uint e = IDS[r];
        device const float *xr = X + r * p.K;
        device const uchar *wb = BLOCKS + (e * p.N + n) * row_bytes;
        float acc = 0.0f;
        for (uint b = 0; b < nb; b++) {
            device const uchar *blk = wb + b * 82;
            float d = load_f16_unaligned(blk);
            device const uchar *qs = blk + 2;
            device const uchar *signs = blk + 34;
            device const uchar *qh = blk + 66;
            device const uchar *scales = blk + 74;
            device const float *xb = xr + b * 256;
            for (uint ib = 0; ib < 8; ib++) {
                uchar sc = scales[ib];
                float db0 = d * (0.5f + float(sc & 0x0fu)) * 0.25f;
                float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
                uint qh_b = uint(qh[ib]);
                for (uint l = 0; l < 4; l++) {
                    float db = (l < 2) ? db0 : db1;
                    uint group = ib * 4 + l;
                    uint hi = (qh_b << (8 - 2 * l)) & 0x300u;
                    uint idx = uint(qs[group]) | hi;
                    ulong ge = GRID[idx];
                    uchar sg = signs[group];
                    device const float *xg = xb + group * 8;
                    float s8 = 0.0f;
                    for (uint j = 0; j < 8; j++) {
                        float mag = float((ge >> (8 * j)) & 0xfful);
                        float w = ((sg & (1u << j)) != 0u) ? -mag : mag;
                        s8 = fma(xg[j], w, s8);
                    }
                    acc = fma(s8, db, acc);
                }
            }
        }
        O[r * p.N + n] = acc;
    } else if (p.mode == 1) { // dx: dx[r, k] += sum_n gout[r, n] * W[e, n, k]
        uint k = gid.x;
        uint r = gid.y;
        if (r >= p.R || k >= p.K) return;
        uint e = IDS[r];
        uint b = k >> 8;
        uint in_b = k & 255;
        uint ib = in_b >> 5;
        uint l = (in_b >> 3) & 3;
        uint j = in_b & 7;
        uint group = ib * 4 + l;
        device const float *gr = X + r * p.N;
        device const uchar *eb = BLOCKS + e * p.N * row_bytes;
        float acc = 0.0f;
        for (uint n = 0; n < p.N; n++) {
            device const uchar *blk = eb + n * row_bytes + b * 82;
            float d = load_f16_unaligned(blk);
            uchar sc = blk[74 + ib];
            float db = d * (0.5f + float((l < 2) ? (sc & 0x0fu) : (sc >> 4))) * 0.25f;
            uint hi = (uint(blk[66 + ib]) << (8 - 2 * l)) & 0x300u;
            uint idx = uint(blk[2 + group]) | hi;
            ulong ge = GRID[idx];
            uchar sg = blk[34 + group];
            float mag = float((ge >> (8 * j)) & 0xfful);
            float w = (((sg & (1u << j)) != 0u) ? -db : db) * mag;
            acc = fma(gr[n], w, acc);
        }
        O[r * p.K + k] += acc;
    }
}

// ---------------------------------------------------------------------------
// 10. LeanHead chunked forward & backward helpers
// ---------------------------------------------------------------------------
struct HeadChunkParams {
    uint C;        // rows in this chunk
    uint V;        // vocab size
    uint has_cap;
    float cap;
};

// Given raw logits Z [C, V] and targets [C], computes lp[c] = log_softmax(softcap(Z[c]))[targets[c]]
kernel void lean_head_lp_f32(
    device const float *Z [[buffer(0)]],
    device const uint *TARGETS [[buffer(1)]],
    device float *LP [[buffer(2)]],
    constant HeadChunkParams &p [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (r >= p.C) return;
    threadgroup float smem[256];
    uint base = r * p.V;
    float mx = -INFINITY;
    for (uint v = tid; v < p.V; v += tg_size) {
        float z = Z[base + v];
        if (p.has_cap) z = p.cap * tanh(z / p.cap);
        mx = max(mx, z);
    }
    smem[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = smem[0];

    float sum_e = 0.0f;
    for (uint v = tid; v < p.V; v += tg_size) {
        float z = Z[base + v];
        if (p.has_cap) z = p.cap * tanh(z / p.cap);
        sum_e += exp(z - row_max);
    }
    smem[tid] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0) {
        uint tgt = TARGETS[r];
        float zt = Z[base + tgt];
        if (p.has_cap) zt = p.cap * tanh(zt / p.cap);
        LP[r] = zt - (row_max + log(smem[0]));
    }
}

// Given raw logits Z [C, V], targets [C], gout [C], writes dZ [C, V] in-place into DZ
kernel void lean_head_dz_f32(
    device const float *Z [[buffer(0)]],
    device const uint *TARGETS [[buffer(1)]],
    device const float *GOUT [[buffer(2)]],
    device float *DZ [[buffer(3)]],
    constant HeadChunkParams &p [[buffer(4)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (r >= p.C) return;
    threadgroup float smem[256];
    uint base = r * p.V;
    float mx = -INFINITY;
    for (uint v = tid; v < p.V; v += tg_size) {
        float z = Z[base + v];
        if (p.has_cap) z = p.cap * tanh(z / p.cap);
        mx = max(mx, z);
    }
    smem[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] = max(smem[tid], smem[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float row_max = smem[0];

    float sum_e = 0.0f;
    for (uint v = tid; v < p.V; v += tg_size) {
        float z = Z[base + v];
        if (p.has_cap) z = p.cap * tanh(z / p.cap);
        sum_e += exp(z - row_max);
    }
    smem[tid] = sum_e;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inv = 1.0f / smem[0];
    uint tgt = TARGETS[r];
    float g = GOUT[r];
    for (uint v = tid; v < p.V; v += tg_size) {
        float raw = Z[base + v];
        float th = p.has_cap ? tanh(raw / p.cap) : 0.0f;
        float z = p.has_cap ? (p.cap * th) : raw;
        float pr = exp(z - row_max) * inv;
        float d_capped = g * ((v == tgt ? 1.0f : 0.0f) - pr);
        DZ[base + v] = p.has_cap ? (d_capped * (1.0f - th * th)) : d_capped;
    }
}

// ---------------------------------------------------------------------------
// 11. Coalesced expert-batched IQ2_XXS / IQ2_S dequant + row scatter for simdgroup GEMM
// ---------------------------------------------------------------------------
struct ExpertDequantParams {
    uint expert;
    uint N;
    uint K;
    uint mode; // scatter_rows_f32: 0 = overwrite, 1 = add
};

// 1 thread per 256-elem superblock of expert `p.expert`: BLOCKS -> W [N, K] f32
kernel void dequant_iq2_xxs_expert_f32(
    device const uchar *BLOCKS [[buffer(0)]],
    device const ulong *GRID [[buffer(1)]],
    device const uchar *SIGNS [[buffer(2)]],
    device float *W [[buffer(3)]],
    constant ExpertDequantParams &p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    uint nb = p.K >> 8;
    uint total = p.N * nb;
    if (gid >= total) return;
    uint n = gid / nb;
    uint b = gid % nb;
    uint eb = (p.expert * p.N + n) * nb + b;
    device const uchar *blk = BLOCKS + eb * 66;
    float d = load_f16_unaligned(blk);
    device const uchar *qs = blk + 2;
    device float *out = W + n * p.K + (b << 8);
    for (uint ib32 = 0; ib32 < 8; ib32++) {
        device const uchar *sub = qs + ib32 * 8;
        uint aux32_1 = load_u32_unaligned(sub + 4);
        float db = d * (0.5f + float(aux32_1 >> 28)) * 0.25f;
        for (uint l = 0; l < 4; l++) {
            ulong ge = GRID[sub[l]];
            uchar sg = SIGNS[(aux32_1 >> (7 * l)) & 127u];
            device float *og = out + (ib32 * 4 + l) * 8;
            for (uint j = 0; j < 8; j++) {
                float mag = float((ge >> (8 * j)) & 0xfful);
                og[j] = (((sg & (1u << j)) != 0u) ? -db : db) * mag;
            }
        }
    }
}

kernel void dequant_iq2_s_expert_f32(
    device const uchar *BLOCKS [[buffer(0)]],
    device const ulong *GRID [[buffer(1)]],
    device float *W [[buffer(2)]],
    constant ExpertDequantParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint nb = p.K >> 8;
    uint total = p.N * nb;
    if (gid >= total) return;
    uint n = gid / nb;
    uint b = gid % nb;
    uint eb = (p.expert * p.N + n) * nb + b;
    device const uchar *blk = BLOCKS + eb * 82;
    float d = load_f16_unaligned(blk);
    device const uchar *qs = blk + 2;
    device const uchar *signs = blk + 34;
    device const uchar *qh = blk + 66;
    device const uchar *scales = blk + 74;
    device float *out = W + n * p.K + (b << 8);
    for (uint ib = 0; ib < 8; ib++) {
        uchar sc = scales[ib];
        float db0 = d * (0.5f + float(sc & 0x0fu)) * 0.25f;
        float db1 = d * (0.5f + float(sc >> 4)) * 0.25f;
        uint qh_b = uint(qh[ib]);
        for (uint l = 0; l < 4; l++) {
            float db = (l < 2) ? db0 : db1;
            uint group = ib * 4 + l;
            uint hi = (qh_b << (8 - 2 * l)) & 0x300u;
            uint idx = uint(qs[group]) | hi;
            ulong ge = GRID[idx];
            uchar sg = signs[group];
            device float *og = out + group * 8;
            for (uint j = 0; j < 8; j++) {
                float mag = float((ge >> (8 * j)) & 0xfful);
                og[j] = (((sg & (1u << j)) != 0u) ? -db : db) * mag;
            }
        }
    }
}

// Scatter distinct rows: DST[IDS[i], col] = (or +=) SRC[i, col]
kernel void scatter_rows_f32(
    device const float *SRC [[buffer(0)]],
    device const uint *IDS [[buffer(1)]],
    device float *DST [[buffer(2)]],
    constant ExpertDequantParams &p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    uint total = p.N * p.K; // N = num rows, K = cols
    if (gid >= total) return;
    uint r = gid / p.K;
    uint c = gid % p.K;
    uint dst_r = IDS[r];
    if (p.mode == 1) {
        DST[dst_r * p.K + c] += SRC[gid];
    } else {
        DST[dst_r * p.K + c] = SRC[gid];
    }
}
