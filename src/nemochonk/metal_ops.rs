// SPDX-License-Identifier: Apache-2.0
//! Native Apple Silicon Metal `simdgroup_float8x8` compute kernels for NemoChonk-Nano:
//! - `nc_f32_mm_t_mma`: `Y[M, N] = X[M, K] @ W[N, K]^T` (F32)
//! - `nc_bf16_mm_t_mma`: `Y[M, N] = X[M, K] @ W_bf16[N, K]^T` (BF16 weights)
//! - `nc_mxfp4_mm_t_mma`: `Y[M, N] = X[M, K] @ dequant(W_mxfp4[N, K/2], S[N, K/32])^T` (InterleavedLoHi MXFP4)
//! - `nc_xtx_mma`: `H[K, K] += X[M, K]^T @ X[M, K]` (F32 Hessian accumulation)
//! - `nc_xtx_blk128_mma`: `H_blk[K/128, 128, 128] += block-diagonal X^T X` (ultra-fast `w2` Hessian)
//! - `nc_xty_blk128_mma`: `H_blk[K/128, 128, 128] += block-diagonal X^T Y` (cross-Gram for `w1->w2` ridge)

#[cfg(target_os = "macos")]
use std::ffi::{CStr, CString};
#[cfg(target_os = "macos")]
use std::os::raw::{c_char, c_void};

#[cfg(target_os = "macos")]
use anyhow::{bail, Result};

#[cfg(target_os = "macos")]
const NEMO_OPS_MSL: &str = r#"
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct MmParams {
    uint M;
    uint N;
    uint K;
    uint _pad0;
    ulong x_off;
    ulong w_off;
    ulong s_off;
    ulong y_off;
};

struct XtxParams {
    uint M;
    uint K;
    uint accum;
    uint _pad0;
    ulong x_off;
    ulong h_off;
};

static inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

constant float kMxfp4Lut[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

static inline float e8m0_half_f32(uchar e) {
    if (e < 2u) {
        return ldexp(1.0f, int(e) - 128);
    }
    return as_type<float>(uint(e - 1u) << 23);
}

// Y[M, N] = X[M, K] @ W[N, K]^T (F32, 32x32 +4-padded, 9.0 KiB SRAM, direct interior store)
kernel void nc_f32_mm_t_mma(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32, BN = 32, BK = 32, S = BK + 4;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;
    uint sg_m = (sg_id >> 1) * 16, sg_n = (sg_id & 1) * 16;

    threadgroup union {
        struct {
            float As[BM][S];
            float Bs[BN][S];
        } ab;
        float Cs[BM][BN];
    } smem;

    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx >> 5, k = idx & 31u;
            smem.ab.As[r][k] = (row0 + r < p.M && k0 + k < p.K) ? X[(row0 + r) * p.K + (k0 + k)] : 0.0f;
        }
        for (uint idx = tid; idx < BN * BK; idx += 128) {
            uint n = idx >> 5, k = idx & 31u;
            smem.ab.Bs[n][k] = (col0 + n < p.N && k0 + k < p.K) ? W[(col0 + n) * p.K + (k0 + k)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 m0, m1, b0, b1;
            simdgroup_load(m0, &smem.ab.As[sg_m + 0][kk], S);
            simdgroup_load(m1, &smem.ab.As[sg_m + 8][kk], S);
            simdgroup_load(b0, &smem.ab.Bs[sg_n + 0][kk], S, 0, true);
            simdgroup_load(b1, &smem.ab.Bs[sg_n + 8][kk], S, 0, true);
            simdgroup_multiply_accumulate(a00, m0, b0, a00);
            simdgroup_multiply_accumulate(a01, m0, b1, a01);
            simdgroup_multiply_accumulate(a10, m1, b0, a10);
            simdgroup_multiply_accumulate(a11, m1, b1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row0 + BM <= p.M && col0 + BN <= p.N) {
        simdgroup_store(a00, &Y[(row0 + sg_m + 0) * p.N + (col0 + sg_n + 0)], p.N);
        simdgroup_store(a01, &Y[(row0 + sg_m + 0) * p.N + (col0 + sg_n + 8)], p.N);
        simdgroup_store(a10, &Y[(row0 + sg_m + 8) * p.N + (col0 + sg_n + 0)], p.N);
        simdgroup_store(a11, &Y[(row0 + sg_m + 8) * p.N + (col0 + sg_n + 8)], p.N);
    } else {
        simdgroup_store(a00, &smem.Cs[sg_m + 0][sg_n + 0], BN);
        simdgroup_store(a01, &smem.Cs[sg_m + 0][sg_n + 8], BN);
        simdgroup_store(a10, &smem.Cs[sg_m + 8][sg_n + 0], BN);
        simdgroup_store(a11, &smem.Cs[sg_m + 8][sg_n + 8], BN);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BM * BN; idx += 128) {
            uint r = idx >> 5, n = idx & 31u;
            if (row0 + r < p.M && col0 + n < p.N) Y[(row0 + r) * p.N + (col0 + n)] = smem.Cs[r][n];
        }
    }
}

// Y[M, N] = X[M, K] @ W[N, K]^T (F32, 64x64 BK=16 +4-padded, 8 SGs x 8 acc, 10.0 KiB SRAM)
kernel void nc_f32_mm_t_mma64(
    device const float* X [[buffer(0)]],
    device const float* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64, BN = 64, BK = 16, S = BK + 4;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;
    // 8 simdgroups (256 threads) arranged 4x2: each SG owns 16x32 (2x4 = 8 accumulators).
    uint sg_m = (sg_id >> 1) * 16, sg_n = (sg_id & 1) * 32;

    threadgroup union {
        struct {
            float As[BM][S];
            float Bs[BN][S];
        } ab;
        float Cs[BM][32];
    } smem;

    simdgroup_float8x8 acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 256) {
            uint r = idx >> 4, k = idx & 15u;
            smem.ab.As[r][k] = (row0 + r < p.M && k0 + k < p.K) ? X[(row0 + r) * p.K + (k0 + k)] : 0.0f;
        }
        for (uint idx = tid; idx < BN * BK; idx += 256) {
            uint n = idx >> 4, k = idx & 15u;
            smem.ab.Bs[n][k] = (col0 + n < p.N && k0 + k < p.K) ? W[(col0 + n) * p.K + (k0 + k)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 m0, m1, b0, b1, b2, b3;
            simdgroup_load(m0, &smem.ab.As[sg_m + 0][kk], S);
            simdgroup_load(m1, &smem.ab.As[sg_m + 8][kk], S);
            simdgroup_load(b0, &smem.ab.Bs[sg_n + 0][kk], S, 0, true);
            simdgroup_load(b1, &smem.ab.Bs[sg_n + 8][kk], S, 0, true);
            simdgroup_load(b2, &smem.ab.Bs[sg_n + 16][kk], S, 0, true);
            simdgroup_load(b3, &smem.ab.Bs[sg_n + 24][kk], S, 0, true);
            simdgroup_multiply_accumulate(acc[0][0], m0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], m0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], m0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], m0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], m1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], m1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], m1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], m1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row0 + BM <= p.M && col0 + BN <= p.N) {
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], &Y[(row0 + sg_m + i * 8) * p.N + (col0 + sg_n + j * 8)], p.N);
            }
        }
    } else {
        // Two-half 64x32 shared staging keeps SRAM <= 10.0 KiB!
        for (uint half_n = 0; half_n < 2; ++half_n) {
            if ((sg_id & 1) == half_n) {
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_store(acc[i][j], &smem.Cs[sg_m + i * 8][j * 8], 32);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint n_off = half_n * 32;
            for (uint idx = tid; idx < BM * 32; idx += 256) {
                uint r = idx >> 5, n = idx & 31u;
                if (row0 + r < p.M && col0 + n_off + n < p.N) {
                    Y[(row0 + r) * p.N + (col0 + n_off + n)] = smem.Cs[r][n];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Y[M, N] = X[M, K] @ W_bf16[N, K]^T (+4-padded)
kernel void nc_bf16_mm_t_mma(
    device const float* X [[buffer(0)]],
    device const ushort* W [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MmParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32, BN = 32, BK = 32, S = BK + 4;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;
    uint sg_m = (sg_id >> 1) * 16, sg_n = (sg_id & 1) * 16;

    threadgroup float As[BM][S];
    threadgroup float Bs[BN][S];
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK, k = idx % BK;
            As[r][k] = (row0 + r < p.M && k0 + k < p.K) ? X[(row0 + r) * p.K + (k0 + k)] : 0.0f;
        }
        for (uint idx = tid; idx < BN * BK; idx += 128) {
            uint n = idx / BK, k = idx % BK;
            Bs[n][k] = (col0 + n < p.N && k0 + k < p.K) ? bf16_to_f32(W[(col0 + n) * p.K + (k0 + k)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 m0, m1, b0, b1;
            simdgroup_load(m0, &As[sg_m + 0][kk], S);
            simdgroup_load(m1, &As[sg_m + 8][kk], S);
            simdgroup_load(b0, &Bs[sg_n + 0][kk], S, 0, true);
            simdgroup_load(b1, &Bs[sg_n + 8][kk], S, 0, true);
            simdgroup_multiply_accumulate(a00, m0, b0, a00);
            simdgroup_multiply_accumulate(a01, m0, b1, a01);
            simdgroup_multiply_accumulate(a10, m1, b0, a10);
            simdgroup_multiply_accumulate(a11, m1, b1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[BM][BN];
    simdgroup_store(a00, &Cs[sg_m + 0][sg_n + 0], BN);
    simdgroup_store(a01, &Cs[sg_m + 0][sg_n + 8], BN);
    simdgroup_store(a10, &Cs[sg_m + 8][sg_n + 0], BN);
    simdgroup_store(a11, &Cs[sg_m + 8][sg_n + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN, n = idx % BN;
        if (row0 + r < p.M && col0 + n < p.N) Y[(row0 + r) * p.N + (col0 + n)] = Cs[r][n];
    }
}

// Y[M, N] = X[M, K] @ dequant_interleaved(W_u8[N, K/2], S_u8[N, K/32])^T (K % 32 == 0, +4-padded)
kernel void nc_mxfp4_mm_t_mma(
    device const float* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device const uchar* S [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant MmParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32, BN = 32, BK = 32, ST = BK + 4;
    uint row0 = tgid.y * BM, col0 = tgid.x * BN;
    if (row0 >= p.M || col0 >= p.N) return;
    uint sg_m = (sg_id >> 1) * 16, sg_n = (sg_id & 1) * 16;
    uint half_k = p.K >> 1;
    uint nblk = p.K >> 5;
    device const float* Xp = X + p.x_off;
    device const uchar* Wp = W + p.w_off;
    device const uchar* Sp = S + p.s_off;
    device float* Yp = Y + p.y_off;

    threadgroup float As[BM][ST];
    threadgroup float Bs[BN][ST];
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        uint blk = k0 >> 5;
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK, k = idx % BK;
            As[r][k] = (row0 + r < p.M && k0 + k < p.K) ? Xp[ulong(row0 + r) * ulong(p.K) + ulong(k0 + k)] : 0.0f;
        }
        // 32 rows * 16 packed bytes = 512 bytes -> 4 bytes/thread
        for (uint idx = tid; idx < BN * 16; idx += 128) {
            uint n = idx >> 4, j = idx & 15u;
            uint gn = col0 + n;
            if (gn < p.N) {
                float d = e8m0_half_f32(Sp[ulong(gn) * ulong(nblk) + ulong(blk)]);
                uchar byte = Wp[ulong(gn) * ulong(half_k) + ulong(k0 >> 1) + ulong(j)];
                Bs[n][2u * j]      = kMxfp4Lut[byte & 0x0Fu] * d;
                Bs[n][2u * j + 1u] = kMxfp4Lut[(byte >> 4) & 0x0Fu] * d;
            } else {
                Bs[n][2u * j] = 0.0f;
                Bs[n][2u * j + 1u] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 m0, m1, b0, b1;
            simdgroup_load(m0, &As[sg_m + 0][kk], ST);
            simdgroup_load(m1, &As[sg_m + 8][kk], ST);
            simdgroup_load(b0, &Bs[sg_n + 0][kk], ST, 0, true);
            simdgroup_load(b1, &Bs[sg_n + 8][kk], ST, 0, true);
            simdgroup_multiply_accumulate(a00, m0, b0, a00);
            simdgroup_multiply_accumulate(a01, m0, b1, a01);
            simdgroup_multiply_accumulate(a10, m1, b0, a10);
            simdgroup_multiply_accumulate(a11, m1, b1, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[BM][BN];
    simdgroup_store(a00, &Cs[sg_m + 0][sg_n + 0], BN);
    simdgroup_store(a01, &Cs[sg_m + 0][sg_n + 8], BN);
    simdgroup_store(a10, &Cs[sg_m + 8][sg_n + 0], BN);
    simdgroup_store(a11, &Cs[sg_m + 8][sg_n + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN, n = idx % BN;
        if (row0 + r < p.M && col0 + n < p.N) Yp[ulong(row0 + r) * ulong(p.N) + ulong(col0 + n)] = Cs[r][n];
    }
}

// H[K, K] += X[M, K]^T @ X[M, K] (upper-triangle skip + exact symmetric mirror -> 2x faster, +4-padded)
kernel void nc_xtx_mma(
    device const float* X [[buffer(0)]],
    device float* H [[buffer(1)]],
    constant XtxParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.x < tgid.y) return;
    constexpr uint BM = 32, BN = 32, BK = 32, S = BK + 4;
    uint r0 = tgid.y * BM, c0 = tgid.x * BN;
    if (r0 >= p.K || c0 >= p.K) return;
    uint sg_m = (sg_id >> 1) * 16, sg_n = (sg_id & 1) * 16;
    device const float* Xp = X + p.x_off;
    device float* Hp = H + p.h_off;

    threadgroup float As[BM][S]; // X^T tile: [r0..r0+32, m0..m0+32]
    threadgroup float Bs[BK][S]; // X tile:   [m0..m0+32, c0..c0+32]
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint m0 = 0; m0 < p.M; m0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK, k = idx % BK;
            As[r][k] = (m0 + k < p.M && r0 + r < p.K) ? Xp[ulong(m0 + k) * ulong(p.K) + ulong(r0 + r)] : 0.0f;
        }
        for (uint idx = tid; idx < BK * BN; idx += 128) {
            uint k = idx / BN, c = idx % BN;
            Bs[k][c] = (m0 + k < p.M && c0 + c < p.K) ? Xp[ulong(m0 + k) * ulong(p.K) + ulong(c0 + c)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 m0m, m1m, b0m, b1m;
            simdgroup_load(m0m, &As[sg_m + 0][kk], S);
            simdgroup_load(m1m, &As[sg_m + 8][kk], S);
            simdgroup_load(b0m, &Bs[kk][sg_n + 0], S);
            simdgroup_load(b1m, &Bs[kk][sg_n + 8], S);
            simdgroup_multiply_accumulate(a00, m0m, b0m, a00);
            simdgroup_multiply_accumulate(a01, m0m, b1m, a01);
            simdgroup_multiply_accumulate(a10, m1m, b0m, a10);
            simdgroup_multiply_accumulate(a11, m1m, b1m, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[BM][BN];
    simdgroup_store(a00, &Cs[sg_m + 0][sg_n + 0], BN);
    simdgroup_store(a01, &Cs[sg_m + 0][sg_n + 8], BN);
    simdgroup_store(a10, &Cs[sg_m + 8][sg_n + 0], BN);
    simdgroup_store(a11, &Cs[sg_m + 8][sg_n + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool off_diag = (tgid.x > tgid.y);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN, c = idx % BN;
        uint gr = r0 + r, gc = c0 + c;
        if (gr < p.K && gc < p.K) {
            float val = Cs[r][c];
            ulong dst = ulong(gr) * ulong(p.K) + ulong(gc);
            Hp[dst] = p.accum ? (Hp[dst] + val) : val;
            if (off_diag) {
                ulong dst_t = ulong(gc) * ulong(p.K) + ulong(gr);
                Hp[dst_t] = p.accum ? (Hp[dst_t] + val) : val;
            }
        }
    }
}

// Block-128 diagonal X^T X (symmetric upper-triangle skip + exact mirror -> 2x faster, +4-padded)
// Grid: (4, 4, K/128), Block: 128
kernel void nc_xtx_blk128_mma(
    device const float* X [[buffer(0)]],
    device float* H_blk [[buffer(1)]],
    constant XtxParams& p [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.x < tgid.y) return;
    constexpr uint BM = 32, BN = 32, BK = 32, S = BK + 4;
    uint blk = tgid.z;
    uint base_k = blk * 128u;
    uint r0 = tgid.y * BM, c0 = tgid.x * BN;
    if (base_k + r0 >= p.K || base_k + c0 >= p.K) return;
    uint sg_m = (sg_id >> 1) * 16, sg_n = (sg_id & 1) * 16;
    device const float* Xp = X + p.x_off;
    device float* Hp = H_blk + p.h_off;

    threadgroup float As[BM][S];
    threadgroup float Bs[BK][S];
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint m0 = 0; m0 < p.M; m0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK, k = idx % BK;
            As[r][k] = (m0 + k < p.M) ? Xp[ulong(m0 + k) * ulong(p.K) + ulong(base_k + r0 + r)] : 0.0f;
        }
        for (uint idx = tid; idx < BK * BN; idx += 128) {
            uint k = idx / BN, c = idx % BN;
            Bs[k][c] = (m0 + k < p.M) ? Xp[ulong(m0 + k) * ulong(p.K) + ulong(base_k + c0 + c)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 m0m, m1m, b0m, b1m;
            simdgroup_load(m0m, &As[sg_m + 0][kk], S);
            simdgroup_load(m1m, &As[sg_m + 8][kk], S);
            simdgroup_load(b0m, &Bs[kk][sg_n + 0], S);
            simdgroup_load(b1m, &Bs[kk][sg_n + 8], S);
            simdgroup_multiply_accumulate(a00, m0m, b0m, a00);
            simdgroup_multiply_accumulate(a01, m0m, b1m, a01);
            simdgroup_multiply_accumulate(a10, m1m, b0m, a10);
            simdgroup_multiply_accumulate(a11, m1m, b1m, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[BM][BN];
    simdgroup_store(a00, &Cs[sg_m + 0][sg_n + 0], BN);
    simdgroup_store(a01, &Cs[sg_m + 0][sg_n + 8], BN);
    simdgroup_store(a10, &Cs[sg_m + 8][sg_n + 0], BN);
    simdgroup_store(a11, &Cs[sg_m + 8][sg_n + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong blk_off = ulong(blk) * 16384ul;
    bool off_diag = (tgid.x > tgid.y);
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN, c = idx % BN;
        float val = Cs[r][c];
        ulong dst = blk_off + ulong(r0 + r) * 128ul + ulong(c0 + c);
        Hp[dst] = p.accum ? (Hp[dst] + val) : val;
        if (off_diag) {
            ulong dst_t = blk_off + ulong(c0 + c) * 128ul + ulong(r0 + r);
            Hp[dst_t] = p.accum ? (Hp[dst_t] + val) : val;
        }
    }
}

// Block-128 cross-Gram X^T Y: H_blk[blk, 128, 128] += X[:, blk*128..(blk+1)*128]^T @ Y[:, blk*128..(blk+1)*128]
// Grid: (4, 4, K/128), Block: 128
kernel void nc_xty_blk128_mma(
    device const float* X [[buffer(0)]],
    device const float* Y [[buffer(1)]],
    device float* H_blk [[buffer(2)]],
    constant XtxParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 32, BN = 32, BK = 32;
    uint blk = tgid.z;
    uint base_k = blk * 128u;
    uint r0 = tgid.y * BM, c0 = tgid.x * BN;
    if (base_k + r0 >= p.K || base_k + c0 >= p.K) return;
    uint sg_m = (sg_id >> 1) * 16, sg_n = (sg_id & 1) * 16;

    threadgroup float As[BM][BK];
    threadgroup float Bs[BK][BN];
    simdgroup_float8x8 a00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 a11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint m0 = 0; m0 < p.M; m0 += BK) {
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK, k = idx % BK;
            As[r][k] = (m0 + k < p.M) ? X[(m0 + k) * p.K + base_k + r0 + r] : 0.0f;
        }
        for (uint idx = tid; idx < BK * BN; idx += 128) {
            uint k = idx / BN, c = idx % BN;
            Bs[k][c] = (m0 + k < p.M) ? Y[(m0 + k) * p.K + base_k + c0 + c] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 m0m, m1m, b0m, b1m;
            simdgroup_load(m0m, &As[sg_m + 0][kk], BK);
            simdgroup_load(m1m, &As[sg_m + 8][kk], BK);
            simdgroup_load(b0m, &Bs[kk][sg_n + 0], BN);
            simdgroup_load(b1m, &Bs[kk][sg_n + 8], BN);
            simdgroup_multiply_accumulate(a00, m0m, b0m, a00);
            simdgroup_multiply_accumulate(a01, m0m, b1m, a01);
            simdgroup_multiply_accumulate(a10, m1m, b0m, a10);
            simdgroup_multiply_accumulate(a11, m1m, b1m, a11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float Cs[BM][BN];
    simdgroup_store(a00, &Cs[sg_m + 0][sg_n + 0], BN);
    simdgroup_store(a01, &Cs[sg_m + 0][sg_n + 8], BN);
    simdgroup_store(a10, &Cs[sg_m + 8][sg_n + 0], BN);
    simdgroup_store(a11, &Cs[sg_m + 8][sg_n + 8], BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong blk_off = ulong(blk) * 16384ul;
    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN, c = idx % BN;
        ulong dst = blk_off + ulong(r0 + r) * 128ul + ulong(c0 + c);
        H_blk[dst] = p.accum ? (H_blk[dst] + Cs[r][c]) : Cs[r][c];
    }
}
"#;

#[cfg(target_os = "macos")]
#[repr(C)]
struct MtlCtx {
    _opaque: [u8; 0],
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MtlBuf {
    _opaque: [u8; 0],
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MtlBatch {
    _opaque: [u8; 0],
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MtlSlot {
    index: u32,
    buf: *mut MtlBuf,
    bytes: *const c_void,
    len: u32,
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct MmParams {
    m: u32,
    n: u32,
    k: u32,
    _pad0: u32,
    x_off: u64,
    w_off: u64,
    s_off: u64,
    y_off: u64,
}

#[cfg(target_os = "macos")]
impl MmParams {
    #[inline]
    fn simple(m: usize, n: usize, k: usize) -> Self {
        Self {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            _pad0: 0,
            x_off: 0,
            w_off: 0,
            s_off: 0,
            y_off: 0,
        }
    }
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct XtxParams {
    m: u32,
    k: u32,
    accum: u32,
    _pad0: u32,
    x_off: u64,
    h_off: u64,
}

#[cfg(target_os = "macos")]
impl XtxParams {
    #[inline]
    fn simple(m: usize, k: usize, accum: u32) -> Self {
        Self {
            m: m as u32,
            k: k as u32,
            accum,
            _pad0: 0,
            x_off: 0,
            h_off: 0,
        }
    }
}

#[cfg(target_os = "macos")]
extern "C" {
    fn mtl_init(msl_source: *const c_char, err_buf: *mut c_char, err_cap: usize) -> *mut MtlCtx;
    fn mtl_destroy(ctx: *mut MtlCtx);
    fn mtl_buf_alloc(ctx: *mut MtlCtx, bytes: usize) -> *mut MtlBuf;
    fn mtl_buf_ptr(buf: *mut MtlBuf) -> *mut c_void;
    fn mtl_buf_free(buf: *mut MtlBuf);
    fn mtl_dispatch_slots(
        ctx: *mut MtlCtx,
        fn_name: *const c_char,
        slots: *const MtlSlot,
        nslots: u32,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn mtl_batch_begin(ctx: *mut MtlCtx) -> *mut MtlBatch;
    fn mtl_batch_dispatch_slots(
        ctx: *mut MtlCtx,
        batch: *mut MtlBatch,
        fn_name: *const c_char,
        slots: *const MtlSlot,
        nslots: u32,
        gx: u32,
        gy: u32,
        gz: u32,
        tx: u32,
        ty: u32,
        tz: u32,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> i32;
    fn mtl_batch_commit_wait(batch: *mut MtlBatch, err_buf: *mut c_char, err_cap: usize) -> i32;
    fn mtl_batch_abort(batch: *mut MtlBatch);
}

#[cfg(target_os = "macos")]
struct GrowBuf {
    raw: *mut MtlBuf,
    cap: usize,
}

#[cfg(target_os = "macos")]
impl GrowBuf {
    fn new() -> Self {
        Self {
            raw: std::ptr::null_mut(),
            cap: 0,
        }
    }

    fn ensure(&mut self, ctx: *mut MtlCtx, bytes: usize) -> Result<*mut MtlBuf> {
        let need = bytes.max(64);
        if !self.raw.is_null() && self.cap >= need {
            return Ok(self.raw);
        }
        if !self.raw.is_null() {
            unsafe { mtl_buf_free(self.raw) };
            self.raw = std::ptr::null_mut();
            self.cap = 0;
        }
        let alloc = need.next_power_of_two().max(need);
        let raw = unsafe { mtl_buf_alloc(ctx, alloc) };
        if raw.is_null() {
            bail!("NemoMetalOps buffer alloc failed for {alloc} bytes");
        }
        self.raw = raw;
        self.cap = alloc;
        Ok(raw)
    }

    fn slice_mut<T>(&self, len: usize) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(mtl_buf_ptr(self.raw) as *mut T, len) }
    }

    fn slice<T>(&self, len: usize) -> &[T] {
        unsafe { std::slice::from_raw_parts(mtl_buf_ptr(self.raw) as *const T, len) }
    }
}

#[cfg(target_os = "macos")]
impl Drop for GrowBuf {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { mtl_buf_free(self.raw) };
        }
    }
}

#[cfg(target_os = "macos")]
pub struct NemoMetalOps {
    ctx: *mut MtlCtx,
    fn_f32_mm: CString,
    fn_f32_mm64: CString,
    fn_bf16_mm: CString,
    fn_mxfp4_mm: CString,
    fn_xtx: CString,
    fn_xtx_blk128: CString,
    fn_xty_blk128: CString,
    buf_x: GrowBuf,
    buf_w: GrowBuf,
    buf_rhs: GrowBuf,
    rhs_f32_len: usize,
    buf_s: GrowBuf,
    buf_y: GrowBuf,
}

#[cfg(target_os = "macos")]
impl Drop for NemoMetalOps {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe { mtl_destroy(self.ctx) };
        }
    }
}

#[cfg(target_os = "macos")]
impl NemoMetalOps {
    pub fn new() -> Result<Self> {
        let src = CString::new(NEMO_OPS_MSL)?;
        let mut err = [0 as c_char; 2048];
        let ctx = unsafe { mtl_init(src.as_ptr(), err.as_mut_ptr(), err.len()) };
        if ctx.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("NemoMetalOps Metal init failed: {msg}");
        }
        Ok(Self {
            ctx,
            fn_f32_mm: CString::new("nc_f32_mm_t_mma")?,
            fn_f32_mm64: CString::new("nc_f32_mm_t_mma64")?,
            fn_bf16_mm: CString::new("nc_bf16_mm_t_mma")?,
            fn_mxfp4_mm: CString::new("nc_mxfp4_mm_t_mma")?,
            fn_xtx: CString::new("nc_xtx_mma")?,
            fn_xtx_blk128: CString::new("nc_xtx_blk128_mma")?,
            fn_xty_blk128: CString::new("nc_xty_blk128_mma")?,
            buf_x: GrowBuf::new(),
            buf_w: GrowBuf::new(),
            buf_rhs: GrowBuf::new(),
            rhs_f32_len: 0,
            buf_s: GrowBuf::new(),
            buf_y: GrowBuf::new(),
        })
    }

    /// Stage a persistent F32 RHS matrix `W[N, K]` into a dedicated Metal buffer once so repeated
    /// chunked/multi-rate `mm_f32_t_cached_rhs` calls avoid re-copying multi-GB Hessian matrices.
    pub fn load_rhs_f32(&mut self, w: &[f32]) -> Result<()> {
        let _ = self.buf_rhs.ensure(self.ctx, w.len() * 4)?;
        self.buf_rhs.slice_mut::<f32>(w.len()).copy_from_slice(w);
        self.rhs_f32_len = w.len();
        Ok(())
    }

    /// `Y[M, N] = X[M, K] @ W_cached[N, K]^T` using the RHS previously staged by `load_rhs_f32`.
    pub fn mm_f32_t_cached_rhs(&mut self, x: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        if self.buf_rhs.raw.is_null() || self.rhs_f32_len != n * k {
            bail!(
                "mm_f32_t_cached_rhs: cached RHS len {} != n*k ({})",
                self.rhs_f32_len,
                n * k
            );
        }
        let bx = self.buf_x.ensure(self.ctx, x.len() * 4)?;
        self.buf_x.slice_mut::<f32>(x.len()).copy_from_slice(x);
        let bw = self.buf_rhs.raw;
        let by = self.buf_y.ensure(self.ctx, m * n * 4)?;
        let p = MmParams::simple(m, n, k);
        let slots = [
            MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 1, buf: bw, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 2, buf: by, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 3, buf: std::ptr::null_mut(), bytes: (&p as *const MmParams) as *const c_void, len: std::mem::size_of::<MmParams>() as u32 },
        ];
        let use64 = m >= 64 && n >= 64;
        let (fn_ptr, tile, tgx) = if use64 {
            (self.fn_f32_mm64.as_ptr(), 64usize, 256u32)
        } else {
            (self.fn_f32_mm.as_ptr(), 32usize, 128u32)
        };
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            mtl_dispatch_slots(
                self.ctx,
                fn_ptr,
                slots.as_ptr(),
                slots.len() as u32,
                n.div_ceil(tile) as u32,
                m.div_ceil(tile) as u32,
                1,
                tgx,
                1,
                1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("nc_f32_mm_t_mma (cached rhs) failed: {msg}");
        }
        Ok(self.buf_y.slice::<f32>(m * n).to_vec())
    }

    /// `Y[M, N] = X[M, K] @ W[N, K]^T` (F32).
    pub fn mm_f32_t(&mut self, x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let bx = self.buf_x.ensure(self.ctx, x.len() * 4)?;
        self.buf_x.slice_mut::<f32>(x.len()).copy_from_slice(x);
        let bw = self.buf_w.ensure(self.ctx, w.len() * 4)?;
        self.buf_w.slice_mut::<f32>(w.len()).copy_from_slice(w);
        let by = self.buf_y.ensure(self.ctx, m * n * 4)?;
        let p = MmParams::simple(m, n, k);
        let slots = [
            MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 1, buf: bw, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 2, buf: by, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 3, buf: std::ptr::null_mut(), bytes: (&p as *const MmParams) as *const c_void, len: std::mem::size_of::<MmParams>() as u32 },
        ];
        let use64 = m >= 64 && n >= 64;
        let (fn_ptr, tile, tgx) = if use64 {
            (self.fn_f32_mm64.as_ptr(), 64usize, 256u32)
        } else {
            (self.fn_f32_mm.as_ptr(), 32usize, 128u32)
        };
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            mtl_dispatch_slots(
                self.ctx,
                fn_ptr,
                slots.as_ptr(),
                slots.len() as u32,
                n.div_ceil(tile) as u32,
                m.div_ceil(tile) as u32,
                1,
                tgx,
                1,
                1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("nc_f32_mm_t_mma failed: {msg}");
        }
        Ok(self.buf_y.slice::<f32>(m * n).to_vec())
    }

    /// `Y[M, N] = X[M, K] @ W_bf16[N, K]^T` (raw BF16 bytes).
    pub fn mm_bf16_t(&mut self, x: &[f32], w_bf16_bytes: &[u8], m: usize, n: usize, k: usize) -> Result<Vec<f32>> {
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let bx = self.buf_x.ensure(self.ctx, x.len() * 4)?;
        self.buf_x.slice_mut::<f32>(x.len()).copy_from_slice(x);
        let bw = self.buf_w.ensure(self.ctx, w_bf16_bytes.len())?;
        self.buf_w.slice_mut::<u8>(w_bf16_bytes.len()).copy_from_slice(w_bf16_bytes);
        let by = self.buf_y.ensure(self.ctx, m * n * 4)?;
        let p = MmParams::simple(m, n, k);
        let slots = [
            MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 1, buf: bw, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 2, buf: by, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 3, buf: std::ptr::null_mut(), bytes: (&p as *const MmParams) as *const c_void, len: std::mem::size_of::<MmParams>() as u32 },
        ];
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            mtl_dispatch_slots(
                self.ctx,
                self.fn_bf16_mm.as_ptr(),
                slots.as_ptr(),
                slots.len() as u32,
                n.div_ceil(32) as u32,
                m.div_ceil(32) as u32,
                1,
                128,
                1,
                1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("nc_bf16_mm_t_mma failed: {msg}");
        }
        Ok(self.buf_y.slice::<f32>(m * n).to_vec())
    }

    /// `Y[M, N] = X[M, K] @ dequant_interleaved(W_u8[N, K/2], S_u8[N, K/32])^T`.
    pub fn mm_mxfp4_t(
        &mut self,
        x: &[f32],
        w_u8: &[u8],
        s_u8: &[u8],
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<Vec<f32>> {
        if m == 0 || n == 0 {
            return Ok(Vec::new());
        }
        let bx = self.buf_x.ensure(self.ctx, x.len() * 4)?;
        self.buf_x.slice_mut::<f32>(x.len()).copy_from_slice(x);
        let bw = self.buf_w.ensure(self.ctx, w_u8.len())?;
        self.buf_w.slice_mut::<u8>(w_u8.len()).copy_from_slice(w_u8);
        let bs = self.buf_s.ensure(self.ctx, s_u8.len())?;
        self.buf_s.slice_mut::<u8>(s_u8.len()).copy_from_slice(s_u8);
        let by = self.buf_y.ensure(self.ctx, m * n * 4)?;
        let p = MmParams::simple(m, n, k);
        let slots = [
            MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 1, buf: bw, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 2, buf: bs, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 3, buf: by, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 4, buf: std::ptr::null_mut(), bytes: (&p as *const MmParams) as *const c_void, len: std::mem::size_of::<MmParams>() as u32 },
        ];
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            mtl_dispatch_slots(
                self.ctx,
                self.fn_mxfp4_mm.as_ptr(),
                slots.as_ptr(),
                slots.len() as u32,
                n.div_ceil(32) as u32,
                m.div_ceil(32) as u32,
                1,
                128,
                1,
                1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("nc_mxfp4_mm_t_mma failed: {msg}");
        }
        Ok(self.buf_y.slice::<f32>(m * n).to_vec())
    }

    /// Compute `H[K, K] = X[M, K]^T @ X[M, K]` (F32 -> accumulated in caller's F64 buffer).
    pub fn xtx_f32(&mut self, x: &[f32], m: usize, k: usize) -> Result<Vec<f32>> {
        if m == 0 {
            return Ok(vec![0.0f32; k * k]);
        }
        let bx = self.buf_x.ensure(self.ctx, x.len() * 4)?;
        self.buf_x.slice_mut::<f32>(x.len()).copy_from_slice(x);
        let bh = self.buf_y.ensure(self.ctx, k * k * 4)?;
        let p = XtxParams::simple(m, k, 0);
        let slots = [
            MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 1, buf: bh, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 2, buf: std::ptr::null_mut(), bytes: (&p as *const XtxParams) as *const c_void, len: std::mem::size_of::<XtxParams>() as u32 },
        ];
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            mtl_dispatch_slots(
                self.ctx,
                self.fn_xtx.as_ptr(),
                slots.as_ptr(),
                slots.len() as u32,
                k.div_ceil(32) as u32,
                k.div_ceil(32) as u32,
                1,
                128,
                1,
                1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("nc_xtx_mma failed: {msg}");
        }
        Ok(self.buf_y.slice::<f32>(k * k).to_vec())
    }

    /// Compute block-128 diagonal `H_blk[K/128, 128, 128] = block_diag(X[M, K]^T @ X[M, K])`.
    pub fn xtx_blk128_f32(&mut self, x: &[f32], m: usize, k: usize) -> Result<Vec<f32>> {
        if !k.is_multiple_of(128) {
            bail!("xtx_blk128_f32: k={k} not divisible by 128");
        }
        let nblk = k / 128;
        if m == 0 {
            return Ok(vec![0.0f32; nblk * 128 * 128]);
        }
        let bx = self.buf_x.ensure(self.ctx, x.len() * 4)?;
        self.buf_x.slice_mut::<f32>(x.len()).copy_from_slice(x);
        let bh = self.buf_y.ensure(self.ctx, nblk * 128 * 128 * 4)?;
        let p = XtxParams::simple(m, k, 0);
        let slots = [
            MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 1, buf: bh, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 2, buf: std::ptr::null_mut(), bytes: (&p as *const XtxParams) as *const c_void, len: std::mem::size_of::<XtxParams>() as u32 },
        ];
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            mtl_dispatch_slots(
                self.ctx,
                self.fn_xtx_blk128.as_ptr(),
                slots.as_ptr(),
                slots.len() as u32,
                4,
                4,
                nblk as u32,
                128,
                1,
                1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("nc_xtx_blk128_mma failed: {msg}");
        }
        Ok(self.buf_y.slice::<f32>(nblk * 128 * 128).to_vec())
    }

    /// Compute block-128 diagonal cross-Gram `H_blk[K/128, 128, 128] = block_diag(X[M, K]^T @ Y[M, K])`.
    pub fn xty_blk128_f32(&mut self, x: &[f32], y: &[f32], m: usize, k: usize) -> Result<Vec<f32>> {
        if !k.is_multiple_of(128) {
            bail!("xty_blk128_f32: k={k} not divisible by 128");
        }
        if x.len() != m * k || y.len() != m * k {
            bail!(
                "xty_blk128_f32: shape mismatch x={} y={} expected m*k={}",
                x.len(),
                y.len(),
                m * k
            );
        }
        let nblk = k / 128;
        if m == 0 {
            return Ok(vec![0.0f32; nblk * 128 * 128]);
        }
        let bx = self.buf_x.ensure(self.ctx, x.len() * 4)?;
        self.buf_x.slice_mut::<f32>(x.len()).copy_from_slice(x);
        let by_in = self.buf_w.ensure(self.ctx, y.len() * 4)?;
        self.buf_w.slice_mut::<f32>(y.len()).copy_from_slice(y);
        let bh = self.buf_y.ensure(self.ctx, nblk * 128 * 128 * 4)?;
        let p = XtxParams::simple(m, k, 0);
        let slots = [
            MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 1, buf: by_in, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 2, buf: bh, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 3, buf: std::ptr::null_mut(), bytes: (&p as *const XtxParams) as *const c_void, len: std::mem::size_of::<XtxParams>() as u32 },
        ];
        let mut err = [0 as c_char; 512];
        let rc = unsafe {
            mtl_dispatch_slots(
                self.ctx,
                self.fn_xty_blk128.as_ptr(),
                slots.as_ptr(),
                slots.len() as u32,
                4,
                4,
                nblk as u32,
                128,
                1,
                1,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("nc_xty_blk128_mma failed: {msg}");
        }
        Ok(self.buf_y.slice::<f32>(nblk * 128 * 128).to_vec())
    }

    /// T2.3: Batched `mm_mxfp4_t` for a chunk of experts in ONE Metal command buffer.
    pub fn batch_mxfp4_mm_t(
        &mut self,
        items: &[(&[f32], &[u8], &[u8], usize, usize, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut tot_x = 0usize;
        let mut tot_w = 0usize;
        let mut tot_s = 0usize;
        let mut tot_y = 0usize;
        let mut offsets: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(items.len());
        for &(x, w, s, m, n, _k) in items {
            offsets.push((tot_x, tot_w, tot_s, tot_y));
            if m > 0 && n > 0 {
                tot_x += x.len();
                tot_w += w.len();
                tot_s += s.len();
                tot_y += m * n;
            }
        }
        if tot_y == 0 {
            return Ok(vec![Vec::new(); items.len()]);
        }
        let bx = self.buf_x.ensure(self.ctx, tot_x * 4)?;
        let bw = self.buf_w.ensure(self.ctx, tot_w)?;
        let bs = self.buf_s.ensure(self.ctx, tot_s)?;
        let by = self.buf_y.ensure(self.ctx, tot_y * 4)?;
        let x_dst = self.buf_x.slice_mut::<f32>(tot_x);
        let w_dst = self.buf_w.slice_mut::<u8>(tot_w);
        let s_dst = self.buf_s.slice_mut::<u8>(tot_s);
        for (&(x, w, s, m, n, _k), &(ox, ow, os, _oy)) in items.iter().zip(offsets.iter()) {
            if m > 0 && n > 0 {
                x_dst[ox..ox + x.len()].copy_from_slice(x);
                w_dst[ow..ow + w.len()].copy_from_slice(w);
                s_dst[os..os + s.len()].copy_from_slice(s);
            }
        }
        let mut err = [0 as c_char; 512];
        let batch = unsafe { mtl_batch_begin(self.ctx) };
        if batch.is_null() {
            bail!("batch_mxfp4_mm_t mtl_batch_begin failed");
        }
        for (&(_x, _w, _s, m, n, k), &(ox, ow, os, oy)) in items.iter().zip(offsets.iter()) {
            if m == 0 || n == 0 {
                continue;
            }
            let p = MmParams {
                m: m as u32,
                n: n as u32,
                k: k as u32,
                _pad0: 0,
                x_off: ox as u64,
                w_off: ow as u64,
                s_off: os as u64,
                y_off: oy as u64,
            };
            let slots = [
                MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 1, buf: bw, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 2, buf: bs, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 3, buf: by, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 4, buf: std::ptr::null_mut(), bytes: (&p as *const MmParams) as *const c_void, len: std::mem::size_of::<MmParams>() as u32 },
            ];
            let rc = unsafe {
                mtl_batch_dispatch_slots(
                    self.ctx,
                    batch,
                    self.fn_mxfp4_mm.as_ptr(),
                    slots.as_ptr(),
                    slots.len() as u32,
                    n.div_ceil(32) as u32,
                    m.div_ceil(32) as u32,
                    1,
                    128,
                    1,
                    1,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if rc != 0 {
                unsafe { mtl_batch_abort(batch) };
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
                bail!("batch_mxfp4_mm_t dispatch failed: {msg}");
            }
        }
        let rc = unsafe { mtl_batch_commit_wait(batch, err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("batch_mxfp4_mm_t commit failed: {msg}");
        }
        let y_src = self.buf_y.slice::<f32>(tot_y);
        let mut out = Vec::with_capacity(items.len());
        for (&(_, _, _, m, n, _), &(_, _, _, oy)) in items.iter().zip(offsets.iter()) {
            if m == 0 || n == 0 {
                out.push(Vec::new());
            } else {
                out.push(y_src[oy..oy + m * n].to_vec());
            }
        }
        Ok(out)
    }

    /// T2.3: Batched `xtx_f32` for a chunk of experts in ONE Metal command buffer.
    pub fn batch_xtx_f32(&mut self, items: &[(&[f32], usize, usize)]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut tot_x = 0usize;
        let mut tot_h = 0usize;
        let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(items.len());
        for &(x, m, k) in items {
            offsets.push((tot_x, tot_h));
            if m > 0 && k > 0 {
                tot_x += x.len();
                tot_h += k * k;
            }
        }
        if tot_h == 0 {
            return Ok(items.iter().map(|&(_, _, k)| vec![0.0f32; k * k]).collect());
        }
        let bx = self.buf_x.ensure(self.ctx, tot_x * 4)?;
        let bh = self.buf_y.ensure(self.ctx, tot_h * 4)?;
        let x_dst = self.buf_x.slice_mut::<f32>(tot_x);
        for (&(x, m, k), &(ox, _oh)) in items.iter().zip(offsets.iter()) {
            if m > 0 && k > 0 {
                x_dst[ox..ox + x.len()].copy_from_slice(x);
            }
        }
        let mut err = [0 as c_char; 512];
        let batch = unsafe { mtl_batch_begin(self.ctx) };
        if batch.is_null() {
            bail!("batch_xtx_f32 mtl_batch_begin failed");
        }
        for (&(_x, m, k), &(ox, oh)) in items.iter().zip(offsets.iter()) {
            if m == 0 || k == 0 {
                continue;
            }
            let p = XtxParams {
                m: m as u32,
                k: k as u32,
                accum: 0,
                _pad0: 0,
                x_off: ox as u64,
                h_off: oh as u64,
            };
            let slots = [
                MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 1, buf: bh, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 2, buf: std::ptr::null_mut(), bytes: (&p as *const XtxParams) as *const c_void, len: std::mem::size_of::<XtxParams>() as u32 },
            ];
            let rc = unsafe {
                mtl_batch_dispatch_slots(
                    self.ctx,
                    batch,
                    self.fn_xtx.as_ptr(),
                    slots.as_ptr(),
                    slots.len() as u32,
                    k.div_ceil(32) as u32,
                    k.div_ceil(32) as u32,
                    1,
                    128,
                    1,
                    1,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if rc != 0 {
                unsafe { mtl_batch_abort(batch) };
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
                bail!("batch_xtx_f32 dispatch failed: {msg}");
            }
        }
        let rc = unsafe { mtl_batch_commit_wait(batch, err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("batch_xtx_f32 commit failed: {msg}");
        }
        let h_src = self.buf_y.slice::<f32>(tot_h);
        let mut out = Vec::with_capacity(items.len());
        for (&(_, m, k), &(_, oh)) in items.iter().zip(offsets.iter()) {
            if m == 0 || k == 0 {
                out.push(vec![0.0f32; k * k]);
            } else {
                out.push(h_src[oh..oh + k * k].to_vec());
            }
        }
        Ok(out)
    }

    /// T2.3: Batched `xtx_blk128_f32` for a chunk of experts in ONE Metal command buffer.
    pub fn batch_xtx_blk128_f32(&mut self, items: &[(&[f32], usize, usize)]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        let mut tot_x = 0usize;
        let mut tot_h = 0usize;
        let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(items.len());
        for &(x, m, k) in items {
            if !k.is_multiple_of(128) {
                bail!("batch_xtx_blk128_f32: k={k} not divisible by 128");
            }
            offsets.push((tot_x, tot_h));
            if m > 0 && k > 0 {
                tot_x += x.len();
                tot_h += (k / 128) * 16384;
            }
        }
        if tot_h == 0 {
            return Ok(items.iter().map(|&(_, _, k)| vec![0.0f32; (k / 128) * 16384]).collect());
        }
        let bx = self.buf_x.ensure(self.ctx, tot_x * 4)?;
        let bh = self.buf_y.ensure(self.ctx, tot_h * 4)?;
        let x_dst = self.buf_x.slice_mut::<f32>(tot_x);
        for (&(x, m, k), &(ox, _oh)) in items.iter().zip(offsets.iter()) {
            if m > 0 && k > 0 {
                x_dst[ox..ox + x.len()].copy_from_slice(x);
            }
        }
        let mut err = [0 as c_char; 512];
        let batch = unsafe { mtl_batch_begin(self.ctx) };
        if batch.is_null() {
            bail!("batch_xtx_blk128_f32 mtl_batch_begin failed");
        }
        for (&(_x, m, k), &(ox, oh)) in items.iter().zip(offsets.iter()) {
            if m == 0 || k == 0 {
                continue;
            }
            let nblk = k / 128;
            let p = XtxParams {
                m: m as u32,
                k: k as u32,
                accum: 0,
                _pad0: 0,
                x_off: ox as u64,
                h_off: oh as u64,
            };
            let slots = [
                MtlSlot { index: 0, buf: bx, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 1, buf: bh, bytes: std::ptr::null(), len: 0 },
                MtlSlot { index: 2, buf: std::ptr::null_mut(), bytes: (&p as *const XtxParams) as *const c_void, len: std::mem::size_of::<XtxParams>() as u32 },
            ];
            let rc = unsafe {
                mtl_batch_dispatch_slots(
                    self.ctx,
                    batch,
                    self.fn_xtx_blk128.as_ptr(),
                    slots.as_ptr(),
                    slots.len() as u32,
                    4,
                    4,
                    nblk as u32,
                    128,
                    1,
                    1,
                    err.as_mut_ptr(),
                    err.len(),
                )
            };
            if rc != 0 {
                unsafe { mtl_batch_abort(batch) };
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
                bail!("batch_xtx_blk128_f32 dispatch failed: {msg}");
            }
        }
        let rc = unsafe { mtl_batch_commit_wait(batch, err.as_mut_ptr(), err.len()) };
        if rc != 0 {
            let msg = unsafe { CStr::from_ptr(err.as_ptr()) }.to_string_lossy();
            bail!("batch_xtx_blk128_f32 commit failed: {msg}");
        }
        let h_src = self.buf_y.slice::<f32>(tot_h);
        let mut out = Vec::with_capacity(items.len());
        for (&(_, m, k), &(_, oh)) in items.iter().zip(offsets.iter()) {
            let nblk = k / 128;
            if m == 0 || k == 0 {
                out.push(vec![0.0f32; nblk * 16384]);
            } else {
                out.push(h_src[oh..oh + nblk * 16384].to_vec());
            }
        }
        Ok(out)
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use crate::nemochonk::load::{dequant_mxfp4_matrix, Mxfp4Order};

    #[test]
    fn metal_ops_mxfp4_gemm_and_xtx_match_cpu_reference() {
        let mut ops = NemoMetalOps::new().unwrap();
        let (m, n, k) = (37usize, 48usize, 128usize);
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 19 % 31) as f32 - 15.0) * 0.03).collect();
        let w_u8: Vec<u8> = (0..n * (k / 2)).map(|i| ((i * 73 + 11) & 0xFF) as u8).collect();
        let s_u8: Vec<u8> = (0..n * (k / 32)).map(|i| 120u8 + (i % 12) as u8).collect();
        let w_f32 = dequant_mxfp4_matrix(&w_u8, &s_u8, n, k, Mxfp4Order::InterleavedLoHi).unwrap();

        let y_gpu = ops.mm_mxfp4_t(&x, &w_u8, &s_u8, m, n, k).unwrap();
        let y_f32 = ops.mm_f32_t(&x, &w_f32, m, n, k).unwrap();
        for i in 0..m * n {
            let mut ref_v = 0.0f32;
            let r = i / n;
            let c = i % n;
            for j in 0..k {
                ref_v += x[r * k + j] * w_f32[c * k + j];
            }
            assert!((y_gpu[i] - ref_v).abs() < 1e-3, "mxfp4 mismatch at {i}: {} vs {ref_v}", y_gpu[i]);
            assert!((y_f32[i] - ref_v).abs() < 1e-3, "f32 mismatch at {i}: {} vs {ref_v}", y_f32[i]);
        }

        let h_full = ops.xtx_f32(&x, m, k).unwrap();
        let h_blk = ops.xtx_blk128_f32(&x, m, k).unwrap();
        for r in 0..k {
            for c in 0..k {
                let mut s = 0.0f32;
                for t in 0..m {
                    s += x[t * k + r] * x[t * k + c];
                }
                assert!((h_full[r * k + c] - s).abs() < 1e-3);
                assert!((h_blk[r * 128 + c] - s).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn t1_4_xty_blk128_and_cached_rhs_match_cpu_f64_reference() {
        let mut ops = NemoMetalOps::new().unwrap();
        let (m, k) = (67usize, 384usize); // 3 independent 128-col blocks
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 29 + 7) % 53) as f32 - 26.0) * 0.015)
            .collect();
        let y: Vec<f32> = (0..m * k)
            .map(|i| (((i * 41 + 13) % 47) as f32 - 23.0) * 0.017)
            .collect();
        let gpu = ops.xty_blk128_f32(&x, &y, m, k).unwrap();
        assert_eq!(gpu.len(), (k / 128) * 128 * 128);
        let mut max_err = 0.0f64;
        for blk in 0..(k / 128) {
            let base = blk * 128;
            for r in 0..128 {
                for c in 0..128 {
                    let mut ref_v = 0.0f64;
                    for t in 0..m {
                        ref_v += (x[t * k + base + r] as f64) * (y[t * k + base + c] as f64);
                    }
                    let g = gpu[blk * 16384 + r * 128 + c] as f64;
                    max_err = max_err.max((g - ref_v).abs());
                }
            }
        }
        assert!(
            max_err < 1e-5,
            "nc_xty_blk128_mma max abs diff vs CPU f64 = {max_err:.3e} >= 1e-5"
        );

        // Verify persistent cached RHS matches standard mm_f32_t bit-for-bit!
        let (n_rhs, k_rhs, m_lhs) = (64usize, 128usize, 48usize);
        let lhs: Vec<f32> = (0..m_lhs * k_rhs).map(|i| ((i * 17 % 29) as f32 - 14.0) * 0.02).collect();
        let rhs: Vec<f32> = (0..n_rhs * k_rhs).map(|i| ((i * 23 % 37) as f32 - 18.0) * 0.02).collect();
        let y_direct = ops.mm_f32_t(&lhs, &rhs, m_lhs, n_rhs, k_rhs).unwrap();
        ops.load_rhs_f32(&rhs).unwrap();
        let y_cached = ops.mm_f32_t_cached_rhs(&lhs, m_lhs, n_rhs, k_rhs).unwrap();
        assert_eq!(y_direct, y_cached, "mm_f32_t_cached_rhs must match mm_f32_t bit-for-bit");

        // Microbenchmark nc_xty_blk128_mma vs scalar CPU f64 reference (Nano expert scale: m=400, k=2048 = 16 blocks)
        let (bm, bk) = (400usize, 2048usize);
        let bx: Vec<f32> = (0..bm * bk)
            .map(|i| if (i * 13) % 5 == 0 { (((i * 19) % 31) as f32 - 15.0) * 0.02 } else { 0.0 })
            .collect();
        let by: Vec<f32> = (0..bm * bk)
            .map(|i| if (i * 17) % 5 == 0 { (((i * 23) % 29) as f32 - 14.0) * 0.02 } else { 0.0 })
            .collect();
        let _warm = ops.xty_blk128_f32(&bx, &by, bm, bk).unwrap();
        let t_gpu = std::time::Instant::now();
        let _g = ops.xty_blk128_f32(&bx, &by, bm, bk).unwrap();
        let dt_gpu = t_gpu.elapsed().as_secs_f64();

        let t_cpu = std::time::Instant::now();
        let nblk = bk / 128;
        let mut cpu_out = vec![0.0f64; nblk * 16384];
        for blk in 0..nblk {
            let c0 = blk * 128;
            let dst = &mut cpu_out[blk * 16384..(blk + 1) * 16384];
            for i in 0..bm {
                let rx = &bx[i * bk + c0..i * bk + c0 + 128];
                let ry = &by[i * bk + c0..i * bk + c0 + 128];
                for p in 0..128 {
                    let xp = rx[p] as f64;
                    if xp == 0.0 {
                        continue;
                    }
                    let row = &mut dst[p * 128..(p + 1) * 128];
                    for q in 0..128 {
                        row[q] += xp * (ry[q] as f64);
                    }
                }
            }
        }
        let dt_cpu = t_cpu.elapsed().as_secs_f64();
        let _ = cpu_out[0];
        eprintln!(
            "  [BENCH nc_xty_blk128_mma] m={bm} k={bk} ({nblk} blk128): cpu_f64={:.2}ms vs metal_mma={:.2}ms -> {:.1}x speedup (max_err={max_err:.2e})",
            dt_cpu * 1e3,
            dt_gpu * 1e3,
            dt_cpu / dt_gpu.max(1e-9)
        );
    }

    #[test]
    fn t2_4_mma64_and_symmetric_xtx_parity_and_bench() {
        let mut ops = NemoMetalOps::new().unwrap();
        // Odd non-multiple-of-64 dimensions to test both interior direct-store and tail union-Cs paths!
        let (m, n, k) = (133usize, 141usize, 160usize);
        let x: Vec<f32> = (0..m * k).map(|i| (((i * 19) % 37) as f32 - 18.0) * 0.02).collect();
        let w: Vec<f32> = (0..n * k).map(|i| (((i * 23) % 41) as f32 - 20.0) * 0.02).collect();
        let y_gpu = ops.mm_f32_t(&x, &w, m, n, k).unwrap();
        let mut max_mm_err = 0.0f64;
        for r in 0..m {
            for c in 0..n {
                let mut ref_v = 0.0f64;
                for kk in 0..k {
                    ref_v += (x[r * k + kk] as f64) * (w[c * k + kk] as f64);
                }
                max_mm_err = max_mm_err.max((y_gpu[r * n + c] as f64 - ref_v).abs());
            }
        }
        assert!(max_mm_err < 1e-5, "nc_f32_mm_t_mma64 max_err={max_mm_err:.3e}");

        // Symmetric nc_xtx_mma parity + bit-exact symmetry on non-multiple-of-32 K!
        let (xm, xk) = (96usize, 133usize);
        let xx: Vec<f32> = (0..xm * xk).map(|i| (((i * 13) % 31) as f32 - 15.0) * 0.02).collect();
        let h_gpu = ops.xtx_f32(&xx, xm, xk).unwrap();
        let mut max_xtx_err = 0.0f64;
        for r in 0..xk {
            for c in 0..xk {
                assert_eq!(h_gpu[r * xk + c], h_gpu[c * xk + r], "xtx not bit-exact symmetric at ({r},{c})");
                let mut ref_v = 0.0f64;
                for t in 0..xm {
                    ref_v += (xx[t * xk + r] as f64) * (xx[t * xk + c] as f64);
                }
                max_xtx_err = max_xtx_err.max((h_gpu[r * xk + c] as f64 - ref_v).abs());
            }
        }
        assert!(max_xtx_err < 1e-5, "symmetric nc_xtx_mma max_err={max_xtx_err:.3e}");

        // Microbenchmark 2048x2048x2048 f32 GEMM: mma64 vs mma32 (+4-padded) & 2048x2048 symmetric XtX!
        let (bm, bn, bk) = (2048usize, 2048usize, 2048usize);
        let bx = vec![0.01f32; bm * bk];
        let bw = vec![0.01f32; bn * bk];
        ops.load_rhs_f32(&bw).unwrap();
        let _w = ops.mm_f32_t_cached_rhs(&bx, bm, bn, bk).unwrap();
        let t0 = std::time::Instant::now();
        let _y = ops.mm_f32_t_cached_rhs(&bx, bm, bn, bk).unwrap();
        let dt_mm64 = t0.elapsed().as_secs_f64();

        // Direct GPU-only timing comparison: mma32 vs mma64 on already-staged buf_x & buf_rhs!
        let bx_ptr = ops.buf_x.raw;
        let bw_ptr = ops.buf_rhs.raw;
        let by_ptr = ops.buf_y.raw;
        let p = MmParams::simple(bm, bn, bk);
        let slots = [
            MtlSlot { index: 0, buf: bx_ptr, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 1, buf: bw_ptr, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 2, buf: by_ptr, bytes: std::ptr::null(), len: 0 },
            MtlSlot { index: 3, buf: std::ptr::null_mut(), bytes: (&p as *const MmParams) as *const c_void, len: std::mem::size_of::<MmParams>() as u32 },
        ];
        let mut err = [0 as c_char; 512];
        let t_g32 = std::time::Instant::now();
        for _ in 0..5 {
            assert_eq!(unsafe {
                mtl_dispatch_slots(ops.ctx, ops.fn_f32_mm.as_ptr(), slots.as_ptr(), 4, (bn / 32) as u32, (bm / 32) as u32, 1, 128, 1, 1, err.as_mut_ptr(), err.len())
            }, 0);
        }
        let dt_g32 = t_g32.elapsed().as_secs_f64() / 5.0;
        let t_g64 = std::time::Instant::now();
        for _ in 0..5 {
            assert_eq!(unsafe {
                mtl_dispatch_slots(ops.ctx, ops.fn_f32_mm64.as_ptr(), slots.as_ptr(), 4, (bn / 64) as u32, (bm / 64) as u32, 1, 256, 1, 1, err.as_mut_ptr(), err.len())
            }, 0);
        }
        let dt_g64 = t_g64.elapsed().as_secs_f64() / 5.0;
        let flops = 2.0 * bm as f64 * bn as f64 * bk as f64;

        let (xm2, xk2) = (2048usize, 2048usize);
        let x2 = vec![0.01f32; xm2 * xk2];
        let _h0 = ops.xtx_f32(&x2, xm2, xk2).unwrap();
        let t1 = std::time::Instant::now();
        let _h1 = ops.xtx_f32(&x2, xm2, xk2).unwrap();
        let dt_xtx = t1.elapsed().as_secs_f64();
        eprintln!(
            "  [BENCH T2.4] 2048^3 GPU-only: mma32={:.2}ms ({:.0} GF/s) vs mma64={:.2}ms ({:.0} GF/s, {:.2}x) | end2end={:.2}ms | sym_xtx={:.2}ms",
            dt_g32 * 1e3,
            flops / dt_g32 / 1e9,
            dt_g64 * 1e3,
            flops / dt_g64 / 1e9,
            dt_g32 / dt_g64.max(1e-9),
            dt_mm64 * 1e3,
            dt_xtx * 1e3
        );
    }

    #[test]
    fn t2_3_batched_mxfp4_and_xtx_match_single_calls_bit_exact() {
        let mut ops = NemoMetalOps::new().unwrap();
        let x0: Vec<f32> = (0..37 * 128).map(|i| ((i * 19 % 31) as f32 - 15.0) * 0.03).collect();
        let w0: Vec<u8> = (0..48 * 64).map(|i| ((i * 73 + 11) & 0xFF) as u8).collect();
        let s0: Vec<u8> = (0..48 * 4).map(|i| 120u8 + (i % 12) as u8).collect();

        let x1: Vec<f32> = (0..53 * 256).map(|i| ((i * 23 % 37) as f32 - 18.0) * 0.02).collect();
        let w1: Vec<u8> = (0..64 * 128).map(|i| ((i * 41 + 7) & 0xFF) as u8).collect();
        let s1: Vec<u8> = (0..64 * 8).map(|i| 118u8 + (i % 15) as u8).collect();

        let y0_ref = ops.mm_mxfp4_t(&x0, &w0, &s0, 37, 48, 128).unwrap();
        let y1_ref = ops.mm_mxfp4_t(&x1, &w1, &s1, 53, 64, 256).unwrap();
        let y_bat = ops
            .batch_mxfp4_mm_t(&[
                (&x0, &w0, &s0, 37, 48, 128),
                (&[], &w0, &s0, 0, 48, 128),
                (&x1, &w1, &s1, 53, 64, 256),
            ])
            .unwrap();
        assert_eq!(y_bat[0], y0_ref, "batch_mxfp4_mm_t[0] must be bit-exact vs single");
        assert!(y_bat[1].is_empty());
        assert_eq!(y_bat[2], y1_ref, "batch_mxfp4_mm_t[2] must be bit-exact vs single");

        let h0_ref = ops.xtx_f32(&x0, 37, 128).unwrap();
        let h1_ref = ops.xtx_f32(&x1, 53, 256).unwrap();
        let h_bat = ops.batch_xtx_f32(&[(&x0, 37, 128), (&x1, 53, 256)]).unwrap();
        assert_eq!(h_bat[0], h0_ref, "batch_xtx_f32[0] must be bit-exact vs single");
        assert_eq!(h_bat[1], h1_ref, "batch_xtx_f32[1] must be bit-exact vs single");

        let b0_ref = ops.xtx_blk128_f32(&x0, 37, 128).unwrap();
        let b1_ref = ops.xtx_blk128_f32(&x1, 53, 256).unwrap();
        let b_bat = ops.batch_xtx_blk128_f32(&[(&x0, 37, 128), (&x1, 53, 256)]).unwrap();
        assert_eq!(b_bat[0], b0_ref, "batch_xtx_blk128_f32[0] must be bit-exact vs single");
        assert_eq!(b_bat[1], b1_ref, "batch_xtx_blk128_f32[1] must be bit-exact vs single");
        // Verify symmetric upper-tri mirror on blk128
        for blk in 0..2 {
            for r in 0..128 {
                for c in 0..128 {
                    assert_eq!(
                        b1_ref[blk * 16384 + r * 128 + c],
                        b1_ref[blk * 16384 + c * 128 + r],
                        "xtx_blk128 not bit-exact symmetric"
                    );
                }
            }
        }
    }
}
