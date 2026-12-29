// SPDX-License-Identifier: Apache-2.0

// E3's L3 on L4 (attn_cm.comp, attn_cm_bwd.comp): Nano's attention by tiles with its two matmul kinds on bf16 cooperative
// matrices (16 x 16 x 16, f32 accumulate) and every softmax, lse and ds in f32. Defined once here.
// A workgroup is 4 subgroups (local size 4 SG, SG the device's subgroup); subgroup g owns rows 16 g .. 16 g + 15 of the block's 64
// and works its own strip of every shared tile, so a strip needs only the subgroup's own barrier. The other side streams in
// tiles of 32 rows. The head pads to a multiple of 16 with zeros (an exact +0 in every sum). A lane's f32 work in its strip:
// row sl / LPR, columns (sl % LPR) KPL .. + KPL, LPR = SG / 16 lanes a row, KPL = 32 / LPR; the row's lanes meet by shuffle.
#extension GL_EXT_control_flow_attributes : enable
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_bfloat16 : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_cooperative_matrix : require
layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform P { uint H; uint T; uint D; uint mode; float scale; } p;

const uint BR = 64u;       // the owned block's rows
const uint BT = 32u;       // the streamed tile's rows
const uint MAXD = 128u;
const uint LDB = MAXD + 8u;   // a bf16 row of the head, padded
const uint LDF = BT + 4u;     // an f32 strip row of BT scores
const uint LDP = BT + 8u;     // a bf16 strip row of BT probabilities
const float NEG = -1.0 / 0.0;

#define CM_A coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define CM_B coopmat<bfloat16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
#define CM_C coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>

uint nk16() { return (p.D + 15u) / 16u; }

// NR rows from row0 of a [T, D] f32 slab at element `base` into bf16 rows [NR][LDB], zero past T and past D up to 16 nk16
#define LOAD_BF(DST, SRC, row0, base, NR) { \
    const uint wd_ = 16u * nk16(); \
    for (uint e_ = gl_LocalInvocationID.x; e_ < (NR) * wd_; e_ += gl_WorkGroupSize.x) { \
        const uint r_ = e_ / wd_, d_ = e_ % wd_; \
        const bool in_ = (row0) + r_ < p.T && d_ < p.D; \
        DST[r_ * LDB + d_] = bfloat16_t(in_ ? SRC[(base) + ((row0) + r_) * p.D + d_] : 0.0); \
    } }

void strip_barrier() {
    subgroupMemoryBarrierShared();
    subgroupBarrier();
}

float row_max(float x, uint lpr) {
    for (uint s = 1u; s < lpr; s <<= 1) x = max(x, subgroupShuffleXor(x, s));
    return x;
}

float row_sum(float x, uint lpr) {
    for (uint s = 1u; s < lpr; s <<= 1) x += subgroupShuffleXor(x, s);
    return x;
}

// the subgroup's NM accumulators (16 x 16 each, columns 16 c) out through its f32 strip of `sf` and into a [T, D] slab: rows
// 16 g + r < T, head columns col0 + .. < D
#define STORE_CM(DST, ACC, NM, col0, row0, base) { \
    for (uint c_ = 0u; c_ < (NM); ++c_) coopMatStore(ACC[c_], sf, (16u * g) * LDF + 16u * c_, LDF, gl_CooperativeMatrixLayoutRowMajor); \
    strip_barrier(); \
    for (uint e_ = sl; e_ < 16u * 16u * (NM); e_ += gl_SubgroupSize) { \
        const uint r_ = e_ / (16u * (NM)), c2_ = e_ % (16u * (NM)); \
        const uint row_ = (row0) + 16u * g + r_, d_ = (col0) + c2_; \
        if (row_ < p.T && d_ < p.D) DST[(base) + row_ * p.D + d_] = sf[(16u * g + r_) * LDF + c2_]; \
    } \
    strip_barrier(); }
