// SPDX-License-Identifier: Apache-2.0

// E3's L3 (attn_tile.comp, attn_tile_bwd.comp): the tiles' shape, defined once. mm-style: a workgroup owns 64 rows of one head
// and walks the other side in tiles of 64; lane (lr, lc) = (l >> 4, l & 15) holds a 4 x 4 register block of the 64 x 64 scores,
// rows lr + 16 a and columns lc + 16 b (a, b < 4). A dot over the head is a matmul over D taken in chunks of DC (8 or 16) through
// shared [DC][64] (row contiguous), each element summed d ascending, one FMA a d (so the stats' delta and the backward's dp,
// both summed d ascending, are the same sum where o = v). A lane's 8 output columns of a row are the vec4 lc and lc + 16 (a head
// of up to 128). The 16 lanes of a row are one 16-lane cluster of a subgroup: their row max and sum meet by shuffle (xor 1, 2,
// 4, 8; a fixed tree). Push: H T D mode (u32), scale (f32).
#extension GL_KHR_shader_subgroup_shuffle : require
layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;
layout(push_constant) uniform P { uint H; uint T; uint D; uint mode; float scale; } p;

layout(constant_id = 0) const uint MAXD = 128u;   // the widest head: vk::devtape attn_maxd
const uint LD4 = MAXD / 4u + 1u;
const uint BR = 64u;   // a block's rows (and the tile's)
layout(constant_id = 1) const uint DC = 8u;   // the head's chunk in a dot: 16 where shared holds it (vk::devtape attn_dc)
const uint RC = 16u;   // rows of a [RC, D] chunk read by the output update
const float NEG = -1.0 / 0.0;

uint d4n() { return (p.D + 3u) / 4u; }

float row_max16(float x) {
    x = max(x, subgroupShuffleXor(x, 1u));
    x = max(x, subgroupShuffleXor(x, 2u));
    x = max(x, subgroupShuffleXor(x, 4u));
    return max(x, subgroupShuffleXor(x, 8u));
}

float row_sum16(float x) {
    x += subgroupShuffleXor(x, 1u);
    x += subgroupShuffleXor(x, 2u);
    x += subgroupShuffleXor(x, 4u);
    return x + subgroupShuffleXor(x, 8u);
}

// chunk [DC][64] of rows row0.. of a [T, D] slab at element `base`, head columns d0..d0+7 (zero past T or D): 2 elements a lane
#define LOAD_CHUNK(DST, SRC, row0, d0, base) { \
    for (uint e_ = gl_LocalInvocationID.x; e_ < DC * BR; e_ += 256u) { \
        const uint r_ = e_ / DC, dd_ = e_ % DC; \
        const bool in_ = (row0) + r_ < p.T && (d0) + dd_ < p.D; \
        DST[dd_ * BR + r_] = in_ ? SRC[(base) + ((row0) + r_) * p.D + (d0) + dd_] : 0.0; \
    } }

// RC rows from row0 of a [T, D] slab into vec4 rows [RC][LD4] (zero past T or D): lane (rr, li) = (l >> 4, l & 15)
#define LOAD_RC(DST, SRC, row0, base) { \
    const uint rr_ = gl_LocalInvocationID.x >> 4, li_ = gl_LocalInvocationID.x & 15u; \
    const bool rin_ = (row0) + rr_ < p.T; \
    for (uint d4_ = li_; d4_ < d4n(); d4_ += 16u) { \
        vec4 v_ = vec4(0.0); \
        if (rin_) { \
            const uint at_ = (base) + ((row0) + rr_) * p.D + 4u * d4_; \
            for (uint k_ = 0u; k_ < 4u; ++k_) if (4u * d4_ + k_ < p.D) v_[k_] = SRC[at_ + k_]; \
        } \
        DST[rr_ * LD4 + d4_] = v_; \
    } }

// a lane's one output vec4 (column `col`) of a row, written to a [T, D] slab at the row's element `at` (dims past D skipped)
#define STORE4(DST, at, col, a) { \
    for (uint k_ = 0u; k_ < 4u; ++k_) if (4u * (col) + k_ < p.D) DST[(at) + 4u * (col) + k_] = a[k_]; }
