// SPDX-License-Identifier: Apache-2.0

// Its attention, shared by our forward and backward kernels (f32 throughout).
//
//   out = softmax([q k^T * s + bias + mask , sink])[:, :-1] @ v        (the Python reference)
//
// q, out, dout [H, T, D] · k, v [KVH, T, D] · table [H, T, E] (bias(h, i, j) = table[h, i, i-j] for 0 <= i-j < E, else 0)
// · sinks, lse, delta, dsinks [H, T]. A query row i sees keys j with 0 <= i - j and, on a sliding layer, i - j < window.
// One workgroup of WG threads holds one row; keys (or queries) are walked in tiles of WG, one per thread.

#define WG 64
// MAXD: the head dim rounded up to WG, set per pipeline (spec constant 0); its widest head (2304) fits the default
layout(constant_id = 0) const uint MAXD = 4096;
const uint PER = MAXD / WG;  // the output dims each thread owns

layout(local_size_x = WG, local_size_y = 1, local_size_z = 1) in;

layout(push_constant) uniform P {
    uint T;        // sequence length
    uint D;        // head dim
    uint H;        // query heads
    uint KVH;      // KV heads
    uint E;        // relative extent
    uint window;   // 0: full (causal); else the sliding window
    uint q0;       // the block's first query row
    uint qn;       // the block's rows
    uint k0;       // the block's first key (the key half's dispatch starts there)
    float scale;
} p;

uint kv_head(uint h) { return h / (p.H / p.KVH); }
uint first_key(uint i) { return (p.window == 0u || i + 1u < p.window) ? 0u : i + 1u - p.window; }
