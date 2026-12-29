// SPDX-License-Identifier: Apache-2.0

// The one place the sink gate is defined for the kernels, included by every kernel that writes its attention's output.
//
// A row's output log-magnitude ln R (R = max over d of |out_d|, computed in log space so nothing flushes on the way: the
// row's largest key score and its values' size both enter it) under SINK_LN_FLOOR = ln(f32 smallest normal / the flush
// share 1e-3) is a row the device would flush where the CPU holds it: it is counted, never read as its output, and
// vk::attn refuses the forward by name (SinkSubnormal). The library carries the same number and the same rule
// (inkling2::attn::SINK_LN_FLOOR, sink_refuses), held equal by a test. A row whose output is exactly zero passes.
// A row whose f32 sum (or output) is not finite, its log-magnitude past SINK_LN_CEIL = ln(f32's largest), is one whose
// sum overflowed on its way (+3e38 + 3e38 is inf, and - 3e38 leaves it inf): counted apart, refused by name
// (SinkOverflow), read before the floor on every side (the library's gated_forward, both device forwards).
const float SINK_LN_FLOOR = -80.42879;
const float SINK_LN_CEIL = 88.72284;

// not finite, read from the float's bits: a compiler free to assume finite math (Metal's fast math under MoltenVK) may
// fold isinf and isnan to false, never an integer test of the exponent
bool not_finite(float x) {
    return (floatBitsToUint(x) & 0x7f800000u) == 0x7f800000u;
}

bool sink_under_floor(float ln_mag) {
    return ln_mag != -1.0 / 0.0 && ln_mag < SINK_LN_FLOOR;
}

bool sink_overflows(float ln_mag) {
    return not_finite(ln_mag) && ln_mag != -1.0 / 0.0 || ln_mag > SINK_LN_CEIL;
}

bool sink_refuses(float ln_mag) {
    return sink_under_floor(ln_mag) || sink_overflows(ln_mag);
}

// Its sink joins a row once: out = acc / (l + e^r). With the sink above its keys (r > 0) the scale e^-r is taken as
// e^(-r/2) twice around acc, so nothing on the way is a subnormal (e^-r alone is one past a gap of 87.34, and a device
// that flushes writes 0 where the true value is normal); (acc w) w is normal whenever the true result is. The library's
// inkling2::attn::sink_join, the same form. Here the second w is applied as mantissa times ldexp of its exponent: a
// compiler free to reassociate (Metal's fast math under MoltenVK) folds (acc w) w into acc (w w), w w = e^-r, the very
// subnormal this form refuses, and hoists it out of a row's loop; mw and ldexp leave it nothing below normal to fold.
float sink_join(float acc, float l, float r) {
    if (r > 0.0) {
        const float w = exp(-0.5 * r);
        int ew;
        const float mw = frexp(w, ew);
        return ldexp((acc * w) * mw / (1.0 + (l * w) * w), ew);
    }
    return acc / (l + exp(r));
}

// ln(l + e^r), stably on either side of the row's largest key (r = sink - that key's score, l the keys' sum relative to it)
float ln_join(float l, float r) {
    return r > 0.0 ? r + log(1.0 + l * exp(-r)) : log(l + exp(r));
}
