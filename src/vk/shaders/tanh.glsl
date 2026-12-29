// SPDX-License-Identifier: Apache-2.0

// tanh in f32 that keeps its digits near zero (the device tape's softcaps: elt.comp SOFTCAP, head.comp's capped logits).
// GLSL's tanh is (e^2u - 1) / (e^2u + 1) on RADV, whose numerator cancels for a small u: the red team's "softcap small end"
// (cap 30, |x| <= 1e-3) read 1.1e-3 from the f64 truth where the CPU's f32 reads 9e-8. Under |u| < 0.1 the odd series to u^7
// (next term 62/2835 u^9: 2e-10 of u there); past it (1 - e) / (1 + e), e = e^-2|u|, which never overflows (no clamp needed).
float tanh_s(float u) {
    const float a = abs(u);
    if (a < 0.1) {
        const float u2 = u * u;
        return u * (1.0 + u2 * (-1.0 / 3.0 + u2 * (2.0 / 15.0 - u2 * (17.0 / 315.0))));
    }
    const float e = exp(-2.0 * a);
    return sign(u) * ((1.0 - e) / (1.0 + e));
}
