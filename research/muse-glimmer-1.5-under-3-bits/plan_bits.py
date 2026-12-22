#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""The bit plan of a 52-layer Muse Glimmer 1.5 mixed-precision body: a rank by role and layer, spent on a byte budget.

    python3 plan_bits.py 2.98 > bits.tsv

Every trellis matrix starts at its floor. Up to three sweeps walk the ranks from the top and add half a bit wherever the
whole model still fits the target, to a ceiling of 3.5 bits. Nothing here is measured from the model: the ranks are a
rule of thumb, written by hand.
"""
import sys

LAYERS, HIDDEN, FFN, HEADS, KV, VOCAB = 52, 6656, 19968, 4096, 256, 202048
CEILING, SWEEPS = 3.5, 3
SHAPE = {"attn_q": (HEADS, HIDDEN), "attn_gate": (HEADS, HIDDEN), "attn_output": (HIDDEN, HEADS),
         "ffn_gate": (FFN, HIDDEN), "ffn_up": (FFN, HIDDEN), "ffn_down": (HIDDEN, FFN)}
ROLES = tuple(SHAPE)


def start(layer: int) -> dict[str, tuple[float, int]]:
    """Each role's floor in bits and its rank in this layer."""
    everywhere = layer % 4 == 3  # global attention, no positions; the other three of four slide
    attention = 98 if everywhere else 90 if layer < 8 or layer >= LAYERS - 4 else 68
    down = 97 - layer if layer < 12 else 94 if layer >= LAYERS - 4 else 86 if everywhere else 74
    floor = 3.0 if everywhere else 2.5
    return {"attn_q": (floor, attention), "attn_gate": (2.5, attention - 8), "attn_output": (floor, attention + 1),
            "ffn_gate": (2.0, down - 32), "ffn_up": (2.0, down - 28), "ffn_down": (2.0, down)}


def size(role: str, bits: float) -> float:
    """Bytes of one matrix: its code, a 2-byte scale for each 16 by 16 tile, a sign for each row and column, a header."""
    rows, cols = SHAPE[role]
    return rows * cols * bits / 8 + rows * cols / 128 + (rows + cols) / 8 + 24


def plan(target: float) -> dict[tuple[int, str], float]:
    trellis = {(layer, role): spec for layer in range(LAYERS) for role, spec in start(layer).items()}
    bits = {key: floor for key, (floor, _) in trellis.items()}
    weights = LAYERS * (sum(r * c for r, c in SHAPE.values()) + 2 * KV * HIDDEN + 4 * HIDDEN) + HIDDEN + 2 * VOCAB * HIDDEN
    fixed = (LAYERS * 2 * KV * HIDDEN * 8.5 + 2 * VOCAB * HIDDEN * 6.5625 + (LAYERS * 4 + 1) * HIDDEN * 32) / 8
    left = target * weights / 8 - fixed - sum(size(role, b) for (_, role), b in bits.items())
    order = sorted(trellis, key=lambda key: -trellis[key][1])
    for _ in range(SWEEPS):
        for key in order:
            step = size(key[1], bits[key] + 0.5) - size(key[1], bits[key])
            if bits[key] < CEILING and step <= left:
                bits[key] += 0.5
                left -= step
    return bits


if __name__ == "__main__":
    chosen = plan(float(sys.argv[1]))
    print("\t".join(("layer", *ROLES)))
    for layer in range(LAYERS):
        print("\t".join((str(layer), *(f"{chosen[layer, role]:.1f}" for role in ROLES))))
