<!-- SPDX-License-Identifier: Apache-2.0 -->
# Muse Glimmer 1.5 30B under three bits: what held, what broke, what fooled us

We cut [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) to 2.98 and 2.78 bits a weight
with a mixed-precision trellis quantizer. Both scored the same as the full-precision model on our board. Here are the
matrices, the rule behind them, the error map, the scores, and the mistakes along the way.

## The scores

| body | bits a weight | file | passes of 904 |
|---|---:|---:|---:|
| BF16, the base | 16 | | 900 |
| MXFP4 | 4.25, nominal | | 900, then 898 |
| mixed | 2.980 | 9.66 GiB | 900 |
| mixed | 2.780 | 9.01 GiB | 900 |

**These replace the scores this page first gave:** 898, 897, 898 and 895. Our grader was marking right answers wrong. We
mended it and graded the same saved answers again. The first mistake under "What fooled us" tells how.

**One run each, at temperature 1, and two of MXFP4.** Each mixed body gained 3 questions on BF16 and lost 3. MXFP4's two
runs differ from each other on 8. In its second, one tool question's calls arrived without an argument they need. We do
not know whether the model or our server lost it, so it counts as a miss. This board cannot tell these four apart. We
claim a tie, not a win. It is also nearly full: the base misses 4, so even a perfect 904 would not prove a body better
in one run (exact McNemar p = 0.13).

Nor is it quite like for like: each body ran on its own machine and server build, MXFP4 with 16 questions at a time, the
others with 8. MXFP4's 4.25 is the format's own figure, not measured from the file.

The board is private: 171 math, 150 reasoning, 150 science, 150 coding, 150 software repair and 133 tool-use
questions, each graded by rule or by running the code. Sampling: temperature 1.0, top-p 0.95, top-k 64, highest
reasoning effort, no token cap. A loop guard did stop one question at 8,192 tokens in both mixed bodies, and one more
in the 2.78 body, and asked for the answer. Both mixed bodies ran with speculative decoding and a 4-bit KV cache; we
did not test either apart.

Fidelity to BF16 separates the two bodies where the board does not. It was read over 5,074 tokens of 16 short tool-use
prompts:

| body | mean KLD | same top token | perplexity |
|---|---:|---:|---:|
| 2.980 | 0.0773 | 91.15% | +2.94% |
| 2.780 | 0.1168 | 89.67% | +3.21% |

So the two cuts differ in fidelity. Two points cannot place a knee.

## The mix

`bit-matrix.tsv` holds every layer's bits in both bodies, read back from the files. Norms stay F32. `attn_k` and
`attn_v` stay at 8 bits: this model shares 2 key and value heads among 32. Embedding and head sit at 6.56 bits. All
other matrices take 2, 2.5, 3 or 3.5 bits. The table reads 3.0629 where we say 3: each matrix also carries its scales
and signs, about 0.063 bits a weight.

**The mix is a rule, not a measurement.** `plan_bits.py` rebuilds both bodies exactly, 312 matrices of 312:

```sh
python3 plan_bits.py 2.98
```

It ranks matrices by hand: attention in every fourth, global layer first, then `ffn_down` in the first twelve and last
four layers, then the rest. It adds half a bit at a time down that ranking until the file reaches its size. We never
measured how low each layer can go. A mix built from measured sensitivity may well beat ours.

The quantizer rotates each matrix on both sides in blocks of 128, then runs a trellis search of length 12 with block
LDLQ rounding. Its Hessians came from 96 chat, coding and tool-use exchanges, about 101,000 tokens. The 2.98 cut took
about 3.7 hours on an integrated GPU. The quantizer is not in this repository yet, and we know of no public server
that reads these files, so bring your own format: the matrix and the rule are what travel.

## The error map

`error-by-format.tsv` gives 418 matrices, each quantized to nine block formats, credited below, with the squared error
relative to the matrix. It reads up to 512 evenly spaced rows of each. The quantizers were steered by an importance
matrix from our calibration text, so expect small shifts with yours.

- **The big matrices are all alike.** At 3.44 bits (IQ3_S) every `ffn_*`, `attn_q`, `attn_gate` and `attn_output` in
  all 52 layers lands between 0.0189 and 0.0213. Weight error alone gives no reason to favour one layer.
- **Late keys and values are the hard ones.** Among the layers' matrices the worst are `attn_v` in layers 51, 43 and
  47, at 0.028 to 0.033. The output head (0.0287) and the embedding (0.0281) sit among them. Keys and values together
  are 0.64% of the weights. Pinned at 8 bits they spend 0.054 bits a weight of the budget, 0.035 more than they would
  at 3.

## What broke

Before the trellis we tried the block formats credited below, IQ3_S and MXFP4 together, at 4.20 bits. On another test,
16 chunks of 2,048 tokens against a Q8_0 copy, it read a mean KLD of 0.168, the same top token 89.3% of the time and
perplexity +0.6%. Do not set that beside the table above: the text and the reference differ.

A longer trellis (16) that corrects each layer for the drift of the ones before it took 10 to 14 minutes a layer on an
integrated GPU, against about 4 for length 12. One run lost the GPU at the first layer. We have no scored body from
it.

## What fooled us

1. **A grader that marked right answers wrong.** It took a number in bold, or the last number in the text, for the
   answer, and often that was a step on the way. Of 252 misses in 20 runs of this model, cut or fine-tuned, 81 were
   right answers. Our runner also lost a tool call when a sentence came before it. These four bodies lost 2, 3, 2 and
   5 right answers, so the 3 points we first published between 2.98 and 2.78 bits were the grader's, not the model's.
   No statistic showed it. Reading every miss did. Read the misses before you believe a difference.
2. **A mend that let wrong answers through.** Our first repair passed all our tests. A second reader then wrote 73
   answers to fool it, and it marked 20 wrongly: "It is not 102 but 112" passed for 102. The old grader had that hole
   too. Test a grader both ways, with right answers it refused and wrong ones that hold the right number somewhere, and
   let someone else write the wrong ones. One hole is left that we know of: a right number followed by a different
   answer in plain words still passes. We looked, and found none in these runs' saved answers.
3. **Perplexity.** It hardly moves. The 4.20-bit block cut read within 0.6% of its reference while its top token
   changed one time in nine. Between our two trellis cuts it moved 0.3 points while KLD rose by half. Read KLD and
   top-token agreement first.
4. **Kurtosis from a sample.** Layer 4's `ffn_down` has excess kurtosis 0.18 over 512 evenly spaced rows and 48.9 over
   all 6,656: the spikes sit in a few rows. It errs the other way too: layer 13's reads 17.4 sampled and 3.1 whole.
   The kurtosis column here is that sample; do not plan from it.
5. **A grader that moved.** We mended the grader between runs, then compared a new body on the new grader with old
   bodies on the old one. It looked like a win. Regraded alike, all three tie. Regrade everything when the grader
   changes.
6. **A question passed by hand.** One miss was explained away and the score written one higher. It was a miss.
7. **Test questions in the calibration text.** 33 of the 904 were in it. We first wrote 20: our search skipped short
   questions, and tool questions whose history was handed over as real turns. The base and both mixed cuts pass all 33,
   and calibration only steers rounding, but the test is less clean for it. Check for overlap before you calibrate, not
   after you score.
8. **The mouth.** Embedding and head are 9.7% of the weights. At 6.56 bits they spend 0.63 of a 2.78-bit budget and
   leave the layers about 2.4.
9. **A narrow witness.** Sixteen tool-use prompts say nothing about prose, long context or images.

## Not tested

A second run of either mixed body · harder questions than this board's · fidelity on other kinds of text · long context ·
images · other languages · any mix built from measured sensitivity · whether re-cutting with the same recipe gives the
same file.

## To reproduce

Base: `meta-models/Muse-Glimmer-1.5-30B` at revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`, Apache-2.0, with its
own usage policy. Bits count every stored tensor of the text model: 27,854,780,928 weights. The vision encoder is left
out.

Calibration text: exchanges, prompts and documents of ours. We do not publish it, or the board. The grader, the runner,
the saved answers, the quantizer and the weights are not here either. The mixed bodies' draft model was Meta's
`meta-models/Muse-Glimmer-1.5-30B-assistant` at revision `f8417c127ef82fd30337acd210ea2a89c9f9f65c`, also not included.

## Whose shoulders

- The base model is Meta's, Apache-2.0, with a [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md).
- The trellis follows the plan of EXL3, from [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (MIT), itself a
  variant of [QTIP](https://arxiv.org/abs/2406.11235). Our table of values is our own. We have not tried these files in
  ExLlamaV3, and do not expect it to read them.
- LDLQ rounding comes from [QuIP](https://arxiv.org/abs/2307.13304).
- Standard GGUF block formats (`Q8_0`, `Q6_K`, `Q4_K`) follow the public GGUF specification; all encoders and tests in this repository are clean-room Apache-2.0 implementations.
