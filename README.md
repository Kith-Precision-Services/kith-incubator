<!-- SPDX-License-Identifier: Apache-2.0 -->
# Incubator (`Kith-Precision-Services/kith-incubator`)

**Incubator** is a clean-room, Apache-2.0 **pure Rust** trainer with native **Vulkan (`ash`)**,
**Apple Silicon Metal**, and **CPU reference** backends by Kith Precision Services — built for
deterministic, low-memory LoRA fine-tuning, Loop Transformer / MoE training, clamped on-policy and
success-only RL, and multi-head encoder adaptation without PyTorch, CUDA, or ROCm host runtimes.

> **Sibling Repository:** Standalone Apache-2.0 inference & continuous-batching serving runtime
> lives in [`Kith-Precision-Services/annul`](https://github.com/Kith-Precision-Services/annul).

## Architecture & Core Capabilities

- **Reverse-mode tape & device abstraction (`src/core/`, `src/cpu/`)** — Deterministic f32/bf16
  autograd tape, arena allocator, gradient-checked CPU reference kernels, and bit-exact mutation
  guards.
- **Native Vulkan compute (`src/vk/`)** — Clean-room Apache-2.0 GLSL compute shaders compiled to
  SPIR-V at build time via `glslc`: tiled/cooperative-matrix matmul, FlashAttention forward &
  backward, RMSNorm, RoPE, SiLU, grouped MoE dispatch, short-conv (`sconv`), and on-device AdamW +
  magnitude-masked LoRA updates (`DevTape`).
- **Native Apple Silicon Metal (`src/metal/`)** — Direct Objective-C Metal bridge and compute
  shaders for unified-memory training and tail-resident LoRA sits on macOS.
- **Magnitude-masked & subspace-protected LoRA (`src/lora/`, `src/nano/`)** —
  Coordinate-level magnitude masks (`keep_unless_new` / `plain`), SVD input-subspace orthogonal
  projection (`ProtectSpace`), PEFT/safetensors loaders, and direct GGUF LoRA sidecar export.
- **Clamped on-policy & success-only RL losses (`src/loss/`, `src/loop_ctrl/`)** —
  Success-weighted cross-entropy, clamped-at-zero on-policy distillation (OPD), and warmup-cosine
  loop controllers.
- **Typed `appropriate_use` contract & reward isolation (`src/contract/`, `incubator contract-check`)** —
  Compile-time `OutcomeView` reward isolation (excluding private reasoning from graders), `weight_from_outcome`,
  and mechanical admission, witness non-contamination, resume immutability, and gradient-mass gates.
- **Layer-streaming MoE cache (`src/slide/`)** — Out-of-core expert streaming and front-layer
  boundary caching for fitting large sparse models into workstation memory.

## v0.1 Model Scope

Incubator v0.1 ships clean, verified training pipelines for:

1. **Multi-head encoder adaptation (`nano-sit`, `nano-attr-sit`, `nano-feats`)** — Composable
   classification, pairwise ranking, calibration, and body-LoRA sits over frozen or adapted
   encoder backbones.
2. **Looped MoE / short-conv architectures (`src/inkling2/`, `moe-recut-parity`, `moe-recut-cache`, `moe-recut-sit`)** —
   Layer-outer boundary caching, quantized GGUF dequantization, and tail-resident LoRA sits.
3. **GPT-OSS MoE models (`src/gpt_oss/`, `gpt-oss-cache`, `gpt-oss-score-teacher`, `gpt-oss-loop-sit`)** —
   Front-cache construction, teacher log-prob scoring for exact same-vocab OPD, and loop-LoRA sits
   with GGUF adapter export.

Additional open-weight dense and MoE architectures are on the roadmap for subsequent releases.

## Boards

- [`boards/plays-904`](boards/plays-904): the 904 questions we run on every chat and coding model we make, with the grader and a runner for any
  OpenAI-compatible endpoint.

## Quickstart

### Prerequisites

- **Rust stable** (edition 2021+)
- **`glslc` (`shaderc`)** on `PATH` (or `GLSLC=/path/to/glslc`):
  - macOS: `brew install shaderc`
  - Linux: install `shaderc` / `glslc` from your distribution or the Vulkan SDK

### 1. Build & Run CPU Reference Tests (Linux or macOS)

```sh
cargo test --lib
cargo build --release --bin incubator
./target/release/incubator --version
```

### 2. Probe Vulkan Device (Linux / AMD / NVIDIA / Intel)

```sh
./target/release/incubator probe --dry-run
./target/release/incubator probe
cargo test --lib
```

### 3. Run a Composable Multi-Head Sit (CPU or Vulkan)

```sh
# CPU reference tape
./target/release/incubator nano-sit \
  --leg score-pairm \
  --export ./export-dir \
  --out ./head.safetensors \
  --device cpu

# Vulkan GPU device (set INCUBATOR_VK_DEVICE=<gpu-index> if multiple GPUs are present)
./target/release/incubator nano-sit \
  --leg score-pairm \
  --export ./export-dir \
  --out ./head.safetensors \
  --device vk
```

### 4. Serve a Nano v2 Safetensors Bundle (Zero PyTorch — Metal / Vulkan / CPU)

```sh
./target/release/incubator serve-nano \
  --bundle ./nano-v2-bundle \
  --host 127.0.0.1 \
  --port 8095 \
  --device auto

# Check health & advise over HTTP
curl -s http://127.0.0.1:8095/health
```

### 5. Apple Silicon Metal Build (macOS)

```sh
cargo test --lib
cargo build --release --bin incubator
```

The Metal backend compiles automatically under `#[cfg(target_os = "macos")]` with zero extra flags.

## License

Licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE) for full terms.
