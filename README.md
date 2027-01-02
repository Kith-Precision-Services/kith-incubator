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
- **Biweave Voice (`src/voice/`, `biweave_voice`)** — Pure-Rust text-to-speech engine and voice
  maker on Qwen3-TTS-12Hz-1.7B (Apache-2.0), with six included voices (`anna`, `grace`, `henry`,
  `leo`, `lucy`, `sam`), custom voice creation and tuning from a few 10-second WAV clips, and an
  OpenAI-compatible `POST /v1/audio/speech` server. See [`docs/VOICE.md`](docs/VOICE.md).
- **Biweave Multimodal Connectors (`src/biweave/`, `biweave_train`)** — Pure-Rust vision and audio
  projector training (`init`, `pairs`, `train`, `inspect`) with cosine + MSE alignment, AdamW +
  cosine schedule, RMS radial scaling, and BF16 `safetensors` export.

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

### 6. Biweave Voice (`biweave_voice`)

Six voices (`anna`, `grace`, `henry`, `leo`, `lucy`, `sam`) come built in, or make your own from a
few 10-second WAV clips (use your own voice, or one whose owner has said yes). Full guide:
[`docs/VOICE.md`](docs/VOICE.md).

```sh
cargo install --locked --path . --bin biweave_voice
hf download Qwen/Qwen3-TTS-12Hz-1.7B-Base --local-dir qwen3-tts
biweave_voice speak --model qwen3-tts --voice grace --out grace.wav \
  --text "Good morning. The kettle is on."
```

### 7. Biweave Multimodal Connector Trainer (`biweave_train`)

Train a lightweight BF16 vision or audio projector (`safetensors`) onto any frozen model without
PyTorch:

```sh
cargo build --release --bin biweave_train
./target/release/biweave_train init --target dory2 --modality vision --out projector_init.safetensors
./target/release/biweave_train pairs --demo --in-dim 16 --out-dim 12 --out-dir biweave_pairs
./target/release/biweave_train train --in-dim 16 --out-dim 12 \
  --train-data biweave_pairs/train_pairs.safetensors \
  --val-data biweave_pairs/val_pairs.safetensors \
  --steps 200 --out projector.safetensors
./target/release/biweave_train inspect projector.safetensors
```

## License

Incubator code is licensed under the **Apache License, Version 2.0**. See [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE) for full terms. Published KPS open model weights are released under
**OpenMDW-1.1** (with upstream licenses preserved unchanged).
