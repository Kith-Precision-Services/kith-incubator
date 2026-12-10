<!-- SPDX-License-Identifier: Apache-2.0 -->
# Contributing to Incubator

Thank you for your interest in contributing to **Incubator** (`Kith-Precision-Services/kith-incubator`).

## License & Clean-Room Policy

- All contributions are licensed under the **Apache License, Version 2.0** (`LICENSE`).
- Every Rust source file, GLSL shader, and Metal shader in this repository must be original
  clean-room Apache-2.0 work. Do **not** vendor third-party shader closures or external
  inference codebases.

## Development Workflow

1. **Install prerequisites**: Rust stable + `glslc` (`shaderc`).
2. **Run the unit test suite**:
   ```sh
   RUSTFLAGS="-D warnings" cargo test --lib
   ```
3. **Run the Vulkan parity suite** (when modifying `src/vk/` or compute shaders on a machine with
   a Vulkan-capable GPU):
   ```sh
   cargo test --lib -- --ignored
   ```
4. **Verify standalone release build** before opening a pull request:
   ```sh
   cargo build --release --bin incubator
   ```

## Engineering Principles

- **CPU reference first**: Every GPU op (`src/vk/`, `src/metal/`) must have a matching CPU
  reference implementation (`src/cpu/`) and numeric parity test.
- **Zero hidden dependencies**: The crate must build and pass `cargo test --lib` completely
  standalone with no external sibling repositories or environment variables required.
- **No binary weights or bytecode**: Never commit `.gguf`, `.safetensors`, `.pt`, `.pkl`, or
  `.pyc` artifacts.
- **Small, focused PRs**: Include unit tests for bug fixes and new training legs, and keep public
  CLI flags documented in `--help` and `README.md`.
