<!-- SPDX-License-Identifier: Apache-2.0 -->
# Contributing to Incubator

Thank you for your interest in **Incubator** (`Kith-Precision-Services/kith-incubator`). We are glad you are here.

## How to help

- **Found a bug, or have an idea?** Open an issue. Tell us what you ran, what you expected, and what happened
  instead; a small reproduction helps most.
- **Have a question, or want to talk through a design?** Start a discussion.

We land every change ourselves, so this repository does not take pull requests. Your issue or discussion is how
your help reaches the code, and we are grateful for it.

## License & Clean-Room Policy

- Everything in this repository is licensed under the **Apache License, Version 2.0** (`LICENSE`).
- Every Rust source file, GLSL shader, and Metal shader in this repository must be original clean-room Apache-2.0
  work. Third-party shader closures and external inference codebases are never vendored.

## Building and testing locally

To try a change on your own machine, or to confirm a bug before you report it:

1. **Install prerequisites**: Rust stable + `glslc` (`shaderc`).
2. **Run the unit test suite**:
   ```sh
   RUSTFLAGS="-D warnings" cargo test --lib
   ```
3. **Run the Vulkan parity suite** (for `src/vk/` or compute shaders, on a machine with a Vulkan-capable GPU):
   ```sh
   cargo test --lib -- --ignored
   ```
4. **Build the standalone release**:
   ```sh
   cargo build --release --bin incubator
   ```

## Engineering Principles

- **CPU reference first**: Every GPU op (`src/vk/`, `src/metal/`) must have a matching CPU reference implementation
  (`src/cpu/`) and numeric parity test.
- **Zero hidden dependencies**: The crate must build and pass `cargo test --lib` completely standalone, with no
  external sibling repositories or environment variables required.
- **No binary weights or bytecode**: `.gguf`, `.safetensors`, `.pt`, `.pkl`, and `.pyc` artifacts are never
  committed.
- **Small, focused changes**: Bug fixes and new training legs come with unit tests, and public CLI flags stay
  documented in `--help` and `README.md`.
