# Contributing to BitSplit-Spec

Thank you for your interest in improving **Zero-PCIe BitSplit-Spec**!

## Guiding Principles

1. **Zero external Rust dependencies** in `engine/Cargo.toml` — keep the runtime lean, auditable, and fast to compile.
2. **100.0% lossless verification** — every optimization to CUDA or AVX-VNNI decode/prefill kernels MUST pass `--verify-exact` (`128/128` tokens identical between `K=1` exact and `Spec(K)`).
3. **Zero register spills** — check `nvcc -Xptxas=-v` output when editing `engine/engine_cuda.cu` and keep spill loads/stores at `0 bytes`.
4. **Honest benchmarking** — when comparing against `llama.cpp` or other engines, always give baselines their optimal flags (`-fa on`, optimal `-ngl`, optimal thread count) and publish exact hardware specs and raw JSON logs.

## Ideas & High-Impact Areas

- **Linux support:** Add `engine/build.sh` and `#ifdef _WIN32` / POSIX affinity guards in `engine/src/cpu_vnni.rs` and `engine/engine_cuda.cu`.
- **AVX2-only / AVX-512 / Apple NEON fallbacks:** Add CPU backends for processors without Intel AVX-VNNI.
- **Ampere / Ada / Blackwell CUDA kernels (`sm_80` / `sm_86` / `sm_89`):** Leverage `cp.async` and `mma.m16n8k16` for even higher prefill throughput.
- **Model architectures:** Extend `BSPLIT` + `engine/` to Llama-3, Gemma-2/3, and Mixture-of-Experts (`Qwen3/Qwen4-MoE` + `DeltaNet`).
- **OpenAI-compatible HTTP server / interactive chat CLI.**

## Submitting a Pull Request

1. Fork the repository and create a feature branch (`git checkout -b feat/my-improvement`).
2. Verify clean compilation (`engine/build.ps1` with zero Rust warnings and zero CUDA register spills).
3. Run `--verify-exact` on a real `.bsplit` model and include before/after numbers in your PR description.
