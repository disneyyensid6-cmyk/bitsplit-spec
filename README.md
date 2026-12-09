# Zero-PCIe BitSplit-Spec

**A bare-metal Rust + CUDA (`sm_75`) + Intel AVX-VNNI LLM inference engine with zero external Rust crates — beating `llama.cpp` on BOTH Prompt Prefill and Autoregressive Decode for 14B models on an 8 GB GPU, with 100.0% verified lossless output.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-0%20external%20crates-orange.svg)](engine/Cargo.toml)
[![CUDA](https://img.shields.io/badge/CUDA-sm__75%20%2B%20PTX%20MMA-76B900.svg)](engine/engine_cuda.cu)
[![Exactness](https://img.shields.io/badge/Speculative%20Decode-100.0%25%20Lossless-brightgreen.svg)](#benchmarks-qwen25-14b-instruct-on-rtx-2060-super-8-gb)

[Русская версия (README.ru.md)](README.ru.md) | [BSPLIT v1 Binary Format Spec](docs/BSPLIT_FORMAT.md) | [Detailed Research Report (RU)](docs/RESEARCH_REPORT.ru.md)

---

## Why BitSplit-Spec?

When a 4-bit LLM does not fit inside an 8 GB consumer GPU (e.g., **Qwen2.5-14B-Instruct** at `ctx=4096` with FP16 KV cache on an **RTX 2060 SUPER 8 GB**), traditional engines like `llama.cpp` offload whole layers to system RAM. Because DDR4 (~32 GB/s) is ~14× slower than GDDR6 (448 GB/s), every generated token stalls on the CPU-offloaded layers.

**Zero-PCIe BitSplit-Spec** splits MLP weights **vertically by bit precision** instead of horizontally by layers:

- **2-bit MSB skeleton (`W_MSB`)** of **all layers** + all 4-bit Attention weights live permanently in fast **GDDR6 VRAM**.
- **2-bit LSB residual (`W_LSB`)** lives in **host DDR4 RAM** (and outer sensitivity-critical layers are automatically promoted to full 4-bit in remaining VRAM via **Adaptive Sandwich BitSplit**, `--gpu-lsb-layers N`).
- **Decode Regime (Zero-PCIe Speculative Co-Execution):**
  1. **Draft (`~43 tok/s`, 0 DDR4 reads, 0 PCIe traffic):** The GPU drafts $K=3$ tokens ahead using only VRAM weights (`W_MSB` + shared exact Target KV cache).
  2. **Parallel Exact Verify (1 captured CUDA Graph + 4-thread AVX-VNNI lockstep):** GPU (`W_MSB`) and CPU (`{vex} vpdpbusd` on `W_LSB`) verify all $K+1=4$ tokens in parallel in a single DDR4 pass, transferring only tiny quantized activations over zero-copy PCIe mapped memory (**0 weight bytes over PCIe**).
  3. **Exactness:** $W_{\text{MSB}} + W_{\text{LSB}} \equiv W_4$ algebraically — greedy output is **100.0% bit-for-bit identical** to full 4-bit autoregressive decoding.
- **Prefill Regime (Dual-Stream Async 2-bit DMA + Hybrid Tensor Cores + Native FlashAttention-2):**
  1. Only the 2-bit `W_LSB` of split layers (`1.59 GB` at `18L`) streams over pinned PCIe 3.0 x16 (`12.9 GB/s` = `123 ms`), **100% overlapped** behind GPU compute via double-buffered CUDA events.
  2. **Short prompts ($L \le 128$):** Fused Turing PTX `mma.m8n8k16` (`INT8`) kernels with **zero FP16 weight write-out** and **zero cuBLAS VRAM overhead**.
  3. **Long prompts ($L > 128$, chunk up to 512):** `STG.128`-vectorized dequantization + M-chunked `cuBLAS FP16→FP32` Tensor Core GEMM + fused `SwiGLU + FWHT-64 → FP16`.
  4. **Attention:** Hand-written Turing **FlashAttention-2** using `mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32` (`17.1 ms` across all 48 layers at $L=512$, **9× faster** than scalar GQA).

```mermaid
flowchart LR
    subgraph GPU["RTX 2060 SUPER (8 GB GDDR6, 448 GB/s)"]
        ATTN["4-bit Attention + FlashAttn-2 (mma.m16n8k8)"]
        FWHT["Warp-Shuffle FWHT-64 + Q8_0"]
        MSB["2-bit W_MSB (All 48L) + Sandwich 4-bit Outer Layers"]
        DRAFT["Step 1: GPU-Only Draft K=3 (~43 tok/s, 0 RAM reads)"]
        MERGE["Fused Wait + Add dY + SwiGLU (Y = Y_MSB + dY)"]
    end

    subgraph PCIE["PCIe 3.0 x16 (Decode: 0 weight bytes | Prefill: 2-bit W_LSB DMA)"]
        XQ8["Mapped X_q8 (~16 KB/layer)"]
        DY["Mapped dY (~64 KB/layer)"]
    end

    subgraph CPU["Intel Core i3-12100F (4 P-cores AVX-VNNI + 32 GB DDR4)"]
        LSB["2-bit W_LSB (Pinned Host RAM)"]
        VNNI["Step 2: {vex} vpdpbusd 1-Pass Parallel Verify (K+1=4)"]
    end

    ATTN --> FWHT --> MSB
    DRAFT -->|"Verify K+1 tokens"| XQ8 --> VNNI
    LSB --> VNNI --> DY --> MERGE
    MSB -->|"Y_MSB (parallel)"| MERGE
```

---

## Benchmarks (`Qwen2.5-14B-Instruct` on RTX 2060 SUPER 8 GB)

**Test System:**
- **GPU:** NVIDIA GeForce RTX 2060 SUPER (8 GB GDDR6, 448 GB/s, Turing `sm_75`, 34 SMs, ~7.0 GiB free under Windows 11)
- **CPU / RAM:** Intel Core i3-12100F (4 physical P-cores, AVX-VNNI), 32 GB DDR4-3200
- **Baseline:** Official `llama.cpp b13075` (`Qwen2.5-14B-Instruct-Q4_K_M.gguf`, `-fa on -c 4096 -t 4 -tb 8 --load-mode none`) — tested both out-of-the-box (`--fit on`) and at its hand-swept peak (`-ngl 38`, both FP16 KV and Q8_0 KV)
- **Ours:** `bitsplit_llm.exe` (`qwen25_14b.bsplit`, `ASYM16_G64`, `FWHT-64`, `clip=0.88`, `--cpu-embed`, FP16 KV, `ctx=4096`, greedy `temp=0`)
- **Raw reproducible logs:** [benchmarks/results/showdown_14b_v2.json](benchmarks/results/showdown_14b_v2.json) | [benchmarks/run_showdown_14b.py](benchmarks/run_showdown_14b.py)

### 1. Exact Lossless Verification (`--verify-exact --draft-k 3`)
| Config | Prompt | Result (`K=1 Exact` vs `Spec K=3`) |
| :--- | :--- | :--- |
| Pure BitSplit (`0L`, `6.9 GiB` VRAM) | 52 tokens | **PASS 100.0% (`128/128` tokens identical)** |
| Sandwich BitSplit (`18L`, `7.8 GiB` VRAM) | 52 tokens | **PASS 100.0% (`128/128` tokens identical)** |
| Sandwich BitSplit (`18L`, multi-chunk `512+247`) | 759 tokens | **PASS 100.0% (`64/64` tokens identical)** |

### 2. Interactive Prompts (`ru_prose`, `rust_code`, `json_report`, `ctx=4096`, 128 tokens)
| Engine & Config | VRAM | Russian Prose (`pp` / `tg`) | Rust Code (`pp` / `tg`) | JSON Report (`pp` / `tg`) | **Avg `pp` / `tg`** | vs `llama --fit` | vs `llama -ngl 38` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp` `--fit on` (FP16 KV) | ~6.4 GiB | 112.1 / 8.68 | 113.6 / 8.69 | 171.7 / 8.69 | **132.5 / 8.69 tok/s** | 1.00× / 1.00× | 0.83× / 0.70× |
| `llama.cpp` `-ngl 38` (`Q8_0` KV) | ~7.4 GiB | 147.2 / 12.40 | 142.4 / 12.44 | 205.7 / 12.43 | **165.1 / 12.42 tok/s** | 1.25× / 1.43× | 1.04× / 1.01× |
| `llama.cpp` `-ngl 38` (FP16 KV peak) | ~7.8 GiB | 139.8 / 12.37 | 136.6 / 12.37 | 201.3 / 12.30 | **159.2 / 12.35 tok/s** | 1.20× / 1.42× | **1.00× / 1.00×** |
| **`bitsplit_llm` Pure `0L` `Spec(K=3)`** | **6.86 GiB** | 223.5 / 11.09 | 244.4 / 13.37 | 302.0 / 14.78 | **256.6 / 13.08 tok/s** | **1.94× / 1.51×** | **1.61× / 1.06×** (>1 GiB free!) |
| **`bitsplit_llm` `18L` `K=1` (no spec)** | **7.85 GiB** | 274.0 / 13.44 | 284.9 / 13.47 | 335.6 / 13.41 | **298.2 / 13.44 tok/s** | **2.25× / 1.55×** | **1.87× / 1.09×** |
| **`bitsplit_llm` `18L` `Spec(K=3)`** | **7.83 GiB** | **269.9 / 17.11** (89.1%) | **286.7 / 18.00** (94.8%) | **342.1 / 18.45** (94.9%) | **299.6 / 17.85 tok/s** | **2.26× / 2.05×** | **1.88× / 1.45×** |

### 3. Real Long Prompts (`~180`, `~400`, `~750` tokens, `ctx=4096`, FP16 KV)
| Prompt | `llama.cpp --fit` (`pp` / `tg`) | `llama.cpp -ngl 38` (`pp` / `tg`) | **`bitsplit_llm` `0L` `Spec(K=3)`** | **`bitsplit_llm` `18L` `Spec(K=3)`** | `18L` vs `-ngl 38` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `long_128` (`174–181t`) | 269.4 (`646 ms`) / 8.79 | 317.4 (`548 ms`) / 12.14 | **401.2** (`451 ms`) / 13.30 | **391.1** (`463 ms`) / **17.57** | **1.23× `pp` / 1.45× `tg`** |
| `long_256` (`397–412t`) | 410.1 (`968 ms`) / 8.66 | 432.2 (`919 ms`) / 11.99 | **499.2** (`825 ms`) / 13.95 | **517.0** (`797 ms`) / **16.77** | **1.20× `pp` / 1.40× `tg`** |
| `long_500` (`724–759t`) | 445.8 (`1624 ms`) / 8.19 | 375.2 (`1930 ms`) / 11.65 | **578.1** (`1313 ms`) / 9.50 | **586.2** (`1295 ms`) / **13.04** | **1.56× `pp` / 1.12× `tg`** |

### 4. Synthetic Warm Prefill Sweep (`pp52..pp512`, exact identical token counts)
| Engine | `pp52` | `pp80` | `pp128` | `pp256` | `pp512` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `llama-bench` `--fit` (`-t 8 -fa 1 -lm none`) | 162.9 | 222.0 | 311.6 | 439.7 | 555.4 |
| `llama-bench` `-ngl 38` (`-t 8 -fa 1 -lm none`) | 196.8 | 284.8 | 371.2 | 506.7 | 605.6 |
| **`bitsplit_llm` `0L`** (`6.86 GiB` VRAM) | **248.9** | **308.8** | **464.8** | **561.0** | **665.0** |
| **`bitsplit_llm` `18L`** (`7.89 GiB` VRAM) | **288.5** | **316.3** | **483.4** | **556.6** | **675.8** |
| **Speedup (`bitsplit` vs `llama-bench -ngl 38`)** | **1.47×** | **1.11×** | **1.30×** | **1.11×** | **1.12×** |

---

## Key Mathematical & Systems Techniques

1. **Midpoint-Shifted 2b+2b Vertical Decomposition (0% overflow):**
   For a 4-bit quantized weight $q \in \{0, \dots, 15\}$, with $q_{\text{hi}} = \lfloor q / 4 \rfloor \in \{0,1,2,3\}$ and $q_{\text{lo}} = q \bmod 4 \in \{0,1,2,3\}$:

   $$
   w_4 = s \cdot q + z \equiv \underbrace{s \cdot (4 q_{\text{hi}} + 1.5) + z}_{W_{\text{MSB}} \text{ (GPU)}} + \underbrace{s \cdot (q_{\text{lo}} - 1.5)}_{W_{\text{LSB}} \text{ (CPU)}}
   $$
2. **FWHT-64 + Balanced Clip (`0.88`):** Block-64 Fast Walsh-Hadamard rotation compresses weight outliers by `2.2×–4.6×` (evaluated on real Qwen weights), while clipping at `0.88` prevents 2-bit norm inflation and adds `+7.3 pp` draft acceptance at zero bit cost.
3. **Adaptive Sandwich BitSplit (`--gpu-lsb-layers N`):** Promotes the first $N/2$ and last $N/2$ (highest-sensitivity) layers' `W_LSB` into unused VRAM (`50.6 MiB/layer` on 14B), boosting both draft acceptance (`76% → 89–95%`) and DDR4 bandwidth savings.
4. **Zero-Copy Mapped CUDA Graph Co-Exec (`Strat 8`):** All 48 layers of a verify step run inside a single captured CUDA Graph synchronized with the CPU AVX-VNNI thread pool via cache-bypassing (`ld.global.cv`) PCIe mapped flags — eliminating per-layer WDDM launch latency.

---

## Requirements

- **OS:** Windows 10/11 x64 *(Linux port is straightforward; PRs welcome — see [CONTRIBUTING.md](CONTRIBUTING.md))*
- **GPU:** NVIDIA Turing (`sm_75`, RTX 20-series) or newer (`sm_80` / `sm_86` / `sm_89`) with CUDA Toolkit 12.x
- **CPU:** x86-64 with **AVX2 + AVX-VNNI** (Intel 12th Gen Alder Lake+ or AMD Zen 5+)
- **Build tools:** Rust (`rustc` / `cargo` 1.78+), Visual Studio 2022 C++ Build Tools (`vcvars64.bat`)
- **Converter (Python 3.10+):** `pip install -r converter/requirements.txt`

---

## Quick Start

### 1. Build the Engine
```powershell
cd engine
.\build.ps1                # Default: sm_75 (RTX 20xx)
# .\build.ps1 -CudaArch sm_86  # For RTX 30xx
# .\build.ps1 -CudaArch sm_89  # For RTX 40xx
```

### 2. Convert a HuggingFace Model (`Qwen2.5`) to `.bsplit`
```powershell
pip install -r converter/requirements.txt

python converter/convert_to_bsplit.py `
  --model-dir path\to\Qwen2.5-14B-Instruct `
  --out path\to\qwen25_14b.bsplit `
  --quant-mode asym `
  --clip-ratio 0.88
```

### 3. Verify 100% Lossless Exactness & Run Inference
```powershell
# Verify K=1 Exact vs Spec(K=3) produces 128/128 identical tokens:
.\engine\bitsplit_llm.exe `
  --model path\to\qwen25_14b.bsplit `
  --tokenizer path\to\Qwen2.5-14B-Instruct\tokenizer.json `
  --cpu-embed --gpu-lsb-layers 18 --draft-k 3 --verify-exact --max-tokens 128

# Interactive generation (Sandwich 18L for 8 GB VRAM, 4 physical P-cores):
.\engine\bitsplit_llm.exe `
  --model path\to\qwen25_14b.bsplit `
  --tokenizer path\to\Qwen2.5-14B-Instruct\tokenizer.json `
  --cpu-embed --gpu-lsb-layers 18 --draft-k 3 --threads 4 --ctx 4096 `
  --prompt "Explain why local LLMs are bottlenecked by memory bandwidth."

# Hardware component profiler (Draft, CPU LSB, Co-Exec, Prefill pp52..pp512):
.\engine\bitsplit_llm.exe `
  --model path\to\qwen25_14b.bsplit `
  --tokenizer path\to\Qwen2.5-14B-Instruct\tokenizer.json `
  --cpu-embed --gpu-lsb-layers 18 --threads 4 --profile
```

---

## Repository Layout

```text
bitsplit-spec/
├── engine/                       # Bare-metal Rust + CUDA + AVX-VNNI live engine (0 Rust deps)
│   ├── engine_cuda.cu            # All CUDA kernels (Q4/W2_MSB/W2_FULL, Turbo V3 INT8 MMA, STG.128 cuBLAS, FlashAttn-2 mma.m16n8k8)
│   ├── src/                      # main.rs, bsplit.rs, cpu_vnni.rs, ffi.rs, tokenizer.rs
│   ├── build.ps1 & build.rs      # Portable Windows build scripts
│   └── Cargo.toml
├── converter/                    # Offline HuggingFace Safetensors -> BSPLIT v1 converter
│   ├── convert_to_bsplit.py      # FWHT-64 rotation + balanced clipping + binary verifier
│   ├── vram_ram_calculator.py    # Exact VRAM/RAM/KV footprint planner
│   └── requirements.txt
├── benchmarks/                   # Reproducible head-to-head benchmark suite vs llama.cpp
│   ├── run_showdown_14b.py
│   └── results/showdown_14b_v2.json
├── experiments/                  # Full research progression (Stages 1–3)
│   ├── exp1_math/                # Hadamard & 2b+2b math on real Qwen4-35B-A3B tensors
│   ├── exp2_microbench/          # Dense + MoE CUDA Graph & AVX-VNNI microbenchmarks
│   └── exp3_e2e_acceptance/      # End-to-end speculative acceptance rate study
└── docs/
    ├── BSPLIT_FORMAT.md          # Complete BSPLIT v1 binary format specification
    └── RESEARCH_REPORT.ru.md     # Full experimental log & findings (Russian)
```

---

## Honest Notes & Current Limitations

- **Supported architectures:** Currently supports dense Qwen2/Qwen2.5-style models (`GQA + QKV bias + NeoX RoPE + SwiGLU`). Support for MoE + DeltaNet (`Qwen4-35B-A3B`) and Llama-3 is on the roadmap.
- **CPU requirement:** The CPU LSB worker uses inline Intel AVX-VNNI (`{vex} vpdpbusd`) assembly and Windows thread affinity (`SetThreadAffinityMask`). On CPUs without AVX-VNNI (e.g., older Intel 11th gen / Zen 3), a fallback AVX2 kernel is needed.
- **Quantization nuance:** `BSPLIT v1` (`7.74 GiB`, uniform `4.50 bpw` `ASYM16_G64 + FWHT-64`, MLP SQNR `20.43 dB`) is slightly more compact than `Q4_K_M` (`8.38 GiB`, `~4.85 bpw` mixed with `Q6_K`).
- **Tokenizer:** The built-in zero-dependency BPE tokenizer parses `tokenizer.json` directly without external regex crates; on long English text it can split punctuation ~4% finer than HuggingFace's regex pre-tokenizer (note: `bitsplit_llm` is still strictly faster in wall-clock milliseconds on every real prompt, and strictly faster in tok/s on identical token counts in `llama-bench`).
- **Sampling:** Currently implements greedy (`argmax`) lossless speculative decoding; probabilistic rejection sampling (Leviathan et al., 2023) is verified in `experiments/exp3_e2e_acceptance/` and ready to wire into `engine/`.

---

## License

Released under the [MIT License](LICENSE).
