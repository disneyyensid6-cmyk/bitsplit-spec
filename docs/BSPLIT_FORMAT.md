# `BSPLIT v1` Binary Format Specification (`BSPLIT01`)

**Version:** 1.0  
**Target Engine:** Bare-metal Rust + CUDA `sm_75` (`__dp4a`) + Intel AVX-VNNI (`{vex} vpdpbusd`)  
**Zero External Crates:** Designed to be parsed/loaded or `mmap`'d in ~100 lines of pure `std` Rust.  
**Byte Order:** Little-endian (`<`) for all integers and IEEE-754 floats (`f16`, `f32`).  
**Alignment:** All headers, sections, and tensor payloads are **64-byte aligned** (`offset % 64 == 0`) for AVX2/AVX-VNNI 256-bit loads, cache-line isolation, and CUDA 128-bit `uint4` coalesced loads.

---

## 1. High-Level File Layout

```
Offset (64B aligned)
┌────────────────────────────────────────────────────────────────────────────┐ 0x0000
│ Fixed Header (BsplitHeader, 256 bytes, magic = "BSPLIT01")                 │
├────────────────────────────────────────────────────────────────────────────┤ 0x0100 (256)
│ Tensor Directory (n_tensors × 64 bytes, BsplitTensorEntry[])               │
├────────────────────────────────────────────────────────────────────────────┤ tokenizer_meta_offset
│ Tokenizer Path / Metadata (UTF-8 string, padded to 64B boundary)           │
├────────────────────────────────────────────────────────────────────────────┤ sec1_gpu_offset
│ SECTION 1: GPU-RESIDENT WEIGHTS (contiguous, 64B-aligned sub-tensors)      │
│  [0 .. sec1_gpu_embed_nbytes):                                             │
│    • embed_tokens (Q4_G64 or Q8_G64; placed FIRST so untied models like    │
│      Qwen2.5-14B can optionally keep embed_tokens in CPU RAM & skip H2D!)  │
│  [sec1_gpu_embed_nbytes .. sec1_gpu_nbytes):                               │
│    • lm_head (Q4_G64 or Q8_G64; omitted if tie_word_embeddings == 1)       │
│    • model.norm.weight (F32)                                               │
│    • For each layer l in 0..n_layers:                                      │
│        - input_layernorm.weight (F32)                                      │
│        - post_attention_layernorm.weight (F32)                             │
│        - self_attn.{q,k,v,o}_proj (Q4_G64: data + scales [+ zeros])        │
│        - self_attn.{q,k,v}_proj.bias (F32, Qwen2.5 biases; o_bias opt.)    │
│        - mlp.gate_proj.w_msb, mlp.up_proj.w_msb (contiguous for fusion!)   │
│        - mlp.gate_proj.scales, mlp.up_proj.scales (contiguous FP16 s_g!)   │
│        - mlp.gate_proj.zeros,  mlp.up_proj.zeros  (FP16 z_g, ASYM only!)   │
│        - mlp.down_proj.w_msb,  mlp.down_proj.scales [, mlp.down_proj.zeros]│
├────────────────────────────────────────────────────────────────────────────┤ sec2_cpu_offset
│ SECTION 2: CPU DDR4-RESIDENT WEIGHTS (contiguous, 64B-aligned sub-tensors) │
│    • For each layer l in 0..n_layers:                                      │
│        - mlp.gate_proj.w_lsb (2-bit packed, contiguous with up_proj!)      │
│        - mlp.up_proj.w_lsb   (2-bit packed)                                │
│        - mlp.down_proj.w_lsb (2-bit packed)                                │
│  NOTE: CPU AVX-VNNI reuses the EXACT same FP16 `mlp.*.scales` (s_g) from   │
│  Section 1 (copied once into CPU RAM at load time — zero duplicate scale   │
│  storage on disk, and ZERO `zeros` z_g needed on CPU even in ASYM mode!).  │
└────────────────────────────────────────────────────────────────────────────┘ total_file_nbytes
```

---

## 2. Exact C / Rust Binary Structures

### 2.1 `BsplitHeader` (256 bytes, zero hidden padding)

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BsplitHeader {
    pub magic: [u8; 8],                 // 0x00: *b"BSPLIT01"
    pub version: u32,                   // 0x08: 1
    pub header_size: u32,               // 0x0C: 256
    pub arch_id: u32,                   // 0x10: 1 = Qwen2/Qwen2.5, 2 = Llama
    pub quant_mode: u32,                // 0x14: 0 = SYM16_G64, 1 = ASYM16_G64
    pub embed_dtype: u32,               // 0x18: 1=F16, 2=Q8_G64, 3=Q4_G64_SYM, 4=Q4_G64_ASYM
    pub lm_head_dtype: u32,             // 0x1C: same enum (matches embed_dtype if tied)
    pub attn_dtype: u32,                // 0x20: 3=Q4_G64_SYM or 4=Q4_G64_ASYM
    pub mlp_split_mode: u32,            // 0x24: 1 = FWHT64 + Balanced 2-bit MSB + 2-bit LSB
    pub group_size: u32,                // 0x28: 64
    pub fwht_block_size: u32,           // 0x2C: 64
    pub clip_ratio: f32,                // 0x30: 0.88 (applied to split MLP only; Attn/Emb/LM = 1.0)
    pub flags: u32,                     // 0x34: bit0=tie_word_embeddings, bit1=has_qkv_bias, bit2=has_o_bias
    pub n_layers: u32,                  // 0x38: e.g. 48 (14B), 36 (3B), 24 (0.5B)
    pub hidden_size: u32,               // 0x3C: e.g. 5120, 2048, 896 (all divisible by 64)
    pub intermediate_size: u32,         // 0x40: e.g. 13824, 11008, 4864 (all divisible by 64)
    pub n_heads: u32,                   // 0x44: e.g. 40, 16, 14
    pub n_kv_heads: u32,                // 0x48: e.g. 8, 2, 2
    pub head_dim: u32,                  // 0x4C: e.g. 128, 128, 64
    pub vocab_size: u32,                // 0x50: e.g. 152064, 151936, 151936
    pub max_position_embeddings: u32,   // 0x54: e.g. 32768
    pub bos_token_id: u32,              // 0x58: e.g. 151643
    pub eos_token_id: u32,              // 0x5C: e.g. 151645
    pub rope_theta: f32,                // 0x60: e.g. 1_000_000.0
    pub rms_norm_eps: f32,              // 0x64: e.g. 1e-6
    pub n_tensors: u32,                 // 0x68: number of 64B entries in directory
    pub reserved_u32: u32,              // 0x6C: 0
    pub dir_offset: u64,                // 0x70: 256
    pub tokenizer_meta_offset: u64,     // 0x78: 64B aligned
    pub tokenizer_meta_nbytes: u64,     // 0x80: exact UTF-8 byte length (unpadded)
    pub sec1_gpu_offset: u64,           // 0x88: 64B aligned
    pub sec1_gpu_nbytes: u64,           // 0x90: 64B aligned
    pub sec2_cpu_offset: u64,           // 0x98: 64B aligned
    pub sec2_cpu_nbytes: u64,           // 0xA0: 64B aligned
    pub total_file_nbytes: u64,         // 0xA8: 64B aligned == file length
    pub sec1_gpu_embed_nbytes: u64,     // 0xB0: 64B aligned size of embed_tokens prefix in Sec 1
    pub mlp_scales_total_nbytes: u64,   // 0xB8: sum of padded_nbytes of all MLP scales for CPU copy
    pub reserved_zero: [u8; 64],        // 0xC0..0x100: zero-filled
}
// Compile-time check: const _: () = assert!(std::mem::size_of::<BsplitHeader>() == 256);
```

### 2.2 `BsplitTensorEntry` (64 bytes per tensor)

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BsplitTensorEntry {
    pub layer_idx: u32,       // 0x00: 0xFFFF_FFFF for global tensors, else 0..n_layers-1
    pub kind: u32,            // 0x04: TensorKind enum
    pub dtype: u32,           // 0x08: TensorDtype enum
    pub section: u32,         // 0x0C: 1 = GPU Section 1, 2 = CPU Section 2
    pub rows: u32,            // 0x10: M (output dim / rows)
    pub cols: u32,            // 0x14: N (input dim / cols; 1 for 1D vectors)
    pub flags: u32,           // 0x18: bit0 = FWHT64_ROTATED, bit1 = CLIPPED
    pub reserved: u32,        // 0x1C: 0
    pub file_offset: u64,     // 0x20: absolute file byte offset (64B aligned)
    pub section_offset: u64,  // 0x28: byte offset within Section 1 or Section 2 (64B aligned)
    pub nbytes: u64,          // 0x30: exact payload bytes
    pub padded_nbytes: u64,   // 0x38: align64(nbytes)
}
// Compile-time check: const _: () = assert!(std::mem::size_of::<BsplitTensorEntry>() == 64);
```

### 2.3 Enumerations

**`TensorDtype`:**
| Value | Name | Payload Layout (`G = cols / 64`) | Bytes per 64 Weights |
|---:|---|---|---:|
| `0` | `F32` | Contiguous `f32[rows * cols]` | — (4 B/elem) |
| `1` | `F16` | Contiguous IEEE-754 `f16[rows * cols]` | — (2 B/elem) |
| `2` | `Q8_G64_DATA` | Contiguous `i8[rows, cols]` (`w = s_g * q_i8`) | 64 B |
| `3` | `Q4_G64_DATA` | Packed 4-bit `u8[rows, G, 32]` (see §3.1) | 32 B |
| `4` | `W2_MSB_G64_DATA` | Packed 2-bit MSB `u8[rows, G, 16]` (see §3.2) | 16 B |
| `5` | `W2_LSB_G64_DATA` | Packed 2-bit LSB `u8[rows, G, 16]` (see §3.2) | 16 B |
| `6` | `SCALES_F16` | Contiguous `f16[rows, G]` (`s_g`) | 2 B |
| `7` | `ZEROS_F16` | Contiguous `f16[rows, G]` (`z_g`, `ASYM16_G64` only) | 2 B |

**`TensorKind`:**
- Global (`layer_idx = 0xFFFF_FFFF`): `1=EMBED_DATA`, `2=EMBED_SCALES`, `3=EMBED_ZEROS`, `4=LM_HEAD_DATA`, `5=LM_HEAD_SCALES`, `6=LM_HEAD_ZEROS`, `7=FINAL_NORM`
- Per-Layer (`layer_idx = 0..n_layers-1`):
  - Norms: `10=INPUT_LAYERNORM`, `11=POST_ATTN_LAYERNORM`
  - Attention: `20=ATTN_Q_DATA`, `21=ATTN_Q_SCALES`, `22=ATTN_Q_ZEROS`, `23=ATTN_Q_BIAS`, `24=ATTN_K_DATA`, `25=ATTN_K_SCALES`, `26=ATTN_K_ZEROS`, `27=ATTN_K_BIAS`, `28=ATTN_V_DATA`, `29=ATTN_V_SCALES`, `30=ATTN_V_ZEROS`, `31=ATTN_V_BIAS`, `32=ATTN_O_DATA`, `33=ATTN_O_SCALES`, `34=ATTN_O_ZEROS`, `35=ATTN_O_BIAS`
  - Split MLP: `40=MLP_GATE_MSB`, `41=MLP_GATE_SCALES`, `42=MLP_GATE_ZEROS`, `43=MLP_GATE_LSB` (Sec 2), `44=MLP_UP_MSB`, `45=MLP_UP_SCALES`, `46=MLP_UP_ZEROS`, `47=MLP_UP_LSB` (Sec 2), `48=MLP_DOWN_MSB`, `49=MLP_DOWN_SCALES`, `50=MLP_DOWN_ZEROS`, `51=MLP_DOWN_LSB` (Sec 2)

---

## 3. Exact Quantization Math & Bit-Packing (Matches CUDA `__dp4a` & AVX-VNNI `vpdpbusd` Byte-for-Byte!)

All matrix weights $W \in \mathbb{R}^{M \times N}$ are quantized along the contiguous input axis $N$ in groups of `group_size = 64` ($G = N / 64$).

### 3.1 4-Bit Packing (`Q4_G64_DATA`, 32 bytes per 64 weights)
For a group of 64 quantized unsigned 4-bit integers $q[0..64] \in \{0, \dots, 15\}$:
```c
for (int j = 0; j < 32; ++j) {
    w4_bytes[j] = (q[j] & 0x0F) | ((q[j + 32] & 0x0F) << 4);
}
```
- Low nibble = elements `0..31`; High nibble = elements `32..63`.
- Matches `pack_group64` in `exp2_bench/src/main.rs` and `cuda_kernels.cu` verbatim!

### 3.2 2-Bit Vertical Bit-Plane Packing (`W2_MSB_G64_DATA` & `W2_LSB_G64_DATA`, 16 bytes per 64 weights)
Let $q_{\text{hi}}[i] = (q[i] \gg 2) \,\&\, 3 \in \{0,1,2,3\}$ and $q_{\text{lo}}[i] = q[i] \,\&\, 3 \in \{0,1,2,3\}$.  
For each group of 64 weights (16 bytes = 1 CUDA `uint4` = 1 AVX2 `__m128i`):
```c
for (int j = 0; j < 16; ++j) {
    w_msb_bytes[j] =  q_hi[j]
                   | (q_hi[j + 16] << 2)
                   | (q_hi[j + 32] << 4)
                   | (q_hi[j + 48] << 6);

    w_lsb_bytes[j] =  q_lo[j]
                   | (q_lo[j + 16] << 2)
                   | (q_lo[j + 32] << 4)
                   | (q_lo[j + 48] << 6);
}
```
- **CUDA `sm_75` (`__dp4a`)**: Single 128-bit coalesced load `uint4 wv = w_row[g]`, 4 shifts `p = 0..3` (`(wv.{x,y,z,w} >> (2*p)) & 0x03030303u`) directly feed `__dp4a` against `Xq8[p*16 .. p*16+15]`.
- **Intel AVX-VNNI (`{vex} vpdpbusd`)**: Single `vbroadcasti128` + 2 `vpsrlvd` (`[0,0,0,0,2,2,2,2]` and `[4,4,4,4,6,6,6,6]`) + `& 0x03` unpacks all 64 2-bit weights into two 32-byte `u8` vectors in 5 instructions (zero LUT, zero Port-5 bottleneck).

### 3.3 Exact Dequantization & Zero-Drift Algebraic Split Identity

Let $s_g = \mathrm{fp32}(\mathrm{fp16}(s))$ and (in `ASYM16_G64`) $z_g = \mathrm{fp32}(\mathrm{fp16}(z))$.  
With group-64 Q8_0 quantized activations $x_j \approx s_x \cdot x_{q8,j}$ and $\text{sum\_x} = \sum_{j=0}^{63} x_{q8,j}$:

1. **`quant_mode = 0` (`SYM16_G64`, single FP16 scale `s_g`, ZERO `z_g`):**
   - Offline (for split MLP, `clip = 0.88`; for Attn/Emb/LM, `clip = 1.0`):
     $s_g = \mathrm{fp16}(\max_j |w_j| \cdot \text{clip} / 7.5)$, $q_j = \operatorname{clip}(\lfloor w_j / s_g + 8.0 \rfloor, 0, 15)$
   - Exact algebraic identities:
     - $W_4 = s_g (q - 7.5) \implies s_g s_x (\text{dot}(q, x_{q8}) - 7.5\,\text{sum\_x})$
     - $W_{\text{MSB}} = s_g (4 q_{\text{hi}} - 6.0) \implies s_g s_x (4\,\text{dot}(q_{\text{hi}}, x_{q8}) - 6.0\,\text{sum\_x})$
     - $W_{\text{LSB}} = s_g (q_{\text{lo}} - 1.5) \implies s_g s_x (\text{dot}(q_{\text{lo}}, x_{q8}) - 1.5\,\text{sum\_x})$
     - **Sum:** $W_{\text{MSB}} + W_{\text{LSB}} = s_g (4 q_{\text{hi}} + q_{\text{lo}} - 7.5) \equiv W_4$ identically!

2. **`quant_mode = 1` (`ASYM16_G64`, DEFAULT — matches Exp 3 Config 3b `clip=0.88`, 68.6% acceptance / 9.87 dB MSB SQNR!):**
   - Offline: $\text{mid} = \frac{1}{2}(w_{\max} + w_{\min})$, $\text{half} = \frac{1}{2}(w_{\max} - w_{\min}) \cdot \text{clip}$,
     $z_g = \mathrm{fp16}(\text{mid} - \text{half})$, $s_g = \mathrm{fp16}((2 \cdot \text{half}) / 15.0)$,
     $q_j = \operatorname{clip}(\operatorname{round}((w_j - z_g) / s_g), 0, 15)$
   - Exact algebraic identities (note: raw $z_g$ is stored in FP16 and $+1.5 s_g$ is added in FP32 register on GPU to prevent FP16 rounding drift!):
     - $W_4 = s_g q + z_g \implies s_x (s_g\,\text{dot}(q, x_{q8}) + z_g\,\text{sum\_x})$
     - $W_{\text{MSB}} = s_g (4 q_{\text{hi}} + 1.5) + z_g \implies s_x (s_g (4\,\text{dot}(q_{\text{hi}}, x_{q8}) + 1.5\,\text{sum\_x}) + z_g\,\text{sum\_x})$
     - $W_{\text{LSB}} = s_g (q_{\text{lo}} - 1.5) \implies s_g s_x (\text{dot}(q_{\text{lo}}, x_{q8}) - 1.5\,\text{sum\_x})$
     - **CRITICAL HARDWARE WIN:** $W_{\text{LSB}}$ is **100% independent of $z_g$**! The CPU DDR4 AVX-VNNI `W_LSB` kernel and DDR4 footprint are **byte-for-byte identical** across `SYM16_G64` and `ASYM16_G64`!

---

## 4. Qwen2.5 Architecture & SwiGLU FWHT-64 Fusion Rules

1. **Attention Biases (`flags & 0x2 != 0`):** Qwen2.5 has FP32 biases on `q_proj`, `k_proj`, `v_proj` (`ATTN_{Q,K,V}_BIAS`) and NO bias on `o_proj` or MLP. Add bias immediately after the Q4 GEMV/GEMM output before RoPE.
2. **Tied vs Untied Embeddings (`flags & 0x1`):**
   - `Qwen2.5-0.5B` & `Qwen2.5-3B`: `tie_word_embeddings = 1` (`LM_HEAD_*` omitted; reuse `EMBED_*` on GPU for LM head).
   - `Qwen2.5-14B`: `tie_word_embeddings = 0` (`LM_HEAD_*` present as separate tensors; `EMBED_*` sits at offset 0 of Section 1 so the loader may optionally keep `EMBED_*` in CPU RAM to save 394–418 MiB VRAM!).
3. **SwiGLU MLP FWHT-64 Fusion (Only 2 FWHT-64 transforms per layer!):**
   - Offline during conversion: $W'_{\text{gate}} = W_{\text{gate}} H_{64}$, $W'_{\text{up}} = W_{\text{up}} H_{64}$, $W'_{\text{down}} = W_{\text{down}} H_{64}$ (all `hidden_size` and `intermediate_size` across 0.5B/3B/14B are exact multiples of 64!).
   - At runtime (Draft `K=1` or Verify `K+1`):
     1. Compute `x_rot = FWHT64(x_norm)` **ONCE** — feeds **BOTH** `gate_proj` and `up_proj` (and since `GATE_MSB` and `UP_MSB` are stored back-to-back with zero padding, they can even be launched as a single fused `[2*inter, hidden]` GEMM!).
     2. Compute `act = SiLU(gate) * up`.
     3. Compute `act_rot = FWHT64(act)` **ONCE** — feeds `down_proj` (`W_MSB` on GPU + `W_LSB` on CPU during verify).
     - Exact orthogonality $H_{64} H_{64}^T = I_{64}$ guarantees $(W H_{64})(H_{64}^T x) = W x$ with **zero inverse FWHT needed** on the output!

---

## 5. Exact Memory Footprints: `BSPLIT v1` vs `llama.cpp` on RTX 2060 Super (8 GiB VRAM) + 32 GiB DDR4

| Model | Hyperparams (`L / H / I / Q:KV`) | `llama.cpp` GGUF `Q4_K_M` (HF exact) | `BSPLIT v1` Mode | GPU VRAM Weights | GPU + 4K FP16 KV | CPU DDR4 RAM (`W_LSB` + `s_g`) | Disk `.bsplit` | Fits 8 GiB VRAM (100% of Layers)? |
|---|---|---:|---|---:|---:|---:|---:|---|
| **Qwen2.5-14B-Instruct** (14.77B, MLP 69.0%) | `48 / 5120 / 13824 / 40:8` (`5120=64×80`, `13824=64×216`) | **8.371 GiB** (8,571.7 MiB) — *overflows 8 GiB, ~26–38% CPU offload!* | `ASYM16_G64` (GPU Q4 emb) | **5,496.0 MiB (5.367 GiB)** | **6.117 GiB** | 2,733.8 MiB (2.670 GiB) | 7.740 GiB | **YES** (1.88 GiB free) |
| **Qwen2.5-14B-Instruct** | *(same; untied embed in CPU RAM)* | *(Q4_0 = 7.933 GiB, still overflows!)* | `ASYM16_G64` (CPU Q4 emb) | **5,078.4 MiB (4.959 GiB)** | **5.709 GiB** | 3,151.4 MiB (3.078 GiB) | 7.740 GiB | **YES** (fits **8K KV** = 6.46 GiB!) |
| **Qwen2.5-14B-Instruct** | *(same; zero-`z` SYM16)* | — | `SYM16_G64` (GPU Q4 emb) | **5,055.9 MiB (4.937 GiB)** | **5.687 GiB** | 2,733.8 MiB (2.670 GiB) | 7.310 GiB | **YES** (2.31 GiB free) |
| **Qwen2.5-14B-Instruct** | *(same; Q8 emb+LM head)* | — | `ASYM16_G64` (Q8 emb/LM) | **6,192.1 MiB (6.047 GiB)** | **6.797 GiB** | 2,733.8 MiB (2.670 GiB) | 8.420 GiB | **YES** (`<= 6.5 GiB` weights) |
| **Qwen2.5-3B-Instruct** (3.09B, MLP 78.9%) | `36 / 2048 / 11008 / 16:2` (`2048=64×32`, `11008=64×172`) | 1.960 GiB (2,007.4 MiB) | `ASYM16_G64` (tied Q4) | **1,075.7 MiB (1.051 GiB)** | **1.191 GiB** | 653.1 MiB (0.638 GiB) | 1.617 GiB | **YES** (fast bring-up) |
| **Qwen2.5-0.5B-Instruct** (0.49B, MLP 63.5%) | `24 / 896 / 4864 / 14:2` (`896=64×14`, `4864=64×76`) | 0.458 GiB (468.6 MiB) | `ASYM16_G64` (tied Q4) | **190.4 MiB (0.186 GiB)** | **0.233 GiB** | 84.2 MiB (0.082 GiB) | 0.259 GiB | **YES** (verified local test!) |

### Exact Per-Component Breakdown for `Qwen2.5-14B-Instruct` (`ASYM16_G64`, GPU Q4 Embed)
- **Section 1 (GPU VRAM = 5,496.0 MiB / 5.367 GiB):**
  - `embed_tokens` Q4_G64 (`[152064, 5120]`): **417.65 MiB** *(optional CPU keep saves 417.65 MiB -> 4.959 GiB VRAM!)*
  - `lm_head` Q4_G64 (`[152064, 5120]`): **417.65 MiB**
  - All 48× Attention `q/k/v/o` Q4_G64: **1,620.00 MiB**
  - All 48× Attention `q/k/v` F32 biases: **1.31 MiB**
  - All 97× RMSNorm F32 vectors: **1.89 MiB**
  - All 48× MLP `W_MSB` 2-bit packed: **2,430.00 MiB**
  - All 48× MLP `scales` FP16 (`s_g`): **303.75 MiB**
  - All 48× MLP `zeros` FP16 (`z_g`): **303.75 MiB** *(0.00 MiB in `SYM16_G64`)*
- **Section 2 + Scales (CPU DDR4 RAM = 2,733.75 MiB / 2.670 GiB, 8.3% of 32 GiB RAM):**
  - All 48× MLP `W_LSB` 2-bit packed: **2,430.00 MiB**
  - CPU copy of MLP `scales` FP16 (`s_g`): **303.75 MiB**
- **FP16 KV Cache (`48 layers × 2 × 1024 × 2 B`):** `2K ctx = 384.0 MiB`, `4K ctx = 768.0 MiB`, `8K ctx = 1,536.0 MiB`.
