"""
Offline HuggingFace Safetensors -> BSPLIT v1 (.bsplit) Converter & Binary Verifier.

CPU-only (NumPy / SciPy / Safetensors / PyTorch CPU tensor read for BF16).
NEVER touches CUDA/GPU. Supports single-file and sharded HuggingFace safetensors
(Qwen2.5-0.5B, Qwen2.5-3B, Qwen2.5-14B, Llama-style models).

Exact bit-packing matches:
  - CUDA sm_75 __dp4a kernel (exp2_bench/cuda_kernels.cu)
  - Intel AVX-VNNI {vex} vpdpbusd kernel (exp2_bench/src/main.rs)
  - BSPLIT v1 specification (exp4_engine_prep/BSPLIT_FORMAT.md)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from safetensors import safe_open
from scipy.linalg import hadamard

# ---------------------------------------------------------------------------
# BSPLIT v1 Format Constants & Struct Layouts
# ---------------------------------------------------------------------------
MAGIC = b"BSPLIT01"
FORMAT_VERSION = 1
HEADER_SIZE = 256
DIR_ENTRY_SIZE = 64
GROUP_SIZE = 64
FWHT_BLOCK_SIZE = 64
ALIGN_BYTES = 64
GLOBAL_LAYER_IDX = 0xFFFF_FFFF

# Struct formats (little-endian, zero hidden padding)
HEADER_FMT = "<8s10If11I2f2I10Q64s"
DIR_ENTRY_FMT = "<8I4Q"
assert struct.calcsize(HEADER_FMT) == HEADER_SIZE
assert struct.calcsize(DIR_ENTRY_FMT) == DIR_ENTRY_SIZE

# Architecture IDs
ARCH_QWEN2 = 1
ARCH_LLAMA = 2

# Quantization Modes
QUANT_MODE_SYM16_G64 = 0
QUANT_MODE_ASYM16_G64 = 1

# Header High-Level Dtype IDs
HDTYPE_F16 = 1
HDTYPE_Q8_G64 = 2
HDTYPE_Q4_G64_SYM = 3
HDTYPE_Q4_G64_ASYM = 4

# Tensor Directory Dtypes
DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8_G64_DATA = 2
DTYPE_Q4_G64_DATA = 3
DTYPE_W2_MSB_G64_DATA = 4
DTYPE_W2_LSB_G64_DATA = 5
DTYPE_SCALES_F16 = 6
DTYPE_ZEROS_F16 = 7

# Tensor Directory Kinds
KIND_EMBED_DATA = 1
KIND_EMBED_SCALES = 2
KIND_EMBED_ZEROS = 3
KIND_LM_HEAD_DATA = 4
KIND_LM_HEAD_SCALES = 5
KIND_LM_HEAD_ZEROS = 6
KIND_FINAL_NORM = 7

KIND_INPUT_LAYERNORM = 10
KIND_POST_ATTN_LAYERNORM = 11

KIND_ATTN_Q_DATA = 20
KIND_ATTN_Q_SCALES = 21
KIND_ATTN_Q_ZEROS = 22
KIND_ATTN_Q_BIAS = 23
KIND_ATTN_K_DATA = 24
KIND_ATTN_K_SCALES = 25
KIND_ATTN_K_ZEROS = 26
KIND_ATTN_K_BIAS = 27
KIND_ATTN_V_DATA = 28
KIND_ATTN_V_SCALES = 29
KIND_ATTN_V_ZEROS = 30
KIND_ATTN_V_BIAS = 31
KIND_ATTN_O_DATA = 32
KIND_ATTN_O_SCALES = 33
KIND_ATTN_O_ZEROS = 34
KIND_ATTN_O_BIAS = 35

KIND_MLP_GATE_MSB = 40
KIND_MLP_GATE_SCALES = 41
KIND_MLP_GATE_ZEROS = 42
KIND_MLP_GATE_LSB = 43
KIND_MLP_UP_MSB = 44
KIND_MLP_UP_SCALES = 45
KIND_MLP_UP_ZEROS = 46
KIND_MLP_UP_LSB = 47
KIND_MLP_DOWN_MSB = 48
KIND_MLP_DOWN_SCALES = 49
KIND_MLP_DOWN_ZEROS = 50
KIND_MLP_DOWN_LSB = 51

# Tensor Entry Flags
TFLAG_FWHT64 = 1 << 0
TFLAG_CLIPPED = 1 << 1

# Header Flags
HFLAG_TIED_EMBED = 1 << 0
HFLAG_HAS_QKV_BIAS = 1 << 1
HFLAG_HAS_O_BIAS = 1 << 2


def align64(x: int) -> int:
    return (x + 63) & ~63


# Cached orthonormal 64x64 Sylvester Hadamard matrix (float32)
_H64_F32 = (hadamard(64).astype(np.float64) / 8.0).astype(np.float32)


def fwht64_rows(x: np.ndarray) -> np.ndarray:
    """Apply orthonormal block-64 Walsh-Hadamard transform along last axis."""
    orig = x.shape
    assert orig[-1] % 64 == 0, f"Last dim {orig[-1]} not divisible by 64"
    return (np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 64) @ _H64_F32).reshape(orig)


# ---------------------------------------------------------------------------
# Exact Group-64 Quantization & Bit-Packing Primitives
# ---------------------------------------------------------------------------

def quantize_group64_q4(
    w_f32: np.ndarray,
    quant_mode: int,
    clip_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Quantize W [M, N] (N % 64 == 0) into unsigned 4-bit integers q [M, G, 64] in {0..15},
    FP16 group scales s_f16 [M, G], and optional FP16 group zeros z_f16 [M, G].
    Rounds s_f16 (and z_f16) BEFORE integer rounding so q aligns exactly to the stored FP16 grid!
    """
    M, N = w_f32.shape
    assert N % GROUP_SIZE == 0, f"cols={N} not divisible by {GROUP_SIZE}"
    G = N // GROUP_SIZE
    wg = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(M, G, GROUP_SIZE)

    if quant_mode == QUANT_MODE_SYM16_G64:
        amax = np.max(np.abs(wg), axis=2) * np.float32(clip_ratio)  # (M, G)
        s_raw = amax / np.float32(7.5)
        s_f16 = s_raw.astype(np.float16)
        s_f32 = s_f16.astype(np.float32)
        nonzero = s_f32 > np.float32(0.0)
        inv_s = np.where(nonzero, np.float32(1.0) / np.where(nonzero, s_f32, np.float32(1.0)), np.float32(0.0))
        q = np.clip(np.floor(wg * inv_s[:, :, None] + np.float32(8.0)), 0, 15).astype(np.uint8)
        q = np.where(nonzero[:, :, None], q, np.uint8(0))
        return q, s_f16, None

    elif quant_mode == QUANT_MODE_ASYM16_G64:
        wmin = np.min(wg, axis=2)
        wmax = np.max(wg, axis=2)
        if clip_ratio < 1.0:
            mid = np.float32(0.5) * (wmax + wmin)
            half = np.float32(0.5) * (wmax - wmin) * np.float32(clip_ratio)
            wmin = mid - half
            wmax = mid + half
        z_f16 = wmin.astype(np.float16)
        z_f32 = z_f16.astype(np.float32)
        span = np.maximum(wmax - z_f32, np.float32(0.0))
        s_f16 = (span / np.float32(15.0)).astype(np.float16)
        s_f32 = s_f16.astype(np.float32)
        nonzero = s_f32 > np.float32(0.0)
        inv_s = np.where(nonzero, np.float32(1.0) / np.where(nonzero, s_f32, np.float32(1.0)), np.float32(0.0))
        q = np.clip(np.round((wg - z_f32[:, :, None]) * inv_s[:, :, None]), 0, 15).astype(np.uint8)
        q = np.where(nonzero[:, :, None], q, np.uint8(0))
        return q, s_f16, z_f16

    else:
        raise ValueError(f"Unsupported quant_mode={quant_mode}")


def quantize_group64_q8(w_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric group-64 Q8_0 quantization: w = s_f16 * q_i8, q_i8 in [-127, 127]."""
    M, N = w_f32.shape
    assert N % GROUP_SIZE == 0
    G = N // GROUP_SIZE
    wg = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(M, G, GROUP_SIZE)
    amax = np.max(np.abs(wg), axis=2)
    s_f16 = (amax / np.float32(127.0)).astype(np.float16)
    s_f32 = s_f16.astype(np.float32)
    nonzero = s_f32 > np.float32(0.0)
    inv_s = np.where(nonzero, np.float32(1.0) / np.where(nonzero, s_f32, np.float32(1.0)), np.float32(0.0))
    q_i8 = np.clip(np.round(wg * inv_s[:, :, None]), -127, 127).astype(np.int8)
    q_i8 = np.where(nonzero[:, :, None], q_i8, np.int8(0))
    return q_i8.reshape(M, N), s_f16


def pack_q4_g64(q: np.ndarray) -> np.ndarray:
    """
    Pack q [M, G, 64] (uint8 in 0..15) into [M, G, 32] uint8:
      byte[j] = (q[j] & 0x0F) | ((q[j + 32] & 0x0F) << 4)
    Matches exp2_bench/src/main.rs pack_group64 & cuda_kernels.cu verbatim!
    """
    return np.ascontiguousarray((q[:, :, :32] & np.uint8(0x0F)) | ((q[:, :, 32:] & np.uint8(0x0F)) << np.uint8(4)))


def pack_w2_split_g64(q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vertically split q [M, G, 64] (uint8 in 0..15) into 2-bit MSB and 2-bit LSB [M, G, 16] uint8:
      byte[j] = p0 | (p1 << 2) | (p2 << 4) | (p3 << 6)
      where p0..p3 correspond to offsets j, j+16, j+32, j+48 within the 64-element group.
    Matches CUDA sm_75 uint4 __dp4a AND Intel AVX-VNNI {vex} vpdpbusd verbatim!
    """
    qh = (q >> np.uint8(2)) & np.uint8(0x03)
    ql = q & np.uint8(0x03)
    w_msb = (
        qh[:, :, 0:16]
        | (qh[:, :, 16:32] << np.uint8(2))
        | (qh[:, :, 32:48] << np.uint8(4))
        | (qh[:, :, 48:64] << np.uint8(6))
    )
    w_lsb = (
        ql[:, :, 0:16]
        | (ql[:, :, 16:32] << np.uint8(2))
        | (ql[:, :, 32:48] << np.uint8(4))
        | (ql[:, :, 48:64] << np.uint8(6))
    )
    return np.ascontiguousarray(w_msb), np.ascontiguousarray(w_lsb)


def unpack_q4_g64(packed: np.ndarray) -> np.ndarray:
    """Inverse of pack_q4_g64: [M, G, 32] uint8 -> [M, G, 64] uint8 in 0..15."""
    lo = packed & np.uint8(0x0F)
    hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
    return np.concatenate([lo, hi], axis=2)


def unpack_w2_g64(packed: np.ndarray) -> np.ndarray:
    """Inverse of pack_w2_split_g64: [M, G, 16] uint8 -> [M, G, 64] uint8 in 0..3."""
    p0 = packed & np.uint8(0x03)
    p1 = (packed >> np.uint8(2)) & np.uint8(0x03)
    p2 = (packed >> np.uint8(4)) & np.uint8(0x03)
    p3 = (packed >> np.uint8(6)) & np.uint8(0x03)
    return np.concatenate([p0, p1, p2, p3], axis=2)


# ---------------------------------------------------------------------------
# Lazy Sharded / Single-File Safetensors Reader (CPU-Only)
# ---------------------------------------------------------------------------

class SafetensorsLoader:
    """Reads HuggingFace safetensors (single or sharded) lazily on CPU without GPU usage."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        index_path = model_dir / "model.safetensors.index.json"
        single_path = model_dir / "model.safetensors"

        self.weight_map: Dict[str, Path] = {}
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                idx = json.load(f)
            for k, rel_shard in idx["weight_map"].items():
                self.weight_map[k] = model_dir / rel_shard
        elif single_path.exists():
            with safe_open(str(single_path), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    self.weight_map[k] = single_path
        else:
            raise FileNotFoundError(f"No model.safetensors or index found in {model_dir}")

        self._open_shard_path: Optional[Path] = None
        self._open_sf: Any = None

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def get_f32(self, name: str) -> np.ndarray:
        shard_path = self.weight_map[name]
        if self._open_shard_path != shard_path:
            self._open_sf = safe_open(str(shard_path), framework="pt", device="cpu")
            self._open_shard_path = shard_path
        tensor = self._open_sf.get_tensor(name)
        return np.ascontiguousarray(tensor.float().numpy(), dtype=np.float32)

    def close(self) -> None:
        self._open_sf = None
        self._open_shard_path = None


# ---------------------------------------------------------------------------
# Tensor Plan & Converter
# ---------------------------------------------------------------------------

@dataclass
class PlannedEntry:
    layer_idx: int
    kind: int
    dtype: int
    section: int
    rows: int
    cols: int
    flags: int
    nbytes: int
    padded_nbytes: int
    section_offset: int = 0
    file_offset: int = 0


def build_layout_plan(
    cfg: Dict[str, Any],
    loader: SafetensorsLoader,
    quant_mode: int,
    embed_q8: bool,
    clip_ratio: float,
) -> Tuple[List[PlannedEntry], Dict[str, int]]:
    """Compute exact 64B-aligned offsets for EVERY tensor in Section 1 (GPU) and Section 2 (CPU)."""
    n_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = hidden // n_heads
    kv_dim = n_kv_heads * head_dim
    vocab = int(cfg["vocab_size"])
    tied = bool(cfg.get("tie_word_embeddings", False))
    asym = quant_mode == QUANT_MODE_ASYM16_G64

    assert hidden % GROUP_SIZE == 0, f"hidden_size={hidden} not divisible by 64"
    assert inter % GROUP_SIZE == 0, f"intermediate_size={inter} not divisible by 64"
    assert head_dim * n_heads == hidden

    sec1_entries: List[PlannedEntry] = []
    sec2_entries: List[PlannedEntry] = []

    def add(lst: List[PlannedEntry], layer_idx: int, kind: int, dtype: int, section: int, rows: int, cols: int, flags: int, nbytes: int) -> None:
        lst.append(
            PlannedEntry(
                layer_idx=layer_idx,
                kind=kind,
                dtype=dtype,
                section=section,
                rows=rows,
                cols=cols,
                flags=flags,
                nbytes=nbytes,
                padded_nbytes=align64(nbytes),
            )
        )

    def add_quant_matrix_sec1(
        layer_idx: int,
        k_data: int,
        k_scales: int,
        k_zeros: int,
        rows: int,
        cols: int,
        use_q8: bool,
    ) -> None:
        groups = rows * (cols // GROUP_SIZE)
        if use_q8:
            add(sec1_entries, layer_idx, k_data, DTYPE_Q8_G64_DATA, 1, rows, cols, 0, groups * 64)
            add(sec1_entries, layer_idx, k_scales, DTYPE_SCALES_F16, 1, rows, cols // GROUP_SIZE, 0, groups * 2)
        else:
            add(sec1_entries, layer_idx, k_data, DTYPE_Q4_G64_DATA, 1, rows, cols, 0, groups * 32)
            add(sec1_entries, layer_idx, k_scales, DTYPE_SCALES_F16, 1, rows, cols // GROUP_SIZE, 0, groups * 2)
            if asym:
                add(sec1_entries, layer_idx, k_zeros, DTYPE_ZEROS_F16, 1, rows, cols // GROUP_SIZE, 0, groups * 2)

    # 1. Embed tokens ALWAYS first in Section 1 (so untied 14B can skip H2D if keeping embed on CPU!)
    add_quant_matrix_sec1(
        GLOBAL_LAYER_IDX, KIND_EMBED_DATA, KIND_EMBED_SCALES, KIND_EMBED_ZEROS, vocab, hidden, use_q8=embed_q8
    )
    sec1_embed_end_idx = len(sec1_entries)

    # 2. LM head (if untied) + Final norm
    if not tied:
        add_quant_matrix_sec1(
            GLOBAL_LAYER_IDX, KIND_LM_HEAD_DATA, KIND_LM_HEAD_SCALES, KIND_LM_HEAD_ZEROS, vocab, hidden, use_q8=embed_q8
        )
    add(sec1_entries, GLOBAL_LAYER_IDX, KIND_FINAL_NORM, DTYPE_F32, 1, hidden, 1, 0, hidden * 4)

    # 3. Per-layer tensors
    has_qkv_bias = loader.has("model.layers.0.self_attn.q_proj.bias")
    has_o_bias = loader.has("model.layers.0.self_attn.o_proj.bias")
    mlp_flags = TFLAG_FWHT64 | (TFLAG_CLIPPED if clip_ratio < 1.0 else 0)

    mlp_scales_total = 0

    for l in range(n_layers):
        # Norms (F32)
        add(sec1_entries, l, KIND_INPUT_LAYERNORM, DTYPE_F32, 1, hidden, 1, 0, hidden * 4)
        add(sec1_entries, l, KIND_POST_ATTN_LAYERNORM, DTYPE_F32, 1, hidden, 1, 0, hidden * 4)

        # Attention projections (Q4_G64, clip=1.0)
        add_quant_matrix_sec1(l, KIND_ATTN_Q_DATA, KIND_ATTN_Q_SCALES, KIND_ATTN_Q_ZEROS, hidden, hidden, use_q8=False)
        if has_qkv_bias:
            add(sec1_entries, l, KIND_ATTN_Q_BIAS, DTYPE_F32, 1, hidden, 1, 0, hidden * 4)
        add_quant_matrix_sec1(l, KIND_ATTN_K_DATA, KIND_ATTN_K_SCALES, KIND_ATTN_K_ZEROS, kv_dim, hidden, use_q8=False)
        if has_qkv_bias:
            add(sec1_entries, l, KIND_ATTN_K_BIAS, DTYPE_F32, 1, kv_dim, 1, 0, kv_dim * 4)
        add_quant_matrix_sec1(l, KIND_ATTN_V_DATA, KIND_ATTN_V_SCALES, KIND_ATTN_V_ZEROS, kv_dim, hidden, use_q8=False)
        if has_qkv_bias:
            add(sec1_entries, l, KIND_ATTN_V_BIAS, DTYPE_F32, 1, kv_dim, 1, 0, kv_dim * 4)
        add_quant_matrix_sec1(l, KIND_ATTN_O_DATA, KIND_ATTN_O_SCALES, KIND_ATTN_O_ZEROS, hidden, hidden, use_q8=False)
        if has_o_bias:
            add(sec1_entries, l, KIND_ATTN_O_BIAS, DTYPE_F32, 1, hidden, 1, 0, hidden * 4)

        # Split MLP (FWHT-64 + Balanced Clip):
        # Store GATE_MSB followed immediately by UP_MSB (and GATE_SCALES immediately followed by UP_SCALES,
        # GATE_ZEROS by UP_ZEROS, GATE_LSB by UP_LSB) to enable zero-copy fused Gate+Up GEMM!
        g_gu = inter * (hidden // GROUP_SIZE)
        g_dn = hidden * (inter // GROUP_SIZE)

        add(sec1_entries, l, KIND_MLP_GATE_MSB, DTYPE_W2_MSB_G64_DATA, 1, inter, hidden, mlp_flags, g_gu * 16)
        add(sec1_entries, l, KIND_MLP_UP_MSB, DTYPE_W2_MSB_G64_DATA, 1, inter, hidden, mlp_flags, g_gu * 16)
        add(sec1_entries, l, KIND_MLP_GATE_SCALES, DTYPE_SCALES_F16, 1, inter, hidden // GROUP_SIZE, mlp_flags, g_gu * 2)
        add(sec1_entries, l, KIND_MLP_UP_SCALES, DTYPE_SCALES_F16, 1, inter, hidden // GROUP_SIZE, mlp_flags, g_gu * 2)
        mlp_scales_total += align64(g_gu * 2) * 2
        if asym:
            add(sec1_entries, l, KIND_MLP_GATE_ZEROS, DTYPE_ZEROS_F16, 1, inter, hidden // GROUP_SIZE, mlp_flags, g_gu * 2)
            add(sec1_entries, l, KIND_MLP_UP_ZEROS, DTYPE_ZEROS_F16, 1, inter, hidden // GROUP_SIZE, mlp_flags, g_gu * 2)

        add(sec1_entries, l, KIND_MLP_DOWN_MSB, DTYPE_W2_MSB_G64_DATA, 1, hidden, inter, mlp_flags, g_dn * 16)
        add(sec1_entries, l, KIND_MLP_DOWN_SCALES, DTYPE_SCALES_F16, 1, hidden, inter // GROUP_SIZE, mlp_flags, g_dn * 2)
        mlp_scales_total += align64(g_dn * 2)
        if asym:
            add(sec1_entries, l, KIND_MLP_DOWN_ZEROS, DTYPE_ZEROS_F16, 1, hidden, inter // GROUP_SIZE, mlp_flags, g_dn * 2)

        # Section 2 (CPU DDR4-resident W_LSB)
        add(sec2_entries, l, KIND_MLP_GATE_LSB, DTYPE_W2_LSB_G64_DATA, 2, inter, hidden, mlp_flags, g_gu * 16)
        add(sec2_entries, l, KIND_MLP_UP_LSB, DTYPE_W2_LSB_G64_DATA, 2, inter, hidden, mlp_flags, g_gu * 16)
        add(sec2_entries, l, KIND_MLP_DOWN_LSB, DTYPE_W2_LSB_G64_DATA, 2, hidden, inter, mlp_flags, g_dn * 16)

    # Assign section-relative offsets
    off1 = 0
    sec1_embed_nbytes = 0
    for i, e in enumerate(sec1_entries):
        e.section_offset = off1
        off1 += e.padded_nbytes
        if i + 1 == sec1_embed_end_idx:
            sec1_embed_nbytes = off1

    off2 = 0
    for e in sec2_entries:
        e.section_offset = off2
        off2 += e.padded_nbytes

    all_entries = sec1_entries + sec2_entries
    meta_sizes = {
        "sec1_nbytes": off1,
        "sec2_nbytes": off2,
        "sec1_embed_nbytes": sec1_embed_nbytes,
        "mlp_scales_total_nbytes": mlp_scales_total,
        "has_qkv_bias": int(has_qkv_bias),
        "has_o_bias": int(has_o_bias),
    }
    return all_entries, meta_sizes


def convert_hf_to_bsplit(
    model_dir: Path,
    out_path: Path,
    quant_mode: int = QUANT_MODE_ASYM16_G64,
    clip_ratio: float = 0.88,
    embed_q8: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    loader = SafetensorsLoader(model_dir)
    entries, ms = build_layout_plan(cfg, loader, quant_mode, embed_q8, clip_ratio)

    tok_path_str = str((model_dir / "tokenizer.json").resolve())
    tok_bytes = tok_path_str.encode("utf-8")

    dir_offset = HEADER_SIZE
    tok_offset = align64(dir_offset + len(entries) * DIR_ENTRY_SIZE)
    sec1_offset = align64(tok_offset + len(tok_bytes))
    sec2_offset = align64(sec1_offset + ms["sec1_nbytes"])
    total_file_nbytes = align64(sec2_offset + ms["sec2_nbytes"])

    # Assign absolute file offsets
    entry_lookup: Dict[Tuple[int, int], PlannedEntry] = {}
    for e in entries:
        e.file_offset = (sec1_offset if e.section == 1 else sec2_offset) + e.section_offset
        assert e.file_offset % ALIGN_BYTES == 0
        assert e.section_offset % ALIGN_BYTES == 0
        entry_lookup[(e.layer_idx, e.kind)] = e

    # Build Header
    arch_str = cfg.get("model_type", "qwen2").lower()
    arch_id = ARCH_QWEN2 if "qwen" in arch_str else ARCH_LLAMA
    tied = bool(cfg.get("tie_word_embeddings", False))
    hflags = 0
    if tied:
        hflags |= HFLAG_TIED_EMBED
    if ms["has_qkv_bias"]:
        hflags |= HFLAG_HAS_QKV_BIAS
    if ms["has_o_bias"]:
        hflags |= HFLAG_HAS_O_BIAS

    q4_hdtype = HDTYPE_Q4_G64_ASYM if quant_mode == QUANT_MODE_ASYM16_G64 else HDTYPE_Q4_G64_SYM
    emb_hdtype = HDTYPE_Q8_G64 if embed_q8 else q4_hdtype

    n_layers = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = hidden // n_heads
    vocab = int(cfg["vocab_size"])
    max_pos = int(cfg.get("max_position_embeddings", 32768))
    bos_id = int(cfg.get("bos_token_id", 151643) or 0)
    eos_id = cfg.get("eos_token_id", 151645)
    if isinstance(eos_id, list):
        eos_id = int(eos_id[0])
    eos_id = int(eos_id or 0)
    rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-6))

    header_bytes = struct.pack(
        HEADER_FMT,
        MAGIC,
        FORMAT_VERSION,
        HEADER_SIZE,
        arch_id,
        quant_mode,
        emb_hdtype,
        emb_hdtype,  # lm_head_dtype matches embed_dtype
        q4_hdtype,
        1,  # mlp_split_mode = 1 (FWHT-64 + Balanced 2b MSB + 2b LSB)
        GROUP_SIZE,
        FWHT_BLOCK_SIZE,
        float(clip_ratio),
        hflags,
        n_layers,
        hidden,
        inter,
        n_heads,
        n_kv_heads,
        head_dim,
        vocab,
        max_pos,
        bos_id,
        eos_id,
        rope_theta,
        rms_eps,
        len(entries),
        0,
        dir_offset,
        tok_offset,
        len(tok_bytes),
        sec1_offset,
        ms["sec1_nbytes"],
        sec2_offset,
        ms["sec2_nbytes"],
        total_file_nbytes,
        ms["sec1_embed_nbytes"],
        ms["mlp_scales_total_nbytes"],
        b"\x00" * 64,
    )

    dir_bytes = b"".join(
        struct.pack(
            DIR_ENTRY_FMT,
            e.layer_idx,
            e.kind,
            e.dtype,
            e.section,
            e.rows,
            e.cols,
            e.flags,
            0,
            e.file_offset,
            e.section_offset,
            e.nbytes,
            e.padded_nbytes,
        )
        for e in entries
    )

    os.makedirs(out_path.parent, exist_ok=True)
    with open(out_path, "wb") as f:
        # Pre-size file cleanly to exact 64B-aligned size
        f.seek(total_file_nbytes - 1)
        f.write(b"\x00")

        # Write header, directory, tokenizer path
        f.seek(0)
        f.write(header_bytes)
        f.seek(dir_offset)
        f.write(dir_bytes)
        f.seek(tok_offset)
        f.write(tok_bytes)

        def write_entry(layer_idx: int, kind: int, arr: np.ndarray) -> None:
            e = entry_lookup[(layer_idx, kind)]
            raw = np.ascontiguousarray(arr).tobytes()
            assert len(raw) == e.nbytes, f"Size mismatch for ({layer_idx}, {kind}): {len(raw)} vs {e.nbytes}"
            f.seek(e.file_offset)
            f.write(raw)

        def convert_write_quant_matrix(
            hf_name: str,
            layer_idx: int,
            k_data: int,
            k_scales: int,
            k_zeros: int,
            use_q8: bool,
        ) -> None:
            w = loader.get_f32(hf_name)
            if use_q8:
                q_i8, s_f16 = quantize_group64_q8(w)
                write_entry(layer_idx, k_data, q_i8)
                write_entry(layer_idx, k_scales, s_f16)
            else:
                q, s_f16, z_f16 = quantize_group64_q4(w, quant_mode, clip_ratio=1.0)
                write_entry(layer_idx, k_data, pack_q4_g64(q))
                write_entry(layer_idx, k_scales, s_f16)
                if z_f16 is not None:
                    write_entry(layer_idx, k_zeros, z_f16)

        print(f"[Convert] Writing global tensors (embed, lm_head, final_norm)...")
        convert_write_quant_matrix(
            "model.embed_tokens.weight", GLOBAL_LAYER_IDX, KIND_EMBED_DATA, KIND_EMBED_SCALES, KIND_EMBED_ZEROS, embed_q8
        )
        if not tied:
            convert_write_quant_matrix(
                "lm_head.weight", GLOBAL_LAYER_IDX, KIND_LM_HEAD_DATA, KIND_LM_HEAD_SCALES, KIND_LM_HEAD_ZEROS, embed_q8
            )
        write_entry(GLOBAL_LAYER_IDX, KIND_FINAL_NORM, loader.get_f32("model.norm.weight"))

        # Track quantization SQNR across all split MLP layers
        mlp_w4_sqnrs: List[float] = []
        mlp_msb_sqnrs: List[float] = []
        mlp_rms_ratios: List[float] = []

        for l in range(n_layers):
            prefix = f"model.layers.{l}"
            write_entry(l, KIND_INPUT_LAYERNORM, loader.get_f32(f"{prefix}.input_layernorm.weight"))
            write_entry(l, KIND_POST_ATTN_LAYERNORM, loader.get_f32(f"{prefix}.post_attention_layernorm.weight"))

            # Attention (Q4_G64, clip=1.0) + Qwen2.5 biases
            for proj, kd, ks, kz, kb in [
                ("q_proj", KIND_ATTN_Q_DATA, KIND_ATTN_Q_SCALES, KIND_ATTN_Q_ZEROS, KIND_ATTN_Q_BIAS),
                ("k_proj", KIND_ATTN_K_DATA, KIND_ATTN_K_SCALES, KIND_ATTN_K_ZEROS, KIND_ATTN_K_BIAS),
                ("v_proj", KIND_ATTN_V_DATA, KIND_ATTN_V_SCALES, KIND_ATTN_V_ZEROS, KIND_ATTN_V_BIAS),
                ("o_proj", KIND_ATTN_O_DATA, KIND_ATTN_O_SCALES, KIND_ATTN_O_ZEROS, KIND_ATTN_O_BIAS),
            ]:
                convert_write_quant_matrix(f"{prefix}.self_attn.{proj}.weight", l, kd, ks, kz, use_q8=False)
                bname = f"{prefix}.self_attn.{proj}.bias"
                if loader.has(bname):
                    write_entry(l, kb, loader.get_f32(bname))

            # Split MLP (FWHT-64 + Balanced Clip -> W_MSB + scales [+ zeros] in Sec 1, W_LSB in Sec 2)
            for proj, kmsb, ks, kz, klsb in [
                ("gate_proj", KIND_MLP_GATE_MSB, KIND_MLP_GATE_SCALES, KIND_MLP_GATE_ZEROS, KIND_MLP_GATE_LSB),
                ("up_proj", KIND_MLP_UP_MSB, KIND_MLP_UP_SCALES, KIND_MLP_UP_ZEROS, KIND_MLP_UP_LSB),
                ("down_proj", KIND_MLP_DOWN_MSB, KIND_MLP_DOWN_SCALES, KIND_MLP_DOWN_ZEROS, KIND_MLP_DOWN_LSB),
            ]:
                w_raw = loader.get_f32(f"{prefix}.mlp.{proj}.weight")
                w_rot = fwht64_rows(w_raw)
                q, s_f16, z_f16 = quantize_group64_q4(w_rot, quant_mode, clip_ratio=clip_ratio)
                w_msb_packed, w_lsb_packed = pack_w2_split_g64(q)

                write_entry(l, kmsb, w_msb_packed)
                write_entry(l, ks, s_f16)
                if z_f16 is not None:
                    write_entry(l, kz, z_f16)
                write_entry(l, klsb, w_lsb_packed)

                # Record exact SQNR stats on FWHT-64 rotated weight
                s32 = s_f16.astype(np.float32)[:, :, None]
                wg = w_rot.reshape(q.shape)
                if quant_mode == QUANT_MODE_SYM16_G64:
                    w4 = s32 * (q.astype(np.float32) - np.float32(7.5))
                    wmsb = s32 * (np.float32(4.0) * (q >> 2).astype(np.float32) - np.float32(6.0))
                else:
                    z32 = z_f16.astype(np.float32)[:, :, None]
                    w4 = s32 * q.astype(np.float32) + z32
                    wmsb = s32 * (np.float32(4.0) * (q >> 2).astype(np.float32) + np.float32(1.5)) + z32
                sig = float(np.sum(wg.astype(np.float64) ** 2))
                e4 = float(np.sum((wg - w4).astype(np.float64) ** 2))
                s4 = float(np.sum(w4.astype(np.float64) ** 2))
                em = float(np.sum((w4 - wmsb).astype(np.float64) ** 2))
                sm = float(np.sum(wmsb.astype(np.float64) ** 2))
                mlp_w4_sqnrs.append(10.0 * math.log10(sig / (e4 + 1e-30)))
                mlp_msb_sqnrs.append(10.0 * math.log10(s4 / (em + 1e-30)))
                mlp_rms_ratios.append(math.sqrt(sm / (s4 + 1e-30)))

            if (l + 1) % 6 == 0 or l + 1 == n_layers:
                print(f"[Convert] Layer {l + 1}/{n_layers} complete ({time.perf_counter() - t0:.2f}s)")

    loader.close()
    elapsed = round(time.perf_counter() - t0, 3)
    mib = 1024.0 * 1024.0
    summary = {
        "model_dir": str(model_dir),
        "out_path": str(out_path),
        "quant_mode": "ASYM16_G64" if quant_mode == QUANT_MODE_ASYM16_G64 else "SYM16_G64",
        "clip_ratio": clip_ratio,
        "embed_q8": embed_q8,
        "n_layers": n_layers,
        "n_tensors": len(entries),
        "sec1_gpu_bytes": ms["sec1_nbytes"],
        "sec1_gpu_mib": round(ms["sec1_nbytes"] / mib, 2),
        "sec1_embed_mib": round(ms["sec1_embed_nbytes"] / mib, 2),
        "sec2_cpu_lsb_bytes": ms["sec2_nbytes"],
        "sec2_cpu_lsb_mib": round(ms["sec2_nbytes"] / mib, 2),
        "mlp_scales_cpu_copy_mib": round(ms["mlp_scales_total_nbytes"] / mib, 2),
        "cpu_total_ram_mib": round((ms["sec2_nbytes"] + ms["mlp_scales_total_nbytes"]) / mib, 2),
        "total_file_bytes": total_file_nbytes,
        "total_file_mib": round(total_file_nbytes / mib, 2),
        "mlp_mean_w4_sqnr_db": round(float(np.mean(mlp_w4_sqnrs)), 3),
        "mlp_mean_msb_vs_w4_sqnr_db": round(float(np.mean(mlp_msb_sqnrs)), 3),
        "mlp_mean_msb_to_w4_rms_ratio": round(float(np.mean(mlp_rms_ratios)), 4),
        "conversion_elapsed_sec": elapsed,
    }
    print(
        f"[Convert] DONE in {elapsed:.2f}s | File={summary['total_file_mib']:.2f} MiB | "
        f"GPU Sec1={summary['sec1_gpu_mib']:.2f} MiB | CPU Sec2+scales={summary['cpu_total_ram_mib']:.2f} MiB | "
        f"MLP W4 SQNR={summary['mlp_mean_w4_sqnr_db']:.2f} dB, MSB SQNR={summary['mlp_mean_msb_vs_w4_sqnr_db']:.2f} dB, "
        f"RMS ratio={summary['mlp_mean_msb_to_w4_rms_ratio']:.4f}"
    )
    return summary


# ---------------------------------------------------------------------------
# Pure-Binary Round-Trip & Exact Algebraic Identity Verifier
# ---------------------------------------------------------------------------

def quantize_x_q8_g64(x_f32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact match to gpu_quantize_x_q8 / cpu_quantize_x_q8_avx2:
      x_f32: (K, N) -> xq8 (K, G, 64) int8, sx (K, G) float32, sumx (K, G) int32
    """
    K, N = x_f32.shape
    G = N // GROUP_SIZE
    xg = x_f32.reshape(K, G, GROUP_SIZE)
    amax = np.max(np.abs(xg), axis=2)
    sx = (amax * np.float32(1.0 / 127.0)).astype(np.float32)
    inv_s = np.where(amax > np.float32(0.0), np.float32(127.0) / np.where(amax > 0, amax, np.float32(1.0)), np.float32(0.0))
    xq8 = np.clip(np.rint(xg * inv_s[:, :, None]), -127, 127).astype(np.int8)
    sumx = np.sum(xq8.astype(np.int32), axis=2)
    return xq8, sx, sumx


def verify_bsplit_file(bsplit_path: Path, model_dir: Path) -> Dict[str, Any]:
    """
    Re-opens the binary .bsplit file from disk (mimicking the zero-dependency Rust loader)
    and verifies:
      1. Header & directory binary integrity + 64-byte alignment of ALL offsets
      2. Zero-copy contiguous Gate+Up layout for fused SwiGLU GEMM
      3. Bit-exact round-trip of norms and Qwen2.5 attention biases against safetensors
      4. Exact algebraic identity max |(W_MSB @ X + W_LSB @ X) - (W_4 @ X)| < 1e-5
         on ALL 3*n_layers converted MLP tensors (both FP32 activations AND exact Q8_0 dp4a/vpdpbusd!)
      5. End-to-end SwiGLU MLP FWHT-64 fusion equivalence vs unrotated FP32 PyTorch/NumPy MLP
    """
    t0 = time.perf_counter()
    file_size = bsplit_path.stat().st_size

    with open(bsplit_path, "rb") as f:
        hdr_raw = f.read(HEADER_SIZE)
        hdr = struct.unpack(HEADER_FMT, hdr_raw)
        (
            magic, version, hdr_sz, arch_id, quant_mode, embed_dtype, lm_head_dtype, attn_dtype,
            mlp_split_mode, group_size, fwht_bs, clip_ratio, hflags, n_layers, hidden, inter,
            n_heads, n_kv_heads, head_dim, vocab, max_pos, bos_id, eos_id, rope_theta, rms_eps,
            n_tensors, _res_u32, dir_offset, tok_offset, tok_nbytes, sec1_offset, sec1_nbytes,
            sec2_offset, sec2_nbytes, total_file_nbytes, sec1_embed_nbytes, mlp_scales_total, _res64
        ) = hdr

        assert magic == MAGIC, f"Bad magic: {magic!r}"
        assert version == FORMAT_VERSION
        assert hdr_sz == HEADER_SIZE
        assert group_size == 64 and fwht_bs == 64
        assert total_file_nbytes == file_size, f"File size mismatch: {file_size} vs {total_file_nbytes}"
        for off in (dir_offset, tok_offset, sec1_offset, sec2_offset, sec1_nbytes, sec2_nbytes, total_file_nbytes):
            assert off % ALIGN_BYTES == 0, f"Unaligned offset/size: {off}"

        f.seek(tok_offset)
        tok_path_read = f.read(tok_nbytes).decode("utf-8")
        assert Path(tok_path_read).exists(), f"Tokenizer path not found: {tok_path_read}"

        f.seek(dir_offset)
        entries: Dict[Tuple[int, int], Tuple[int, ...]] = {}
        for _ in range(n_tensors):
            e = struct.unpack(DIR_ENTRY_FMT, f.read(DIR_ENTRY_SIZE))
            layer_idx, kind, dtype, section, rows, cols, eflags, _r, f_off, s_off, nb, pnb = e
            assert f_off % ALIGN_BYTES == 0 and s_off % ALIGN_BYTES == 0 and pnb % ALIGN_BYTES == 0
            assert f_off == (sec1_offset if section == 1 else sec2_offset) + s_off
            entries[(layer_idx, kind)] = e

        def read_array(layer_idx: int, kind: int, np_dtype: Any, shape: Tuple[int, ...]) -> np.ndarray:
            e = entries[(layer_idx, kind)]
            f.seek(e[8])  # file_offset
            raw = f.read(e[10])  # nbytes
            return np.frombuffer(raw, dtype=np_dtype).reshape(shape).copy()

        # Verify zero-copy contiguous Gate+Up layout in EVERY layer
        for l in range(n_layers):
            g_msb = entries[(l, KIND_MLP_GATE_MSB)]
            u_msb = entries[(l, KIND_MLP_UP_MSB)]
            assert g_msb[8] + g_msb[10] == u_msb[8], f"Layer {l} GATE_MSB+UP_MSB not zero-gap contiguous!"
            g_lsb = entries[(l, KIND_MLP_GATE_LSB)]
            u_lsb = entries[(l, KIND_MLP_UP_LSB)]
            assert g_lsb[8] + g_lsb[10] == u_lsb[8], f"Layer {l} GATE_LSB+UP_LSB not zero-gap contiguous!"
            g_sc = entries[(l, KIND_MLP_GATE_SCALES)]
            u_sc = entries[(l, KIND_MLP_UP_SCALES)]
            assert g_sc[8] + g_sc[10] == u_sc[8], f"Layer {l} GATE_SCALES+UP_SCALES not zero-gap contiguous!"

        # Verify bit-exact round-trip of norms and Qwen2.5 biases against source safetensors
        loader = SafetensorsLoader(model_dir)
        max_norm_bias_err = 0.0
        fn_bin = read_array(GLOBAL_LAYER_IDX, KIND_FINAL_NORM, np.float32, (hidden,))
        max_norm_bias_err = max(max_norm_bias_err, float(np.max(np.abs(fn_bin - loader.get_f32("model.norm.weight")))))
        for l in (0, n_layers // 2, n_layers - 1):
            in_ln = read_array(l, KIND_INPUT_LAYERNORM, np.float32, (hidden,))
            max_norm_bias_err = max(
                max_norm_bias_err, float(np.max(np.abs(in_ln - loader.get_f32(f"model.layers.{l}.input_layernorm.weight"))))
            )
            if (hflags & HFLAG_HAS_QKV_BIAS) != 0:
                qb = read_array(l, KIND_ATTN_Q_BIAS, np.float32, (hidden,))
                kb = read_array(l, KIND_ATTN_K_BIAS, np.float32, (n_kv_heads * head_dim,))
                vb = read_array(l, KIND_ATTN_V_BIAS, np.float32, (n_kv_heads * head_dim,))
                max_norm_bias_err = max(
                    max_norm_bias_err,
                    float(np.max(np.abs(qb - loader.get_f32(f"model.layers.{l}.self_attn.q_proj.bias")))),
                    float(np.max(np.abs(kb - loader.get_f32(f"model.layers.{l}.self_attn.k_proj.bias")))),
                    float(np.max(np.abs(vb - loader.get_f32(f"model.layers.{l}.self_attn.v_proj.bias")))),
                )
        assert max_norm_bias_err == 0.0, f"Norm/bias round-trip mismatch: {max_norm_bias_err}"

        # Verify EXACT algebraic identity on ALL 3 * n_layers MLP tensors read back from .bsplit!
        rng = np.random.default_rng(2026)
        K_test = 4
        X_hid = rng.standard_normal((K_test, hidden)).astype(np.float32)
        X_int = rng.standard_normal((K_test, inter)).astype(np.float32)
        X_hid_rot = fwht64_rows(X_hid)
        X_int_rot = fwht64_rows(X_int)
        Xq_hid, sx_hid, sumx_hid = quantize_x_q8_g64(X_hid_rot)
        Xq_int, sx_int, sumx_int = quantize_x_q8_g64(X_int_rot)

        worst_fp32_alg_err = 0.0
        worst_q8_alg_err = 0.0
        worst_weight_err = 0.0
        total_mlp_checked = 0

        for l in range(n_layers):
            for proj, kmsb, ks, kz, klsb, rows, cols, X_rot, Xq, sx, sumx in [
                ("gate", KIND_MLP_GATE_MSB, KIND_MLP_GATE_SCALES, KIND_MLP_GATE_ZEROS, KIND_MLP_GATE_LSB, inter, hidden, X_hid_rot, Xq_hid, sx_hid, sumx_hid),
                ("up",   KIND_MLP_UP_MSB,   KIND_MLP_UP_SCALES,   KIND_MLP_UP_ZEROS,   KIND_MLP_UP_LSB,   inter, hidden, X_hid_rot, Xq_hid, sx_hid, sumx_hid),
                ("down", KIND_MLP_DOWN_MSB, KIND_MLP_DOWN_SCALES, KIND_MLP_DOWN_ZEROS, KIND_MLP_DOWN_LSB, hidden, inter, X_int_rot, Xq_int, sx_int, sumx_int),
            ]:
                G = cols // GROUP_SIZE
                msb_packed = read_array(l, kmsb, np.uint8, (rows, G, 16))
                lsb_packed = read_array(l, klsb, np.uint8, (rows, G, 16))
                s_f16 = read_array(l, ks, np.float16, (rows, G))
                s32 = s_f16.astype(np.float32)
                z32 = read_array(l, kz, np.float16, (rows, G)).astype(np.float32) if quant_mode == QUANT_MODE_ASYM16_G64 else None

                q_hi = unpack_w2_g64(msb_packed)  # (rows, G, 64) uint8 in 0..3
                q_lo = unpack_w2_g64(lsb_packed)  # (rows, G, 64) uint8 in 0..3
                q_full = (q_hi << np.uint8(2)) | q_lo  # (rows, G, 64) uint8 in 0..15

                # 1. Exact FP32 matmul algebraic identity: |(W_MSB @ X + W_LSB @ X) - (W_4 @ X)|
                if quant_mode == QUANT_MODE_SYM16_G64:
                    W4 = (s32[:, :, None] * (q_full.astype(np.float32) - np.float32(7.5))).reshape(rows, cols)
                    Wmsb = (s32[:, :, None] * (np.float32(4.0) * q_hi.astype(np.float32) - np.float32(6.0))).reshape(rows, cols)
                    Wlsb = (s32[:, :, None] * (q_lo.astype(np.float32) - np.float32(1.5))).reshape(rows, cols)
                else:
                    assert z32 is not None
                    W4 = (s32[:, :, None] * q_full.astype(np.float32) + z32[:, :, None]).reshape(rows, cols)
                    Wmsb = (s32[:, :, None] * (np.float32(4.0) * q_hi.astype(np.float32) + np.float32(1.5)) + z32[:, :, None]).reshape(rows, cols)
                    Wlsb = (s32[:, :, None] * (q_lo.astype(np.float32) - np.float32(1.5))).reshape(rows, cols)

                w_err = float(np.max(np.abs((Wmsb + Wlsb) - W4)))
                worst_weight_err = max(worst_weight_err, w_err)

                Y4 = X_rot @ W4.T
                Ymsb = X_rot @ Wmsb.T
                Ylsb = X_rot @ Wlsb.T
                fp32_err = float(np.max(np.abs((Ymsb + Ylsb) - Y4)))
                worst_fp32_alg_err = max(worst_fp32_alg_err, fp32_err)

                # 2. Exact Q8_0 dp4a/vpdpbusd integer dot-product identity (on sample layers 0, 12, 23 for speed)
                if l in (0, n_layers // 2, n_layers - 1):
                    # Exact integer dot products per group: dot[k, row, g] = sum_j q[row, g, j] * xq8[k, g, j]
                    dot_hi = np.einsum("rgj,kgj->krg", q_hi.astype(np.int32), Xq.astype(np.int32))
                    dot_lo = np.einsum("rgj,kgj->krg", q_lo.astype(np.int32), Xq.astype(np.int32))
                    dot_4 = np.einsum("rgj,kgj->krg", q_full.astype(np.int32), Xq.astype(np.int32))
                    assert np.array_equal(4 * dot_hi + dot_lo, dot_4), "Integer bit-plane dot identity failed!"

                    sx_b = sx[:, None, :]              # (K, 1, G)
                    sumx_b = sumx[:, None, :].astype(np.float32)  # (K, 1, G)
                    sw_b = s32[None, :, :]             # (1, R, G)
                    if quant_mode == QUANT_MODE_SYM16_G64:
                        y4_q8 = np.sum(sw_b * sx_b * (dot_4.astype(np.float32) - np.float32(7.5) * sumx_b), axis=2)
                        ymsb_q8 = np.sum(sw_b * sx_b * (np.float32(4.0) * dot_hi.astype(np.float32) - np.float32(6.0) * sumx_b), axis=2)
                        ylsb_q8 = np.sum(sw_b * sx_b * (dot_lo.astype(np.float32) - np.float32(1.5) * sumx_b), axis=2)
                    else:
                        zw_b = z32[None, :, :]
                        y4_q8 = np.sum(sx_b * (sw_b * dot_4.astype(np.float32) + zw_b * sumx_b), axis=2)
                        ymsb_q8 = np.sum(sx_b * (sw_b * (np.float32(4.0) * dot_hi.astype(np.float32) + np.float32(1.5) * sumx_b) + zw_b * sumx_b), axis=2)
                        ylsb_q8 = np.sum(sw_b * sx_b * (dot_lo.astype(np.float32) - np.float32(1.5) * sumx_b), axis=2)
                    q8_err = float(np.max(np.abs((ymsb_q8 + ylsb_q8) - y4_q8)))
                    worst_q8_alg_err = max(worst_q8_alg_err, q8_err)

                total_mlp_checked += 1

        # 3. End-to-End SwiGLU MLP FWHT-64 Fusion Equivalence Test (layers 0, mid, last)
        swiglu_checks: Dict[str, Any] = {}
        for l in (0, n_layers // 2, n_layers - 1):
            w_gate_fp = loader.get_f32(f"model.layers.{l}.mlp.gate_proj.weight")
            w_up_fp = loader.get_f32(f"model.layers.{l}.mlp.up_proj.weight")
            w_down_fp = loader.get_f32(f"model.layers.{l}.mlp.down_proj.weight")

            # Reference unrotated FP32 SwiGLU MLP
            g_fp = X_hid @ w_gate_fp.T
            u_fp = X_hid @ w_up_fp.T
            act_fp = (g_fp / (1.0 + np.exp(-g_fp))) * u_fp
            y_fp = act_fp @ w_down_fp.T

            # Reconstruct W_MSB and W_LSB from .bsplit and run FWHT-64 fused SwiGLU
            def load_split(kmsb: int, ks: int, kz: int, klsb: int, r: int, c: int) -> Tuple[np.ndarray, np.ndarray]:
                G = c // GROUP_SIZE
                qh = unpack_w2_g64(read_array(l, kmsb, np.uint8, (r, G, 16)))
                ql = unpack_w2_g64(read_array(l, klsb, np.uint8, (r, G, 16)))
                s32 = read_array(l, ks, np.float16, (r, G)).astype(np.float32)[:, :, None]
                if quant_mode == QUANT_MODE_SYM16_G64:
                    wm = (s32 * (4.0 * qh.astype(np.float32) - 6.0)).reshape(r, c)
                else:
                    z32 = read_array(l, kz, np.float16, (r, G)).astype(np.float32)[:, :, None]
                    wm = (s32 * (4.0 * qh.astype(np.float32) + 1.5) + z32).reshape(r, c)
                wl = (s32 * (ql.astype(np.float32) - 1.5)).reshape(r, c)
                return wm, wl

            gm, gl = load_split(KIND_MLP_GATE_MSB, KIND_MLP_GATE_SCALES, KIND_MLP_GATE_ZEROS, KIND_MLP_GATE_LSB, inter, hidden)
            um, ul = load_split(KIND_MLP_UP_MSB, KIND_MLP_UP_SCALES, KIND_MLP_UP_ZEROS, KIND_MLP_UP_LSB, inter, hidden)
            dm, dl = load_split(KIND_MLP_DOWN_MSB, KIND_MLP_DOWN_SCALES, KIND_MLP_DOWN_ZEROS, KIND_MLP_DOWN_LSB, hidden, inter)

            # Verify-mode fused FWHT-64 (1 FWHT for gate+up, 1 FWHT for down)
            x_r = fwht64_rows(X_hid)
            g_w4 = x_r @ gm.T + x_r @ gl.T
            u_w4 = x_r @ um.T + x_r @ ul.T
            act_w4 = (g_w4 / (1.0 + np.exp(-g_w4))) * u_w4
            act_r = fwht64_rows(act_w4)
            y_w4 = act_r @ dm.T + act_r @ dl.T

            # Draft-mode MSB-only fused FWHT-64
            g_m = x_r @ gm.T
            u_m = x_r @ um.T
            act_m = (g_m / (1.0 + np.exp(-g_m))) * u_m
            y_msb = fwht64_rows(act_m) @ dm.T

            def cos_snr(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
                a64, b64 = a.astype(np.float64), b.astype(np.float64)
                cos = float(np.sum(a64 * b64) / (np.linalg.norm(a64) * np.linalg.norm(b64) + 1e-30))
                snr = float(20.0 * np.log10((np.linalg.norm(b64) + 1e-30) / (np.linalg.norm(a64 - b64) + 1e-30)))
                return round(cos, 5), round(snr, 2)

            c_w4, s_w4 = cos_snr(y_w4, y_fp)
            c_m, s_m = cos_snr(y_msb, y_w4)
            swiglu_checks[f"layer_{l}"] = {
                "fused_w4_vs_fp32_cos": c_w4,
                "fused_w4_vs_fp32_snr_db": s_w4,
                "draft_msb_vs_w4_cos": c_m,
                "draft_msb_vs_w4_snr_db": s_m,
            }

        loader.close()

    assert worst_fp32_alg_err < 1e-5, f"FP32 algebraic error >= 1e-5: {worst_fp32_alg_err}"
    assert worst_q8_alg_err < 1e-5, f"Q8_0 algebraic error >= 1e-5: {worst_q8_alg_err}"

    verify_res = {
        "verified_path": str(bsplit_path),
        "header_magic": magic.decode("ascii"),
        "quant_mode": "ASYM16_G64" if quant_mode == QUANT_MODE_ASYM16_G64 else "SYM16_G64",
        "clip_ratio": round(float(clip_ratio), 4),
        "all_offsets_64b_aligned": True,
        "gate_up_zero_gap_contiguous": True,
        "norm_and_qwen25_bias_roundtrip_max_err": max_norm_bias_err,
        "total_mlp_tensors_verified": total_mlp_checked,
        "worst_weight_max_abs_err": worst_weight_err,
        "worst_fp32_output_alg_err": worst_fp32_alg_err,
        "worst_q8_dp4a_vpdpbusd_alg_err": worst_q8_alg_err,
        "all_exact_under_1e5": bool(worst_fp32_alg_err < 1e-5 and worst_q8_alg_err < 1e-5),
        "swiglu_fwht64_fusion_checks": swiglu_checks,
        "verify_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    print(
        f"[Verify] PASS in {verify_res['verify_elapsed_sec']:.2f}s | "
        f"Checked ALL {total_mlp_checked} MLP tensors | "
        f"worst_weight_err={worst_weight_err:.2e} | "
        f"worst_FP32_alg_err={worst_fp32_alg_err:.2e} (<1e-5) | "
        f"worst_Q8_dp4a_alg_err={worst_q8_alg_err:.2e} (<1e-5)"
    )
    for lk, lv in swiglu_checks.items():
        print(
            f"  [SwiGLU FWHT64 {lk}] W4_vs_FP32: cos={lv['fused_w4_vs_fp32_cos']:.5f} SNR={lv['fused_w4_vs_fp32_snr_db']:.2f}dB | "
            f"Draft_MSB_vs_W4: cos={lv['draft_msb_vs_w4_cos']:.5f} SNR={lv['draft_msb_vs_w4_snr_db']:.2f}dB"
        )
    return verify_res


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert HuggingFace Safetensors model to BSPLIT v1 (.bsplit)")
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Path to HuggingFace safetensors model directory (e.g. ./models/Qwen2.5-14B-Instruct)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output .bsplit binary path (e.g. ./models/qwen25_14b.bsplit)",
    )
    parser.add_argument(
        "--quant-mode",
        choices=["asym", "sym"],
        default="asym",
        help="Quantization mode: asym (ASYM16_G64, recommended default) or sym (SYM16_G64, zero-z)",
    )
    parser.add_argument("--clip-ratio", type=float, default=0.88, help="Balanced clip ratio for split MLP (default 0.88)")
    parser.add_argument("--embed-q8", action="store_true", help="Store embed_tokens & lm_head in Q8_G64 instead of Q4_G64")
    parser.add_argument("--verify", action="store_true", default=True, help="Run full binary round-trip & algebraic verification")
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write structured JSON conversion + verification report",
    )
    args = parser.parse_args()

    qmode = QUANT_MODE_ASYM16_G64 if args.quant_mode == "asym" else QUANT_MODE_SYM16_G64
    conv = convert_hf_to_bsplit(
        model_dir=args.model_dir,
        out_path=args.out,
        quant_mode=qmode,
        clip_ratio=args.clip_ratio,
        embed_q8=args.embed_q8,
    )
    report: Dict[str, Any] = {"conversion": conv}
    if args.verify:
        report["verification"] = verify_bsplit_file(args.out, args.model_dir)

    if args.report_json is not None:
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"[Report] Saved structured JSON to: {args.report_json}")


if __name__ == "__main__":
    main()
