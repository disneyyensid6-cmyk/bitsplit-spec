"""
Experiment 1: Mathematical & Hadamard Analysis of Bit-Split Quantization
on REAL Qwen4-35B-A3B Weights (CPU NumPy/SciPy only).

Inspects real Qwen4-35B-A3B GGUF tensors, verifies exact algebraic reconstruction
of vertical bit-plane decomposition W_4 = W_MSB + W_LSB, compares Schemes A/B/C/D
under Gaussian and Heavy-Tailed Outlier (1% 10x) activations, and quantifies
weight outlier suppression before vs after Fast Walsh-Hadamard Transform (FWHT).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import gguf
import numpy as np
from scipy.linalg import hadamard
from scipy.stats import kurtosis

# Configuration (override via BITSPLIT_GGUF_PATH / BITSPLIT_OUT_JSON env vars)
GGUF_PATH = os.environ.get("BITSPLIT_GGUF_PATH", "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
OUT_JSON = os.environ.get("BITSPLIT_OUT_JSON", str(Path(__file__).resolve().parent / "results.json"))
GROUP_SIZE = 64
BATCH_K = 8
NUM_EXPERTS_SAMPLE = 8
RNG_SEED = 20260401

TARGET_TENSORS = [
    # (tensor_name, role, is_moe_3d)
    ("blk.5.ffn_gate_exps.weight", "early_moe_gate", True),
    ("blk.20.ffn_up_exps.weight", "mid_moe_up", True),
    ("blk.35.ffn_down_exps.weight", "late_moe_down", True),
    ("blk.3.attn_q.weight", "early_attn_q", False),
    ("blk.11.attn_output.weight", "mid_attn_out", False),
]


def fwht_butterfly_blocks(x: np.ndarray, block_size: int) -> np.ndarray:
    """
    Exact O(N log B) Fast Walsh-Hadamard Transform applied along the last axis
    in contiguous blocks of size `block_size` (must be a power of 2),
    orthonormally scaled by 1 / sqrt(block_size).

    Since H_B = H_B^T and H_B @ H_B = I_B, this transform is self-inverse:
      W' = W @ H   => fwht_butterfly_blocks(W, B)
      X' = H^T @ X => fwht_butterfly_blocks(X.T, B).T
    """
    assert block_size > 0 and (block_size & (block_size - 1)) == 0, "block_size must be power of 2"
    orig_shape = x.shape
    assert orig_shape[-1] % block_size == 0, f"Last dim {orig_shape[-1]} not divisible by {block_size}"

    y = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, block_size).copy()
    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, block_size)
        h *= 2

    y *= np.float32(1.0 / np.sqrt(block_size))
    return y.reshape(orig_shape)


def verify_fwht_correctness() -> Dict[str, Any]:
    """Verify butterfly FWHT matches scipy.linalg.hadamard / sqrt(B) and preserves inner products."""
    rng = np.random.default_rng(12345)
    checks = {}
    for B in (64, 128):
        H = (hadamard(B).astype(np.float64) / np.sqrt(B)).astype(np.float32)
        ortho_err = float(np.max(np.abs(H @ H.T - np.eye(B, dtype=np.float32))))
        A = rng.standard_normal((16, 2 * B)).astype(np.float32)
        X = rng.standard_normal((2 * B, 8)).astype(np.float32)

        A_but = fwht_butterfly_blocks(A, B)
        A_mat = (A.reshape(-1, B) @ H).reshape(A.shape)
        but_vs_mat_err = float(np.max(np.abs(A_but - A_mat)))

        A_roundtrip = fwht_butterfly_blocks(A_but, B)
        roundtrip_err = float(np.max(np.abs(A_roundtrip - A)))

        X_but = fwht_butterfly_blocks(X.T, B).T
        dot_err = float(np.max(np.abs((A_but @ X_but) - (A @ X))))

        assert ortho_err < 1e-5, f"Hadamard orthogonality failed: {ortho_err}"
        assert but_vs_mat_err < 1e-5, f"Butterfly vs matmul mismatch: {but_vs_mat_err}"
        assert roundtrip_err < 1e-5, f"FWHT inverse roundtrip failed: {roundtrip_err}"
        assert dot_err < 1e-4, f"Inner product invariance failed: {dot_err}"

        checks[f"B{B}"] = {
            "ortho_max_err": ortho_err,
            "butterfly_vs_hadamard_max_err": but_vs_mat_err,
            "roundtrip_max_err": roundtrip_err,
            "matmul_invariance_max_err": dot_err,
        }
    return checks


def compute_metrics(Y_hat: np.ndarray, Y_ref: np.ndarray) -> Dict[str, float]:
    """Compute Relative L2 Error (%), Cosine Similarity, SNR (dB), and Max Abs Error."""
    y_hat64 = Y_hat.astype(np.float64)
    y_ref64 = Y_ref.astype(np.float64)
    diff = y_hat64 - y_ref64
    norm_ref = float(np.linalg.norm(y_ref64))
    norm_hat = float(np.linalg.norm(y_hat64))
    norm_diff = float(np.linalg.norm(diff))

    rel_l2_pct = 100.0 * norm_diff / (norm_ref + 1e-30)
    cos_sim = float(np.sum(y_hat64 * y_ref64) / (norm_hat * norm_ref + 1e-30))
    snr_db = float(20.0 * np.log10((norm_ref + 1e-30) / (norm_diff + 1e-30)))
    max_abs_err = float(np.max(np.abs(Y_hat - Y_ref)))
    return {
        "rel_l2_pct": rel_l2_pct,
        "cosine_sim": cos_sim,
        "snr_db": snr_db,
        "max_abs_err": max_abs_err,
    }


def weight_outlier_stats(W: np.ndarray, group_size: int = 64) -> Dict[str, float]:
    """Compute global and group-wise (group_size=64) max/rms outlier ratio and excess kurtosis."""
    w64 = W.astype(np.float64)
    rms = float(np.sqrt(np.mean(w64 * w64)))
    max_abs = float(np.max(np.abs(w64)))
    global_ratio = max_abs / (rms + 1e-30)

    g = w64.reshape(-1, group_size)
    g_rms = np.sqrt(np.mean(g * g, axis=1))
    g_max = np.max(np.abs(g), axis=1)
    valid = g_rms > 1e-12
    ratios = g_max[valid] / g_rms[valid]

    # Sample up to 1M elements for fast exact excess kurtosis
    flat = w64.ravel()
    if flat.size > 1_000_000:
        step = flat.size // 1_000_000
        flat_sample = flat[::step]
    else:
        flat_sample = flat
    excess_kurt = float(kurtosis(flat_sample, fisher=True))

    return {
        "rms": rms,
        "max_abs": max_abs,
        "global_max_over_rms": global_ratio,
        "group64_max_over_rms_mean": float(np.mean(ratios)),
        "group64_max_over_rms_median": float(np.median(ratios)),
        "group64_max_over_rms_p95": float(np.percentile(ratios, 95)),
        "group64_max_over_rms_p99": float(np.percentile(ratios, 99)),
        "group64_max_over_rms_max": float(np.max(ratios)),
        "excess_kurtosis": excess_kurt,
    }


# ---------------------------------------------------------------------------
# Quantization & Bit-Plane Decomposition Primitives (group_size = 64)
# ---------------------------------------------------------------------------

def quantize_u4_asym(W: np.ndarray, group_size: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Standard group-wise asymmetric 4-bit quantization (q in 0..15):
      W_4 = s * q + z, where z = min(w_g), s = (max(w_g) - min(w_g)) / 15.
    """
    orig_shape = W.shape
    Wg = W.reshape(-1, group_size).astype(np.float32)
    wmin = np.min(Wg, axis=1, keepdims=True)
    wmax = np.max(Wg, axis=1, keepdims=True)
    span = wmax - wmin
    s = np.where(span > np.float32(0.0), span / np.float32(15.0), np.float32(1.0)).astype(np.float32)
    q = np.clip(np.round((Wg - wmin) / s), 0, 15).astype(np.int32)
    W4 = (s * q.astype(np.float32) + wmin).reshape(orig_shape).astype(np.float32)
    return q, s, wmin, W4


def quantize_sym16_midpoint(W: np.ndarray, group_size: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Single-scale symmetric 16-level midpoint 4-bit quantization (NO zero-point z):
      q in {0..15}, levels = s * (q - 7.5) in {-7.5, -6.5, ..., +7.5} * s
      Decomposes into exact 2-bit MSB {-1.5, -0.5, +0.5, +1.5}*4s + exact 2-bit LSB {-1.5, -0.5, +0.5, +1.5}*s.
    """
    orig_shape = W.shape
    Wg = W.reshape(-1, group_size).astype(np.float32)
    amax = np.max(np.abs(Wg), axis=1, keepdims=True)
    s = np.where(amax > np.float32(0.0), amax / np.float32(7.5), np.float32(1.0)).astype(np.float32)
    q = np.clip(np.floor(Wg / s + np.float32(8.0)), 0, 15).astype(np.int32)
    W4 = (s * (q.astype(np.float32) - np.float32(7.5))).reshape(orig_shape).astype(np.float32)
    return q, s, W4


def split_naive_unsigned_floor(
    q: np.ndarray, s: np.ndarray, z: np.ndarray, orig_shape: Tuple[int, ...]
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Scheme A: Naive unsigned floor split.
      q_hi = q >> 2 in {0, 1, 2, 3}
      q_lo = q & 3  in {0, 1, 2, 3}
      W_MSB = 4*s*q_hi + z,   W_LSB = s*q_lo
    Exact sum: W_MSB + W_LSB == W_4, but W_MSB has a systematic -1.5*s bias.
    """
    q_hi = q >> 2
    q_lo = q & 3
    W_msb = (np.float32(4.0) * s * q_hi.astype(np.float32) + z).reshape(orig_shape).astype(np.float32)
    W_lsb = (s * q_lo.astype(np.float32)).reshape(orig_shape).astype(np.float32)
    meta = {
        "q_hi_unique_states": int(np.unique(q_hi).size),
        "q_lo_unique_states": int(np.unique(q_lo).size),
        "msb_2bit_overflow_pct": 0.0,
        "lsb_2bit_overflow_pct": 0.0,
    }
    return W_msb, W_lsb, meta


def split_balanced_2b2b(
    q: np.ndarray, s: np.ndarray, z: np.ndarray, orig_shape: Tuple[int, ...]
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Scheme B / C (Primary): Exact zero-overflow balanced 2-bit MSB + 2-bit signed balanced LSB.
      Let q_tilde = q - 1.5 in {-1.5, -0.5, ..., +13.5}.
      q_hi = round(q_tilde / 4) = q >> 2        in {0, 1, 2, 3}         (strictly 2 bits, 0% overflow)
      q_lo_signed = q_tilde - 4*q_hi = (q&3)-1.5 in {-1.5,-0.5,+0.5,+1.5} (strictly 2 bits, zero-mean!)
      W_MSB = 4*s*q_hi + (z + 1.5*s)
      W_LSB = s * q_lo_signed
    Exact sum: W_MSB + W_LSB == s*(4*q_hi + (q&3)) + z == s*q + z == W_4.
    Zero bias, minimal LSB variance (1.25 s^2 vs 1.50 s^2 for integer round(q/4) and 3.50 s^2 for floor).
    """
    q_hi = q >> 2
    q_lo_raw = q & 3
    q_lo_signed = q_lo_raw.astype(np.float32) - np.float32(1.5)
    W_msb = (np.float32(4.0) * s * q_hi.astype(np.float32) + (z + np.float32(1.5) * s)).reshape(orig_shape).astype(np.float32)
    W_lsb = (s * q_lo_signed).reshape(orig_shape).astype(np.float32)
    meta = {
        "q_hi_unique_states": int(np.unique(q_hi).size),
        "q_lo_unique_states": int(np.unique(q_lo_raw).size),
        "msb_2bit_overflow_pct": 0.0,
        "lsb_2bit_overflow_pct": 0.0,
    }
    return W_msb, W_lsb, meta


def split_literal_round_u4(
    q: np.ndarray, s: np.ndarray, z: np.ndarray, orig_shape: Tuple[int, ...]
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Ablation: Literal integer rounding q_hi = floor((q + 2) / 4), q_lo = q - 4*q_hi on q in 0..15.
    Documents the exact 2-bit overflow rate (q in {14, 15} => q_hi = 4, 5 states total!)
    and -0.5*s residual bias (q_lo in {-2, -1, 0, +1}).
    """
    q_hi = np.floor((q.astype(np.float32) + np.float32(2.0)) / np.float32(4.0)).astype(np.int32)
    q_lo = q - 4 * q_hi
    W_msb = (np.float32(4.0) * s * q_hi.astype(np.float32) + z).reshape(orig_shape).astype(np.float32)
    W_lsb = (s * q_lo.astype(np.float32)).reshape(orig_shape).astype(np.float32)
    ovf_msb = float(100.0 * np.mean(q_hi > 3))
    meta = {
        "q_hi_unique_states": int(np.unique(q_hi).size),
        "q_lo_unique_states": int(np.unique(q_lo).size),
        "msb_2bit_overflow_pct": ovf_msb,
        "lsb_2bit_overflow_pct": 0.0,
    }
    return W_msb, W_lsb, meta


def split_sym16_balanced(
    q: np.ndarray, s: np.ndarray, orig_shape: Tuple[int, ...]
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Ablation: Single-scale symmetric 16-level balanced 2-bit + 2-bit split (no zero-point z).
      W_MSB = 4*s*((q >> 2) - 1.5),  W_LSB = s*((q & 3) - 1.5).
    """
    q_hi = q >> 2
    q_lo = q & 3
    W_msb = (np.float32(4.0) * s * (q_hi.astype(np.float32) - np.float32(1.5))).reshape(orig_shape).astype(np.float32)
    W_lsb = (s * (q_lo.astype(np.float32) - np.float32(1.5))).reshape(orig_shape).astype(np.float32)
    meta = {
        "q_hi_unique_states": int(np.unique(q_hi).size),
        "q_lo_unique_states": int(np.unique(q_lo).size),
        "msb_2bit_overflow_pct": 0.0,
        "lsb_2bit_overflow_pct": 0.0,
    }
    return W_msb, W_lsb, meta


def optimal_ternary_groups(Wg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Provably globally MSE-optimal group-wise 1.58-bit ternary quantization:
      min_{alpha >= 0, t in {-1, 0, +1}^G} ||w - alpha * t||_2^2
    Exact O(G log G) algorithm via sorting |w| descending and maximizing (sum_{i<=k} |w|_(i))^2 / k.
    """
    G = Wg.shape[1]
    abs_w = np.abs(Wg)
    sorted_abs = np.sort(abs_w, axis=1)[:, ::-1]
    csum = np.cumsum(sorted_abs, axis=1, dtype=np.float64)
    k = np.arange(1, G + 1, dtype=np.float64)[None, :]
    scores = (csum * csum) / k
    best_k = np.argmax(scores, axis=1)  # 0..G-1
    alpha = (csum[np.arange(Wg.shape[0]), best_k] / (best_k + 1)).astype(np.float32)[:, None]

    # Optimal threshold for fixed alpha is alpha / 2
    t = np.where(abs_w >= np.float32(0.5) * alpha, np.sign(Wg), np.float32(0.0)).astype(np.float32)
    # Exact least-squares polish for ties
    nz = np.sum(t != 0, axis=1, keepdims=True)
    alpha = np.where(
        nz > 0,
        np.sum(abs_w * (t != 0), axis=1, keepdims=True) / np.maximum(nz, 1),
        np.float32(0.0),
    ).astype(np.float32)
    return alpha, t


def quantize_residual_2bit_ls(R: np.ndarray, n_iters: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Coordinate-descent LS-optimal 2-bit signed symmetric residual quantization:
      R_hat = beta * q_lo,   q_lo in {-1.5, -0.5, +0.5, +1.5}.
    """
    beta = (np.std(R, axis=1, keepdims=True) * np.float32(0.9957)).astype(np.float32)
    beta = np.maximum(beta, np.float32(1e-12))
    ql = np.zeros_like(R, dtype=np.float32)
    for _ in range(n_iters):
        ql = (np.clip(np.floor(R / beta + np.float32(2.0)), 0, 3) - np.float32(1.5)).astype(np.float32)
        denom = np.sum(ql * ql, axis=1, keepdims=True)
        beta = np.where(
            denom > np.float32(0.0),
            np.sum(R * ql, axis=1, keepdims=True) / np.maximum(denom, np.float32(1e-12)),
            np.float32(1e-12),
        ).astype(np.float32)
        beta = np.maximum(beta, np.float32(1e-12))
    return (beta * ql).astype(np.float32), beta


def quantize_residual_2bit_minmax(R: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Min-max 2-bit signed symmetric residual quantization: q_lo in {-1.5, -0.5, +0.5, +1.5}."""
    amax = np.max(np.abs(R), axis=1, keepdims=True)
    beta = np.where(amax > np.float32(0.0), amax / np.float32(1.5), np.float32(1.0)).astype(np.float32)
    ql = (np.clip(np.floor(R / beta + np.float32(2.0)), 0, 3) - np.float32(1.5)).astype(np.float32)
    return (beta * ql).astype(np.float32), beta


def quantize_coupled_3p58bit(W: np.ndarray, group_size: int = 64) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Single-scale coupled 3.58-bit grid (1.58-bit ternary MSB + 2-bit signed balanced LSB):
      W_MSB = 4*s*t   (t in {-1, 0, +1})
      W_LSB = s*l     (l in {-1.5, -0.5, +0.5, +1.5})
      W_MSB + W_LSB = s*(4*t + l) spans 12 uniform symmetric levels {-5.5, -4.5, ..., +5.5}*s.
    """
    orig_shape = W.shape
    Wg = W.reshape(-1, group_size).astype(np.float32)
    amax = np.max(np.abs(Wg), axis=1, keepdims=True)
    s = np.where(amax > np.float32(0.0), amax / np.float32(5.5), np.float32(1.0)).astype(np.float32)
    q12 = np.clip(np.floor(Wg / s + np.float32(6.0)), 0, 11).astype(np.int32)
    t = ((q12 // 4) - 1).astype(np.float32)
    l = ((q12 % 4).astype(np.float32) - np.float32(1.5))
    W_msb = (np.float32(4.0) * s * t).reshape(orig_shape).astype(np.float32)
    W_lsb = (s * l).reshape(orig_shape).astype(np.float32)
    meta = {
        "ternary_zero_sparsity_pct": float(100.0 * np.mean(t == 0)),
        "effective_bits_per_weight": float(np.log2(12.0)),
    }
    return W_msb, W_lsb, meta


# ---------------------------------------------------------------------------
# Evaluation Pipeline
# ---------------------------------------------------------------------------

def evaluate_scheme(
    W_msb: np.ndarray,
    W_lsb: np.ndarray,
    W4_ref: np.ndarray,
    W_fp_domain: np.ndarray,
    X_domain: np.ndarray,
    extra_meta: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Evaluate algebraic reconstruction exactness, MSB-only quality, and full quality."""
    Y_fp = W_fp_domain @ X_domain
    Y4 = W4_ref @ X_domain
    Y_msb = W_msb @ X_domain
    Y_lsb = W_lsb @ X_domain
    Y_rec = Y_msb + Y_lsb

    weight_rec_max_err = float(np.max(np.abs((W_msb + W_lsb) - W4_ref)))
    res: Dict[str, Any] = {
        "weight_max_abs_rec_err_vs_W4": weight_rec_max_err,
        "output_max_abs_rec_err_vs_W4": float(np.max(np.abs(Y_rec - Y4))),
        "rec_vs_W4": compute_metrics(Y_rec, Y4),
        "msb_vs_W4": compute_metrics(Y_msb, Y4),
        "W4_vs_FP32": compute_metrics(Y4, Y_fp),
        "msb_vs_FP32": compute_metrics(Y_msb, Y_fp),
        "rec_vs_FP32": compute_metrics(Y_rec, Y_fp),
    }
    if extra_meta:
        res["meta"] = extra_meta
    return res


def run_all_schemes_for_tensor(
    W: np.ndarray,
    activations: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    """Run outlier stats and Schemes A, B, C(64), C(128), D (+ ablations) on a real weight matrix W."""
    M, N = W.shape
    W64 = fwht_butterfly_blocks(W, 64)
    W128 = fwht_butterfly_blocks(W, 128)

    # 1. Outlier analysis BEFORE vs AFTER FWHT
    outlier_analysis = {
        "raw": weight_outlier_stats(W, GROUP_SIZE),
        "fwht64": weight_outlier_stats(W64, GROUP_SIZE),
        "fwht128": weight_outlier_stats(W128, GROUP_SIZE),
    }
    outlier_analysis["fwht64_global_reduction_x"] = (
        outlier_analysis["raw"]["global_max_over_rms"] / outlier_analysis["fwht64"]["global_max_over_rms"]
    )
    outlier_analysis["fwht128_global_reduction_x"] = (
        outlier_analysis["raw"]["global_max_over_rms"] / outlier_analysis["fwht128"]["global_max_over_rms"]
    )

    # 2. Precompute quantized weights & bit-plane splits in each domain
    # Raw domain (Schemes A, B + ablations)
    q_raw, s_raw, z_raw, W4_raw = quantize_u4_asym(W, GROUP_SIZE)
    Wmsb_A, Wlsb_A, meta_A = split_naive_unsigned_floor(q_raw, s_raw, z_raw, W.shape)
    Wmsb_B, Wlsb_B, meta_B = split_balanced_2b2b(q_raw, s_raw, z_raw, W.shape)
    Wmsb_B_lit, Wlsb_B_lit, meta_B_lit = split_literal_round_u4(q_raw, s_raw, z_raw, W.shape)
    q_raw_s16, s_raw_s16, W4_raw_s16 = quantize_sym16_midpoint(W, GROUP_SIZE)
    Wmsb_B_s16, Wlsb_B_s16, meta_B_s16 = split_sym16_balanced(q_raw_s16, s_raw_s16, W.shape)

    # FWHT-64 domain (Scheme C-64 + ablations + Scheme D)
    q_64, s_64, z_64, W4_64 = quantize_u4_asym(W64, GROUP_SIZE)
    Wmsb_C64, Wlsb_C64, meta_C64 = split_balanced_2b2b(q_64, s_64, z_64, W64.shape)
    Wmsb_C64_lit, Wlsb_C64_lit, meta_C64_lit = split_literal_round_u4(q_64, s_64, z_64, W64.shape)
    q_64_s16, s_64_s16, W4_64_s16 = quantize_sym16_midpoint(W64, GROUP_SIZE)
    Wmsb_C64_s16, Wlsb_C64_s16, meta_C64_s16 = split_sym16_balanced(q_64_s16, s_64_s16, W64.shape)

    # FWHT-128 domain (Scheme C-128 + ablation)
    q_128, s_128, z_128, W4_128 = quantize_u4_asym(W128, GROUP_SIZE)
    Wmsb_C128, Wlsb_C128, meta_C128 = split_balanced_2b2b(q_128, s_128, z_128, W128.shape)
    q_128_s16, s_128_s16, W4_128_s16 = quantize_sym16_midpoint(W128, GROUP_SIZE)
    Wmsb_C128_s16, Wlsb_C128_s16, meta_C128_s16 = split_sym16_balanced(q_128_s16, s_128_s16, W128.shape)

    # Scheme D: FWHT-64 + Optimal 1.58-bit Ternary MSB + 2-bit Signed Residual LSB
    Wg64 = W64.reshape(-1, GROUP_SIZE)
    alpha_opt, t_opt = optimal_ternary_groups(Wg64)
    Wmsb_D_opt = (alpha_opt * t_opt).reshape(W64.shape).astype(np.float32)
    tern_sparsity = float(100.0 * np.mean(t_opt == 0))
    R_D = Wg64 - (alpha_opt * t_opt)
    Wlsb_D_ls_g, _ = quantize_residual_2bit_ls(R_D, n_iters=10)
    Wlsb_D_ls = Wlsb_D_ls_g.reshape(W64.shape)
    Wlsb_D_mm_g, _ = quantize_residual_2bit_minmax(R_D)
    Wlsb_D_mm = Wlsb_D_mm_g.reshape(W64.shape)
    Wmsb_D_c12, Wlsb_D_c12, meta_D_c12 = quantize_coupled_3p58bit(W64, GROUP_SIZE)

    meta_D_ls = {"ternary_zero_sparsity_pct": tern_sparsity, "residual_quant": "ls_optimal_2bit_signed_midpoint"}
    meta_D_mm = {"ternary_zero_sparsity_pct": tern_sparsity, "residual_quant": "minmax_2bit_signed_midpoint"}

    # 3. Evaluate against each activation distribution
    eval_by_act: Dict[str, Any] = {}
    for act_name, X in activations.items():
        X64 = fwht_butterfly_blocks(X.T, 64).T
        X128 = fwht_butterfly_blocks(X.T, 128).T

        # Sanity-check true product invariance on this real tensor
        Y_fp_raw = W @ X
        inv64_err = float(np.max(np.abs((W64 @ X64) - Y_fp_raw)))
        inv128_err = float(np.max(np.abs((W128 @ X128) - Y_fp_raw)))

        act_res: Dict[str, Any] = {
            "fwht64_exact_matmul_err": inv64_err,
            "fwht128_exact_matmul_err": inv128_err,
            "schemes": {
                "A_naive_floor": evaluate_scheme(Wmsb_A, Wlsb_A, W4_raw, W, X, meta_A),
                "B_balanced_2b2b": evaluate_scheme(Wmsb_B, Wlsb_B, W4_raw, W, X, meta_B),
                "C_fwht64_balanced_2b2b": evaluate_scheme(Wmsb_C64, Wlsb_C64, W4_64, W64, X64, meta_C64),
                "C_fwht128_balanced_2b2b": evaluate_scheme(Wmsb_C128, Wlsb_C128, W4_128, W128, X128, meta_C128),
                "D_fwht64_ternary_ls2b": evaluate_scheme(Wmsb_D_opt, Wlsb_D_ls, W4_64, W64, X64, meta_D_ls),
                # Key ablations for hardware & mathematical completeness
                "D_ablation_ternary_minmax2b": evaluate_scheme(Wmsb_D_opt, Wlsb_D_mm, W4_64, W64, X64, meta_D_mm),
                "D_ablation_coupled12_3p58b": evaluate_scheme(Wmsb_D_c12, Wlsb_D_c12, W4_64, W64, X64, meta_D_c12),
                "B_ablation_literal_round_u4": evaluate_scheme(Wmsb_B_lit, Wlsb_B_lit, W4_raw, W, X, meta_B_lit),
                "C_ablation_fwht64_literal_round_u4": evaluate_scheme(Wmsb_C64_lit, Wlsb_C64_lit, W4_64, W64, X64, meta_C64_lit),
                "B_ablation_sym16_single_scale": evaluate_scheme(Wmsb_B_s16, Wlsb_B_s16, W4_raw_s16, W, X, meta_B_s16),
                "C_ablation_fwht64_sym16_single_scale": evaluate_scheme(Wmsb_C64_s16, Wlsb_C64_s16, W4_64_s16, W64, X64, meta_C64_s16),
                "C_ablation_fwht128_sym16_single_scale": evaluate_scheme(Wmsb_C128_s16, Wlsb_C128_s16, W4_128_s16, W128, X128, meta_C128_s16),
            },
        }
        eval_by_act[act_name] = act_res

    return {
        "outlier_analysis": outlier_analysis,
        "evaluations": eval_by_act,
    }


def make_activations(d_in: int, batch_k: int, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    """Generate realistic test activations: standard Gaussian and heavy-tailed 1% 10x channel outliers."""
    X_gauss = rng.standard_normal((d_in, batch_k)).astype(np.float32)

    X_out = rng.standard_normal((d_in, batch_k)).astype(np.float32)
    n_out_ch = max(1, int(round(0.01 * d_in)))
    out_idx = rng.choice(d_in, size=n_out_ch, replace=False)
    X_out[out_idx, :] *= np.float32(10.0)

    return {
        "gaussian": X_gauss,
        "outlier_1pct_10x": X_out,
    }


def main() -> None:
    t0 = time.perf_counter()
    print(f"[Exp1] Opening real Qwen4-35B-A3B GGUF: {GGUF_PATH}")
    reader = gguf.GGUFReader(GGUF_PATH, mode="r")

    # Inspect GGUF inventory
    type_counts: Dict[str, int] = {}
    tensor_map = {}
    for tensor in reader.tensors:
        tname = tensor.tensor_type.name
        type_counts[tname] = type_counts.get(tname, 0) + 1
        tensor_map[tensor.name] = tensor

    print(f"[Exp1] Total tensors in shard 1: {len(reader.tensors)} | Types: {type_counts}")

    # Verify FWHT butterfly implementation
    fwht_checks = verify_fwht_correctness()
    print(f"[Exp1] FWHT butterfly verification PASSED: {fwht_checks}")

    rng = np.random.default_rng(RNG_SEED)
    results: Dict[str, Any] = {
        "experiment": "exp1_qwen4_math_hadamard",
        "gguf_path": GGUF_PATH,
        "gguf_total_tensors": len(reader.tensors),
        "gguf_type_counts": type_counts,
        "config": {
            "group_size": GROUP_SIZE,
            "batch_k": BATCH_K,
            "num_experts_sampled_per_moe_tensor": NUM_EXPERTS_SAMPLE,
            "rng_seed": RNG_SEED,
            "device": "CPU (NumPy/SciPy only)",
        },
        "fwht_verification": fwht_checks,
        "tensors": {},
    }

    exact_schemes = ("A_naive_floor", "B_balanced_2b2b", "C_fwht64_balanced_2b2b", "C_fwht128_balanced_2b2b")
    worst_exact_err = 0.0

    for tensor_name, role, is_moe in TARGET_TENSORS:
        t_start = time.perf_counter()
        tensor = tensor_map[tensor_name]
        gguf_shape = [int(x) for x in tensor.shape]
        quant_type = tensor.tensor_type.name

        if is_moe:
            n_experts = int(tensor.data.shape[0])
            expert_indices = np.linspace(0, n_experts - 1, NUM_EXPERTS_SAMPLE, dtype=int).tolist()
            W_dq = gguf.quants.dequantize(tensor.data[expert_indices], tensor.tensor_type).astype(np.float32)
            # Stack sampled experts vertically as (num_sampled * d_out, d_in)
            W = W_dq.reshape(-1, W_dq.shape[-1])
        else:
            expert_indices = None
            W = gguf.quants.dequantize(tensor.data, tensor.tensor_type).astype(np.float32)

        assert not np.isnan(W).any() and not np.isinf(W).any(), f"NaN/Inf in {tensor_name}"
        d_out, d_in = int(W.shape[0]), int(W.shape[1])
        print(
            f"\n[Exp1] Tensor: {tensor_name} ({role}, {quant_type}) | "
            f"gguf_shape={gguf_shape} | eval_matrix=({d_out}, {d_in})"
        )

        activations = make_activations(d_in, BATCH_K, rng)
        t_res = run_all_schemes_for_tensor(W, activations)

        oa = t_res["outlier_analysis"]
        print(
            f"  Outlier max/rms: Raw={oa['raw']['global_max_over_rms']:.2f} "
            f"(grp64 mean={oa['raw']['group64_max_over_rms_mean']:.3f}, p99={oa['raw']['group64_max_over_rms_p99']:.3f}, "
            f"max={oa['raw']['group64_max_over_rms_max']:.3f}, kurt={oa['raw']['excess_kurtosis']:.2f}) -> "
            f"FWHT64={oa['fwht64']['global_max_over_rms']:.2f} "
            f"(grp64 mean={oa['fwht64']['group64_max_over_rms_mean']:.3f}, p99={oa['fwht64']['group64_max_over_rms_p99']:.3f}, "
            f"max={oa['fwht64']['group64_max_over_rms_max']:.3f}, kurt={oa['fwht64']['excess_kurtosis']:.2f}) | "
            f"FWHT128={oa['fwht128']['global_max_over_rms']:.2f}"
        )

        for act_name in ("gaussian", "outlier_1pct_10x"):
            print(f"  -- Activation: {act_name} --")
            schemes = t_res["evaluations"][act_name]["schemes"]
            for sname in (
                "A_naive_floor",
                "B_balanced_2b2b",
                "C_fwht64_balanced_2b2b",
                "C_fwht128_balanced_2b2b",
                "D_fwht64_ternary_ls2b",
                "D_ablation_ternary_minmax2b",
                "D_ablation_coupled12_3p58b",
                "B_ablation_literal_round_u4",
                "C_ablation_fwht64_sym16_single_scale",
            ):
                sc = schemes[sname]
                rec_err = sc["output_max_abs_rec_err_vs_W4"]
                if sname in exact_schemes:
                    worst_exact_err = max(worst_exact_err, rec_err)
                m4 = sc["msb_vs_W4"]
                r4 = sc["rec_vs_W4"]
                rf = sc["rec_vs_FP32"]
                w4f = sc["W4_vs_FP32"]
                print(
                    f"    {sname:36s} | rec_err={rec_err:8.2e} | "
                    f"MSB_vs_W4: L2={m4['rel_l2_pct']:5.2f}% cos={m4['cosine_sim']:.4f} SNR={m4['snr_db']:5.2f}dB | "
                    f"REC_vs_W4_L2={r4['rel_l2_pct']:5.2f}% | "
                    f"REC_vs_FP_SNR={rf['snr_db']:5.2f}dB (W4_vs_FP={w4f['snr_db']:5.2f}dB)"
                )

        results["tensors"][tensor_name] = {
            "role": role,
            "quant_type": quant_type,
            "gguf_shape": gguf_shape,
            "eval_matrix_shape": [d_out, d_in],
            "sampled_expert_indices": expert_indices,
            "elapsed_sec": round(time.perf_counter() - t_start, 3),
            **t_res,
        }

    # Aggregate summary across all tensors
    summary: Dict[str, Any] = {
        "worst_exact_reconstruction_err_ABC": worst_exact_err,
        "all_ABC_exact_under_1e5": bool(worst_exact_err < 1e-5),
        "by_activation": {},
    }
    for act_name in ("gaussian", "outlier_1pct_10x"):
        act_sum: Dict[str, Any] = {}
        for sname in (
            "A_naive_floor",
            "B_balanced_2b2b",
            "C_fwht64_balanced_2b2b",
            "C_fwht128_balanced_2b2b",
            "D_fwht64_ternary_ls2b",
            "D_ablation_ternary_minmax2b",
            "D_ablation_coupled12_3p58b",
            "B_ablation_literal_round_u4",
            "C_ablation_fwht64_sym16_single_scale",
        ):
            vals = [results["tensors"][t]["evaluations"][act_name]["schemes"][sname] for t in results["tensors"]]
            act_sum[sname] = {
                "max_output_rec_err_vs_W4": float(max(v["output_max_abs_rec_err_vs_W4"] for v in vals)),
                "mean_msb_vs_W4_rel_l2_pct": float(np.mean([v["msb_vs_W4"]["rel_l2_pct"] for v in vals])),
                "mean_msb_vs_W4_cosine_sim": float(np.mean([v["msb_vs_W4"]["cosine_sim"] for v in vals])),
                "mean_msb_vs_W4_snr_db": float(np.mean([v["msb_vs_W4"]["snr_db"] for v in vals])),
                "mean_rec_vs_W4_rel_l2_pct": float(np.mean([v["rec_vs_W4"]["rel_l2_pct"] for v in vals])),
                "mean_rec_vs_FP32_snr_db": float(np.mean([v["rec_vs_FP32"]["snr_db"] for v in vals])),
                "mean_W4_vs_FP32_snr_db": float(np.mean([v["W4_vs_FP32"]["snr_db"] for v in vals])),
            }
        summary["by_activation"][act_name] = act_sum

    results["summary"] = summary
    results["total_elapsed_sec"] = round(time.perf_counter() - t0, 3)

    os.makedirs(Path(OUT_JSON).parent, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\n[Exp1] DONE in {results['total_elapsed_sec']:.2f}s.")
    print(f"[Exp1] Worst algebraic reconstruction error across ALL A/B/C runs: {worst_exact_err:.3e} (<1e-5: {worst_exact_err < 1e-5})")
    print(f"[Exp1] Saved structured JSON results to: {OUT_JSON}")


if __name__ == "__main__":
    main()
