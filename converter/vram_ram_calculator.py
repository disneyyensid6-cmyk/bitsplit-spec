"""
Exact Byte-Level VRAM / DDR4 RAM / Disk / KV-Cache Footprint Calculator
for Qwen2.5-14B-Instruct, Qwen2.5-3B-Instruct, and Qwen2.5-0.5B-Instruct
in BSPLIT v1 vs official llama.cpp GGUF (Q4_K_M / Q4_0).

CPU-only, zero external dependencies beyond Python stdlib.
Saves structured JSON to footprint_analysis.json.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

GROUP_SIZE = 64
MIB = 1024.0 * 1024.0
GIB = 1024.0 * 1024.0 * 1024.0


def align64(x: int) -> int:
    return (x + 63) & ~63


@dataclass
class ModelSpec:
    name: str
    hf_repo: str
    n_layers: int
    hidden_size: int
    intermediate_size: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    tie_word_embeddings: bool
    has_qkv_bias: bool
    # Official HuggingFace GGUF sizes (bytes, exact from HF API)
    gguf_q4_k_m_bytes: int
    gguf_q4_0_bytes: int
    gguf_q8_0_bytes: int

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim


MODELS = [
    ModelSpec(
        name="Qwen2.5-14B-Instruct",
        hf_repo="Qwen/Qwen2.5-14B-Instruct",
        n_layers=48,
        hidden_size=5120,
        intermediate_size=13824,
        n_heads=40,
        n_kv_heads=8,
        vocab_size=152064,
        tie_word_embeddings=False,
        has_qkv_bias=True,
        gguf_q4_k_m_bytes=3_991_999_872 + 3_989_373_504 + 1_006_737_120,  # 8,988,110,496 B
        gguf_q4_0_bytes=4_003_609_056 + 3_835_573_056 + 678_543_744,      # 8,517,725,856 B
        gguf_q8_0_bytes=3_975_711_104 + 3_953_267_776 + 3_986_695_424 + 3_785_923_680,
    ),
    ModelSpec(
        name="Qwen2.5-3B-Instruct",
        hf_repo="Qwen/Qwen2.5-3B-Instruct",
        n_layers=36,
        hidden_size=2048,
        intermediate_size=11008,
        n_heads=16,
        n_kv_heads=2,
        vocab_size=151936,
        tie_word_embeddings=True,
        has_qkv_bias=True,
        gguf_q4_k_m_bytes=2_104_932_768,
        gguf_q4_0_bytes=1_997_879_712,
        gguf_q8_0_bytes=3_616_088_480,
    ),
    ModelSpec(
        name="Qwen2.5-0.5B-Instruct",
        hf_repo="Qwen/Qwen2.5-0.5B-Instruct",
        n_layers=24,
        hidden_size=896,
        intermediate_size=4864,
        n_heads=14,
        n_kv_heads=2,
        vocab_size=151936,
        tie_word_embeddings=True,
        has_qkv_bias=True,
        gguf_q4_k_m_bytes=491_400_000,  # approx reference (0.5B is local safetensors)
        gguf_q4_0_bytes=352_000_000,
        gguf_q8_0_bytes=531_000_000,
    ),
]


def q4_tensor_bytes(rows: int, cols: int, asym: bool) -> Dict[str, int]:
    assert cols % GROUP_SIZE == 0
    groups = rows * (cols // GROUP_SIZE)
    data = align64(groups * 32)
    scales = align64(groups * 2)
    zeros = align64(groups * 2) if asym else 0
    return {"data": data, "scales": scales, "zeros": zeros, "total": data + scales + zeros}


def q8_tensor_bytes(rows: int, cols: int) -> Dict[str, int]:
    assert cols % GROUP_SIZE == 0
    groups = rows * (cols // GROUP_SIZE)
    data = align64(groups * 64)
    scales = align64(groups * 2)
    return {"data": data, "scales": scales, "zeros": 0, "total": data + scales}


def split_mlp_tensor_bytes(rows: int, cols: int, asym: bool) -> Dict[str, int]:
    assert cols % GROUP_SIZE == 0
    groups = rows * (cols // GROUP_SIZE)
    msb = align64(groups * 16)
    lsb = align64(groups * 16)
    scales = align64(groups * 2)
    zeros = align64(groups * 2) if asym else 0
    return {
        "msb": msb,
        "lsb": lsb,
        "scales": scales,
        "zeros": zeros,
        "gpu_total": msb + scales + zeros,
        "cpu_lsb_only": lsb,
        "cpu_with_scales": lsb + scales,
        "disk_total": msb + scales + zeros + lsb,
    }


def analyze_model(m: ModelSpec) -> Dict[str, Any]:
    assert m.hidden_size % GROUP_SIZE == 0
    assert m.intermediate_size % GROUP_SIZE == 0

    # Parameter counts
    embed_params = m.vocab_size * m.hidden_size
    lm_head_params = 0 if m.tie_word_embeddings else m.vocab_size * m.hidden_size
    attn_per_layer = (
        m.hidden_size * m.hidden_size  # q
        + m.kv_dim * m.hidden_size     # k
        + m.kv_dim * m.hidden_size     # v
        + m.hidden_size * m.hidden_size  # o
    )
    bias_per_layer = (m.hidden_size + 2 * m.kv_dim) if m.has_qkv_bias else 0
    mlp_per_layer = 3 * m.intermediate_size * m.hidden_size
    norms_total = (2 * m.n_layers + 1) * m.hidden_size
    total_params = (
        embed_params
        + lm_head_params
        + m.n_layers * (attn_per_layer + bias_per_layer + mlp_per_layer)
        + norms_total
    )

    configs: Dict[str, Any] = {}
    for mode_name, asym, embed_q8 in [
        ("bsplit_v1_asym_q4_embed_gpu", True, False),
        ("bsplit_v1_asym_q4_embed_cpu", True, False),
        ("bsplit_v1_sym_q4_embed_gpu", False, False),
        ("bsplit_v1_sym_q4_embed_cpu", False, False),
        ("bsplit_v1_asym_q8_embed_lm_gpu", True, True),
    ]:
        embed_on_gpu = not mode_name.endswith("_embed_cpu")

        if embed_q8:
            emb = q8_tensor_bytes(m.vocab_size, m.hidden_size)
            lmh = {"total": 0} if m.tie_word_embeddings else q8_tensor_bytes(m.vocab_size, m.hidden_size)
        else:
            emb = q4_tensor_bytes(m.vocab_size, m.hidden_size, asym)
            lmh = {"total": 0} if m.tie_word_embeddings else q4_tensor_bytes(m.vocab_size, m.hidden_size, asym)

        # If tied, embed MUST stay on GPU because lm_head uses it
        if m.tie_word_embeddings:
            embed_on_gpu = True

        q_b = q4_tensor_bytes(m.hidden_size, m.hidden_size, asym)
        k_b = q4_tensor_bytes(m.kv_dim, m.hidden_size, asym)
        v_b = q4_tensor_bytes(m.kv_dim, m.hidden_size, asym)
        o_b = q4_tensor_bytes(m.hidden_size, m.hidden_size, asym)
        attn_weights_bytes = m.n_layers * (q_b["total"] + k_b["total"] + v_b["total"] + o_b["total"])

        attn_bias_bytes = m.n_layers * (
            align64(m.hidden_size * 4) + 2 * align64(m.kv_dim * 4)
        ) if m.has_qkv_bias else 0
        norms_bytes = (2 * m.n_layers + 1) * align64(m.hidden_size * 4)

        gate_b = split_mlp_tensor_bytes(m.intermediate_size, m.hidden_size, asym)
        up_b = split_mlp_tensor_bytes(m.intermediate_size, m.hidden_size, asym)
        down_b = split_mlp_tensor_bytes(m.hidden_size, m.intermediate_size, asym)

        mlp_msb_bytes = m.n_layers * (gate_b["msb"] + up_b["msb"] + down_b["msb"])
        mlp_scales_bytes = m.n_layers * (gate_b["scales"] + up_b["scales"] + down_b["scales"])
        mlp_zeros_bytes = m.n_layers * (gate_b["zeros"] + up_b["zeros"] + down_b["zeros"])
        mlp_lsb_bytes = m.n_layers * (gate_b["lsb"] + up_b["lsb"] + down_b["lsb"])

        gpu_vram_bytes = (
            (emb["total"] if embed_on_gpu else 0)
            + lmh["total"]
            + attn_weights_bytes
            + attn_bias_bytes
            + norms_bytes
            + mlp_msb_bytes
            + mlp_scales_bytes
            + mlp_zeros_bytes
        )
        cpu_ram_bytes = (
            (0 if embed_on_gpu else emb["total"])
            + mlp_lsb_bytes
            + mlp_scales_bytes  # 1 host copy of FP16 scales for CPU AVX-VNNI
        )
        disk_payload_bytes = (
            emb["total"]
            + lmh["total"]
            + attn_weights_bytes
            + attn_bias_bytes
            + norms_bytes
            + mlp_msb_bytes
            + mlp_scales_bytes
            + mlp_zeros_bytes
            + mlp_lsb_bytes
        )

        # KV cache FP16 sizes for ctx 2048, 4096, 8192
        kv_fp16 = {
            f"ctx_{ctx}_mib": round(m.n_layers * 2 * m.kv_dim * 2 * ctx / MIB, 2)
            for ctx in (2048, 4096, 8192)
        }

        configs[mode_name] = {
            "quant_mode": "ASYM16_G64" if asym else "SYM16_G64",
            "embed_on_gpu": embed_on_gpu,
            "breakdown_mib": {
                "embed_tokens": round(emb["total"] / MIB, 2),
                "lm_head": round(lmh["total"] / MIB, 2),
                "attn_q4_weights": round(attn_weights_bytes / MIB, 2),
                "attn_biases_f32": round(attn_bias_bytes / MIB, 2),
                "rms_norms_f32": round(norms_bytes / MIB, 2),
                "mlp_w_msb_2bit": round(mlp_msb_bytes / MIB, 2),
                "mlp_scales_f16": round(mlp_scales_bytes / MIB, 2),
                "mlp_zeros_f16": round(mlp_zeros_bytes / MIB, 2),
                "mlp_w_lsb_2bit_cpu": round(mlp_lsb_bytes / MIB, 2),
            },
            "gpu_vram_mib": round(gpu_vram_bytes / MIB, 2),
            "gpu_vram_gib": round(gpu_vram_bytes / GIB, 3),
            "cpu_ddr4_ram_mib": round(cpu_ram_bytes / MIB, 2),
            "cpu_ddr4_ram_gib": round(cpu_ram_bytes / GIB, 3),
            "disk_bsplit_mib": round(disk_payload_bytes / MIB, 2),
            "disk_bsplit_gib": round(disk_payload_bytes / GIB, 3),
            "fits_rtx2060s_6p5_gib_weight_budget": gpu_vram_bytes <= int(6.5 * GIB),
            "headroom_below_8gib_gib": round((8.0 * GIB - gpu_vram_bytes) / GIB, 3),
            "kv_cache_fp16": kv_fp16,
            "total_vram_with_4k_fp16_kv_gib": round((gpu_vram_bytes + m.n_layers * 2 * m.kv_dim * 2 * 4096) / GIB, 3),
        }

    # llama.cpp comparison on RTX 2060 Super (8.0 GiB total, ~6.5 GiB usable for weights after WDDM+CUDA+4K KV)
    usable_weight_vram_bytes = int(6.5 * GIB)
    gguf_q4km_overflow_gib = (m.gguf_q4_k_m_bytes - usable_weight_vram_bytes) / GIB
    gguf_q4km_offload_pct = max(0.0, 100.0 * (m.gguf_q4_k_m_bytes - usable_weight_vram_bytes) / m.gguf_q4_k_m_bytes)

    return {
        "name": m.name,
        "hf_repo": m.hf_repo,
        "hyperparams": {
            "n_layers": m.n_layers,
            "hidden_size": m.hidden_size,
            "hidden_groups_64": m.hidden_size // GROUP_SIZE,
            "intermediate_size": m.intermediate_size,
            "intermediate_groups_64": m.intermediate_size // GROUP_SIZE,
            "n_heads": m.n_heads,
            "n_kv_heads": m.n_kv_heads,
            "head_dim": m.head_dim,
            "kv_dim": m.kv_dim,
            "vocab_size": m.vocab_size,
            "tie_word_embeddings": m.tie_word_embeddings,
            "has_qkv_bias": m.has_qkv_bias,
            "total_params": total_params,
            "mlp_param_fraction_pct": round(100.0 * (m.n_layers * mlp_per_layer) / total_params, 2),
        },
        "llama_cpp_gguf_reference": {
            "q4_k_m_bytes": m.gguf_q4_k_m_bytes,
            "q4_k_m_gib": round(m.gguf_q4_k_m_bytes / GIB, 3),
            "q4_k_m_mib": round(m.gguf_q4_k_m_bytes / MIB, 2),
            "q4_0_bytes": m.gguf_q4_0_bytes,
            "q4_0_gib": round(m.gguf_q4_0_bytes / GIB, 3),
            "q8_0_gib": round(m.gguf_q8_0_bytes / GIB, 3),
            "q4_k_m_overflow_vs_6p5gib_budget_gib": round(max(0.0, gguf_q4km_overflow_gib), 3),
            "q4_k_m_est_cpu_offload_pct": round(gguf_q4km_offload_pct, 1),
        },
        "bsplit_configs": configs,
    }


def main() -> None:
    out = {"models": {}}
    for m in MODELS:
        res = analyze_model(m)
        out["models"][m.name] = res
        hp = res["hyperparams"]
        ll = res["llama_cpp_gguf_reference"]
        print(
            f"\n=== {m.name} ({hp['total_params']/1e9:.2f}B params, MLP={hp['mlp_param_fraction_pct']}%, "
            f"hidden={hp['hidden_size']}=64x{hp['hidden_groups_64']}, inter={hp['intermediate_size']}=64x{hp['intermediate_groups_64']}) ==="
        )
        print(
            f"  llama.cpp GGUF: Q4_K_M={ll['q4_k_m_gib']:.3f} GiB ({ll['q4_k_m_mib']:.1f} MiB) | "
            f"Q4_0={ll['q4_0_gib']:.3f} GiB | est offload vs 6.5GiB budget: {ll['q4_k_m_est_cpu_offload_pct']:.1f}%"
        )
        for cname, c in res["bsplit_configs"].items():
            print(
                f"  {cname:32s} | GPU={c['gpu_vram_mib']:7.1f} MiB ({c['gpu_vram_gib']:.3f} GiB) "
                f"| +4K_KV={c['total_vram_with_4k_fp16_kv_gib']:.3f} GiB "
                f"| CPU={c['cpu_ddr4_ram_mib']:7.1f} MiB ({c['cpu_ddr4_ram_gib']:.3f} GiB) "
                f"| Disk={c['disk_bsplit_gib']:.3f} GiB | <=6.5GiB: {c['fits_rtx2060s_6p5_gib_weight_budget']}"
            )

    out_path = Path(__file__).resolve().parent / "footprint_analysis.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
