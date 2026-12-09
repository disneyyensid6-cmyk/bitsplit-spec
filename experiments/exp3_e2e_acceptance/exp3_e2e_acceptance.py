r"""
Experiment 1B (Subagent 3): End-to-End Real LLM Speculative Draft Acceptance Rate
for BitSplit-Spec on Qwen2.5-0.5B-Instruct.

Measures TRUE end-to-end autoregressive speculative decoding:
  - Draft K tokens with ONLY W_MSB (sharing committed exact Target KV cache)
  - Verify K+1 tokens in parallel with exact W_4 = W_MSB + W_LSB
  - Both Greedy Exact Verification (proving 100.0% bit-exact lossless match vs
    standalone autoregressive W_4 target!) and Leviathan et al. (2023)
    Probabilistic Rejection Sampling (T=0.7)
  - 5 diverse prompts (Russian prose, Rust code, math, JSON extraction, English tech),
    100 generated tokens each (500+ total tokens per config/K/mode)
  - K = 4 and K = 6

Outputs structured JSON to results.json (or BITSPLIT_OUT_JSON).
"""

import os
import json
import math
import time
import platform
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

MODEL_DIR = os.environ.get("BITSPLIT_MODEL_DIR", "Qwen/Qwen2.5-0.5B-Instruct")
OUT_JSON = os.environ.get("BITSPLIT_OUT_JSON", str(Path(__file__).resolve().parent / "results.json"))

GROUP_SIZE = 64
TOKENS_PER_PROMPT = 100
K_VALUES = [4, 6]
PROB_TEMPERATURE = 0.7
PROB_SEED = 2026

PROMPTS = [
    {
        "id": "russian_prose",
        "category": "Russian prose explanation",
        "text": (
            "Подробно объясни на русском языке, как устроен механизм внимания "
            "(self-attention) в архитектуре трансформеров, зачем нужны матрицы "
            "запросов, ключей и значений, и почему используется масштабирование "
            "на корень из размерности. Приведи понятную аналогию из повседневной жизни."
        ),
    },
    {
        "id": "rust_code",
        "category": "Rust programming code generation",
        "text": (
            "Write a complete, well-commented Rust implementation of a generic "
            "LRU Cache (LruCache<K, V>) with O(1) get and put operations, including "
            "a struct definition, methods new, get, put, len, and unit tests "
            "demonstrating eviction behavior."
        ),
    },
    {
        "id": "math_reasoning",
        "category": "Step-by-step math problem",
        "text": (
            "Solve the following multi-step math problem carefully, showing every "
            "algebraic step and checking the final answer: A tank can be filled by "
            "Pipe A in 6 hours, by Pipe B in 8 hours, and emptied by Pipe C in 12 "
            "hours. Pipe A and Pipe B are opened together for 2 hours, then Pipe C "
            "is also opened until the tank is completely full. How many total hours "
            "does it take to fill the tank, and what fraction of the tank did each "
            "pipe contribute?"
        ),
    },
    {
        "id": "json_extraction",
        "category": "Structured JSON extraction",
        "text": (
            "Extract all structured information from the following incident report "
            "into a detailed JSON object with keys 'incident_id', 'timestamp_utc', "
            "'severity', 'affected_services' (array of objects with 'name', 'region', "
            "'downtime_minutes'), 'root_cause', 'mitigation_steps' (array of strings), "
            "and 'follow_up_owners' (array of objects with 'name', 'team', 'action_item'). "
            "Output ONLY valid JSON:\n\n"
            "Report: On 2026-03-14 at 08:42 UTC, incident INC-4821 (Severity: Critical) "
            "impacted three production services. The Auth Gateway in us-east-1 was down "
            "for 37 minutes, the Billing API in eu-west-1 suffered 52 minutes of downtime, "
            "and the Search Indexer in ap-southeast-1 was unavailable for 19 minutes. "
            "Investigation revealed an expired TLS certificate on the internal service "
            "mesh combined with a misconfigured retry storm. Engineers rotated the root "
            "certificate, applied rate limits on the ingress proxy, and drained stale "
            "connection pools. Follow-up actions: Alice Chen (Platform Security) will "
            "automate certificate rotation alerts; Dmitry Volkov (SRE) will add circuit "
            "breakers to the Billing API; Priya Nair (Search Infra) will audit retry "
            "backoff policies."
        ),
    },
    {
        "id": "english_tech",
        "category": "English technical explanation",
        "text": (
            "Give a detailed technical explanation of how virtual memory, page tables, "
            "TLB (Translation Lookaside Buffer), and page faults work together in modern "
            "64-bit operating systems and x86-64 CPUs, including multi-level paging and "
            "copy-on-write during fork()."
        ),
    },
]


# ---------------------------------------------------------------------------
# Fast Walsh-Hadamard Transform (block_size = 64)
# ---------------------------------------------------------------------------
def make_hadamard(n: int, device: str = "cuda", dtype=torch.float32) -> torch.Tensor:
    H = torch.tensor([[1.0]], dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / math.sqrt(n)).to(device=device, dtype=dtype)


def fwht_butterfly(x: torch.Tensor, block_size: int = 64) -> torch.Tensor:
    """Reference O(N log B) butterfly FWHT along the last dimension in blocks of block_size."""
    orig_shape = x.shape
    y = x.reshape(-1, block_size).clone()
    h = 1
    while h < block_size:
        y = y.reshape(-1, block_size // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack([a + b, a - b], dim=2).reshape(-1, block_size)
        h *= 2
    y = y / math.sqrt(block_size)
    return y.reshape(orig_shape)


def apply_fwht_block64(x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
    """Block-64 orthonormal FWHT (mathematically identical to fwht_butterfly, fast on GPU)."""
    B = H.shape[0]
    return (x.reshape(-1, B) @ H).reshape(x.shape)


# ---------------------------------------------------------------------------
# Exact Group-Wise 4-bit Quantization & BitSplit Decompositions
# ---------------------------------------------------------------------------
def quant_4bit_split_2plus2(
    w: torch.Tensor,
    group_size: int = 64,
    naive: bool = False,
    clip: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Exact group-wise asymmetric 4-bit quantization:
      W_4 = s * q + z,   q in {0..15}
      q_hi = q >> 2 (in {0,1,2,3}),   q_lo = q & 3 (in {0,1,2,3})
    If naive=True:
      W_MSB = s * (4*q_hi) + z,       W_LSB = s * q_lo
    If naive=False (zero-centered balanced 2-bit + 2-bit):
      W_MSB = s * (4*q_hi + 1.5) + z, W_LSB = s * (q_lo - 1.5)
    In BOTH cases: W_MSB + W_LSB = s * (4*q_hi + q_lo) + z = W_4 EXACTLY!
    """
    O, I = w.shape
    assert I % group_size == 0, f"Input dim {I} not divisible by group_size {group_size}"
    wg = w.reshape(O, I // group_size, group_size)
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    if clip < 1.0:
        mid = 0.5 * (w_max + w_min)
        half = 0.5 * (w_max - w_min) * clip
        w_min = mid - half
        w_max = mid + half
    s = (w_max - w_min) / 15.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.clamp(torch.round((wg - w_min) / s), 0, 15)
    q_hi = torch.floor(q / 4.0)
    q_lo = q - 4.0 * q_hi

    w4 = (s * q + w_min).reshape(O, I)
    if naive:
        w_msb = (s * (4.0 * q_hi) + w_min).reshape(O, I)
        w_lsb = (s * q_lo).reshape(O, I)
    else:
        w_msb = (s * (4.0 * q_hi + 1.5) + w_min).reshape(O, I)
        w_lsb = (s * (q_lo - 1.5)).reshape(O, I)

    max_err = (w4 - (w_msb + w_lsb)).abs().max().item()
    assert max_err < 1e-5, f"Exact W4 == W_MSB + W_LSB violated: max_err={max_err}"
    return w4, w_msb, w_lsb, max_err


def quant_4bit_ternary158_from_w4(
    w: torch.Tensor,
    group_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Exact SAME 4-bit Target W_4 as Config 3, with MSE-optimal Lloyd-Max
    1.58-bit Ternary MSB: W_MSB = alpha * t, t in {-1, 0, +1} per group of 64,
    and exact residual W_LSB = W_4 - W_MSB so W_MSB + W_LSB == W_4 EXACTLY!
    """
    O, I = w.shape
    wg = w.reshape(O, I // group_size, group_size)
    w_min = wg.amin(dim=-1, keepdim=True)
    w_max = wg.amax(dim=-1, keepdim=True)
    s = (w_max - w_min) / 15.0
    s = torch.where(s == 0, torch.ones_like(s), s)
    q = torch.clamp(torch.round((wg - w_min) / s), 0, 15)
    w4_g = s * q + w_min

    # Alternating Lloyd-Max optimization for ternary {-alpha, 0, +alpha}
    delta = 0.7 * w4_g.abs().mean(dim=-1, keepdim=True)
    for _ in range(5):
        t = torch.where(w4_g > delta, 1.0, torch.where(w4_g < -delta, -1.0, 0.0))
        nz = (t != 0).float()
        alpha = (w4_g.abs() * nz).sum(dim=-1, keepdim=True) / nz.sum(dim=-1, keepdim=True).clamp(min=1.0)
        delta = 0.5 * alpha
    t = torch.where(w4_g > delta, 1.0, torch.where(w4_g < -delta, -1.0, 0.0))
    nz = (t != 0).float()
    alpha = (w4_g.abs() * nz).sum(dim=-1, keepdim=True) / nz.sum(dim=-1, keepdim=True).clamp(min=1.0)

    w4 = w4_g.reshape(O, I)
    w_msb = (alpha * t).reshape(O, I)
    w_lsb = w4 - w_msb
    max_err = (w4 - (w_msb + w_lsb)).abs().max().item()
    assert max_err < 1e-5, f"Exact W4 == W_MSB + W_LSB violated: max_err={max_err}"
    return w4, w_msb, w_lsb, max_err


def quant_ternary12_shared_2bit_lsb(
    w: torch.Tensor,
    group_size: int = 64,
    clip: float = 0.80,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Exact 3.58-bit uniform decomposition (1.58-bit Ternary MSB + 2-bit LSB, shared scale):
      t in {-1, 0, +1} (3 levels),  q_lo in {0, 1, 2, 3} -> (q_lo - 1.5) (4 levels)
      W_MSB = s * (4 * t)
      W_LSB = s * (q_lo - 1.5)
      W_target = W_MSB + W_LSB = s * (4*t + q_lo - 1.5) in {-5.5, -4.5, ..., +5.5} * s
    12 exact gap-free symmetric levels, zero-centered!
    """
    O, I = w.shape
    wg = w.reshape(O, I // group_size, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True) * clip
    s = amax / 5.5
    s = torch.where(s == 0, torch.ones_like(s), s)
    q12 = torch.clamp(torch.round(wg / s + 5.5), 0, 11)
    t = torch.floor(q12 / 4.0) - 1.0  # {-1, 0, +1}
    q_lo = q12 - 4.0 * (t + 1.0)      # {0, 1, 2, 3}
    w_msb = (s * (4.0 * t)).reshape(O, I)
    w_lsb = (s * (q_lo - 1.5)).reshape(O, I)
    w_target = w_msb + w_lsb
    max_err = (w_target - (w_msb + w_lsb)).abs().max().item()
    assert max_err == 0.0
    return w_target, w_msb, w_lsb, max_err


def sqnr_db(ref: torch.Tensor, approx: torch.Tensor) -> float:
    sig = (ref.double() ** 2).sum().item()
    err = ((ref.double() - approx.double()) ** 2).sum().item()
    if err <= 0.0:
        return 999.0
    return 10.0 * math.log10(sig / err)


# ---------------------------------------------------------------------------
# BitSplit Linear Layer & Model Builder
# ---------------------------------------------------------------------------
class BitSplitLinear(nn.Module):
    """
    Exact BitSplit linear layer:
      - mode == 'draft':        uses ONLY w_msb
      - mode == 'target_split': uses exact reconstructed (w_msb + w_lsb)
      - mode == 'target_raw':   uses exact w_target directly (for standalone W_4 reference!)
    """
    def __init__(
        self,
        w_target: torch.Tensor,
        w_msb: torch.Tensor,
        w_lsb: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        H: Optional[torch.Tensor] = None,
        is_split: bool = True,
    ):
        super().__init__()
        self.is_split = is_split
        self.register_buffer("w_target", w_target)
        if is_split:
            self.register_buffer("w_msb", w_msb)
            # Reconstruct exact additive target from split tensors W_MSB + W_LSB
            self.register_buffer("w_split_sum", w_msb + w_lsb)
        else:
            self.w_msb = None
            self.w_split_sum = None
        if bias is not None:
            self.register_buffer("bias", bias.detach().clone())
        else:
            self.bias = None
        self.H = H
        self.mode = "target_raw"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.H is not None:
            x = apply_fwht_block64(x, self.H)
        if not self.is_split or self.mode == "target_raw":
            return F.linear(x, self.w_target, self.bias)
        elif self.mode == "draft":
            return F.linear(x, self.w_msb, self.bias)
        elif self.mode == "target_split":
            return F.linear(x, self.w_split_sum, self.bias)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")


def set_model_mode(model: nn.Module, mode: str) -> None:
    for m in model.modules():
        if isinstance(m, BitSplitLinear):
            m.mode = mode


def build_config_model(
    base_state: Dict[str, torch.Tensor],
    model: nn.Module,
    H: torch.Tensor,
    cfg: dict,
    device: str = "cuda",
) -> dict:
    """
    Configure all layers of Qwen2.5-0.5B-Instruct in-place according to cfg,
    and return exact quantization diagnostics (weight SQNR, norm ratio, max W4-(Wmsb+Wlsb) err).
    """
    max_split_err = 0.0
    mlp_w4_sig, mlp_w4_err = 0.0, 0.0
    mlp_msb_sig, mlp_msb_err = 0.0, 0.0
    mlp_msb_norm_sq, mlp_w4_norm_sq = 0.0, 0.0
    n_split_layers = 0
    n_4bit_only_layers = 0

    with torch.no_grad():
        # Embed + tied LM-head kept 4-bit (group_size=64) across all configs
        emb_w = base_state["model.embed_tokens.weight"].to(device)
        emb_w4, _, _, _ = quant_4bit_split_2plus2(emb_w, GROUP_SIZE, naive=False)
        model.model.embed_tokens.weight.copy_(emb_w4)

        for li, layer in enumerate(model.model.layers):
            # Attention projections: q_proj, k_proj, v_proj, o_proj
            for pn in ["q_proj", "k_proj", "v_proj", "o_proj"]:
                w = base_state[f"model.layers.{li}.self_attn.{pn}.weight"].to(device)
                bk = f"model.layers.{li}.self_attn.{pn}.bias"
                b = base_state[bk].to(device) if bk in base_state else None
                if cfg["split_attn"]:
                    wt, wm, wl, err = quant_4bit_split_2plus2(
                        w, GROUP_SIZE, naive=cfg.get("naive", False)
                    )
                    max_split_err = max(max_split_err, err)
                    setattr(layer.self_attn, pn, BitSplitLinear(wt, wm, wl, b, None, is_split=True))
                    n_split_layers += 1
                else:
                    wt, _, _, _ = quant_4bit_split_2plus2(w, GROUP_SIZE, naive=False)
                    setattr(layer.self_attn, pn, BitSplitLinear(wt, wt, None, b, None, is_split=False))
                    n_4bit_only_layers += 1

            # MLP / FFN projections: gate_proj, up_proj, down_proj
            for pn in ["gate_proj", "up_proj", "down_proj"]:
                w = base_state[f"model.layers.{li}.mlp.{pn}.weight"].to(device)
                use_H = H if cfg["hadamard_mlp"] else None
                w_rot = apply_fwht_block64(w, H) if use_H is not None else w
                mtype = cfg["mlp_type"]
                if mtype == "naive2":
                    wt, wm, wl, err = quant_4bit_split_2plus2(w_rot, GROUP_SIZE, naive=True)
                elif mtype == "zc2":
                    wt, wm, wl, err = quant_4bit_split_2plus2(
                        w_rot, GROUP_SIZE, naive=False, clip=cfg.get("clip", 1.0)
                    )
                elif mtype == "ternary158_w4":
                    wt, wm, wl, err = quant_4bit_ternary158_from_w4(w_rot, GROUP_SIZE)
                elif mtype == "ternary12_2bitlsb":
                    wt, wm, wl, err = quant_ternary12_shared_2bit_lsb(
                        w_rot, GROUP_SIZE, clip=cfg.get("clip", 0.80)
                    )
                else:
                    raise ValueError(f"Unknown mlp_type: {mtype}")

                max_split_err = max(max_split_err, err)
                mlp_w4_sig += (w_rot.double() ** 2).sum().item()
                mlp_w4_err += ((w_rot.double() - wt.double()) ** 2).sum().item()
                mlp_msb_sig += (wt.double() ** 2).sum().item()
                mlp_msb_err += ((wt.double() - wm.double()) ** 2).sum().item()
                mlp_w4_norm_sq += (wt.double() ** 2).sum().item()
                mlp_msb_norm_sq += (wm.double() ** 2).sum().item()

                setattr(layer.mlp, pn, BitSplitLinear(wt, wm, wl, None, use_H, is_split=True))
                n_split_layers += 1

    torch.cuda.empty_cache()
    return {
        "n_split_linear_layers": n_split_layers,
        "n_4bit_only_linear_layers": n_4bit_only_layers,
        "max_abs_w4_minus_wmsb_plus_wlsb": max_split_err,
        "mlp_target_sqnr_db": 10.0 * math.log10(mlp_w4_sig / max(mlp_w4_err, 1e-30)),
        "mlp_msb_vs_target_sqnr_db": 10.0 * math.log10(mlp_msb_sig / max(mlp_msb_err, 1e-30)),
        "mlp_msb_to_target_rms_ratio": math.sqrt(mlp_msb_norm_sq / max(mlp_w4_norm_sq, 1e-30)),
    }


# ---------------------------------------------------------------------------
# KV Cache Helper & Standalone Reference Target Decoding
# ---------------------------------------------------------------------------
def truncate_cache(cache: DynamicCache, target_len: int) -> None:
    cur_len = cache.get_seq_length()
    to_remove = cur_len - target_len
    if to_remove > 0:
        # In transformers 5.15+, negative int removes that many tokens from the tail
        cache.crop(-to_remove)
    assert cache.get_seq_length() == target_len, (
        f"Cache truncate failed: got {cache.get_seq_length()}, expected {target_len}"
    )


@torch.no_grad()
def greedy_target_reference(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    num_tokens: int,
) -> List[int]:
    """
    Standalone single-token autoregressive greedy decoding using exact Target W_4
    (mode='target_raw'), with KV cache. Serves as ground-truth target sequence
    to prove 100.0% lossless exact match of speculative decoding.
    """
    set_model_mode(model, "target_raw")
    cache = DynamicCache()
    out = model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
    tok = int(out.logits[0, -1, :].argmax().item())
    generated = [tok]
    for _ in range(num_tokens - 1):
        inp = torch.tensor([[tok]], device=prompt_ids.device, dtype=torch.long)
        out = model(input_ids=inp, past_key_values=cache, use_cache=True)
        tok = int(out.logits[0, -1, :].argmax().item())
        generated.append(tok)
    return generated


# ---------------------------------------------------------------------------
# TRUE End-to-End Autoregressive Speculative Decoding (Greedy & Probabilistic)
# ---------------------------------------------------------------------------
@torch.no_grad()
def speculative_decode(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    num_tokens: int,
    K: int,
    mode: str = "greedy",
    temperature: float = 0.7,
    seed: int = 2026,
) -> dict:
    """
    TRUE end-to-end speculative decoding:
      1. Prefill prompt with exact Target (W_MSB + W_LSB) -> emit first token y_0.
      2. Loop until >= num_tokens generated:
         a) Draft K tokens autoregressively using ONLY W_MSB (appending temp draft KV
            to shared committed Target KV cache).
         b) Rollback temporary draft KV entries to committed Target KV length.
         c) Verify [pending_token, d_1, ..., d_K] in 1 parallel Target pass (W_MSB + W_LSB).
         d) Accept / reject via either Greedy Exact Match or Leviathan et al. (2023)
            Lossless Probabilistic Rejection Sampling.
         e) Crop Target KV cache to committed_len + 1 + n_accepted; set new pending_token.
    """
    assert mode in ("greedy", "probabilistic")
    device = prompt_ids.device
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    # Prefill with exact Target W_MSB + W_LSB
    set_model_mode(model, "target_split")
    cache = DynamicCache()
    out = model(input_ids=prompt_ids, past_key_values=cache, use_cache=True)
    logits_0 = out.logits[0, -1, :]
    if mode == "greedy":
        y0 = int(logits_0.argmax().item())
    else:
        p0 = F.softmax(logits_0 / temperature, dim=-1)
        y0 = int(torch.multinomial(p0, num_samples=1, generator=rng).item())

    generated = [y0]
    pending_token = y0
    committed_len = prompt_ids.shape[1]
    assert cache.get_seq_length() == committed_len

    verify_steps = 0
    total_accepted = 0
    total_evaluated = 0
    total_drafted = 0
    total_emitted_in_spec = 0
    tv_overlap_sum = 0.0
    accepted_hist = [0] * (K + 1)

    t0 = time.perf_counter()
    while len(generated) < num_tokens:
        verify_steps += 1

        # --- Step A: Draft K tokens using ONLY W_MSB ---
        set_model_mode(model, "draft")
        cur_tok = pending_token
        draft_tokens: List[int] = []
        draft_probs: List[torch.Tensor] = []
        for _ in range(K):
            inp = torch.tensor([[cur_tok]], device=device, dtype=torch.long)
            d_out = model(input_ids=inp, past_key_values=cache, use_cache=True)
            d_logits = d_out.logits[0, -1, :]
            if mode == "greedy":
                d_tok = int(d_logits.argmax().item())
            else:
                q_j = F.softmax(d_logits / temperature, dim=-1)
                d_tok = int(torch.multinomial(q_j, num_samples=1, generator=rng).item())
                draft_probs.append(q_j)
            draft_tokens.append(d_tok)
            cur_tok = d_tok

        # Rollback temporary draft KV entries so Target sees exact committed KV
        truncate_cache(cache, committed_len)

        # --- Step B: Verify K+1 tokens in parallel with exact W_MSB + W_LSB ---
        set_model_mode(model, "target_split")
        verify_seq = [pending_token] + draft_tokens
        v_inp = torch.tensor([verify_seq], device=device, dtype=torch.long)
        v_out = model(input_ids=v_inp, past_key_values=cache, use_cache=True)
        v_logits = v_out.logits[0]  # [K+1, vocab_size]

        # --- Step C: Exact Accept / Reject ---
        n_accepted = 0
        n_evaluated = 0
        next_pending = None

        if mode == "greedy":
            for j in range(K):
                n_evaluated += 1
                t_tok = int(v_logits[j].argmax().item())
                if draft_tokens[j] == t_tok:
                    generated.append(t_tok)
                    n_accepted += 1
                else:
                    generated.append(t_tok)
                    next_pending = t_tok
                    break
            if next_pending is None:
                bonus_tok = int(v_logits[K].argmax().item())
                generated.append(bonus_tok)
                next_pending = bonus_tok
        else:
            for j in range(K):
                n_evaluated += 1
                p_j = F.softmax(v_logits[j] / temperature, dim=-1)
                q_j = draft_probs[j]
                tv_overlap_sum += torch.minimum(p_j, q_j).sum().item()
                d_tok = draft_tokens[j]
                accept_prob = min(1.0, p_j[d_tok].item() / max(q_j[d_tok].item(), 1e-12))
                u = torch.rand((), generator=rng, device=device).item()
                if u <= accept_prob:
                    generated.append(d_tok)
                    n_accepted += 1
                else:
                    res = torch.clamp(p_j - q_j, min=0.0)
                    res_sum = res.sum().item()
                    if res_sum > 1e-12:
                        corr_tok = int(torch.multinomial(res / res_sum, num_samples=1, generator=rng).item())
                    else:
                        corr_tok = int(torch.multinomial(p_j, num_samples=1, generator=rng).item())
                    generated.append(corr_tok)
                    next_pending = corr_tok
                    break
            if next_pending is None:
                p_bonus = F.softmax(v_logits[K] / temperature, dim=-1)
                bonus_tok = int(torch.multinomial(p_bonus, num_samples=1, generator=rng).item())
                generated.append(bonus_tok)
                next_pending = bonus_tok

        # --- Step D: Commit Target KV entries for pending_token + accepted drafts ---
        committed_len = committed_len + 1 + n_accepted
        truncate_cache(cache, committed_len)
        pending_token = next_pending

        total_accepted += n_accepted
        total_evaluated += n_evaluated
        total_drafted += K
        total_emitted_in_spec += (1 + n_accepted)
        accepted_hist[n_accepted] += 1

    elapsed_s = time.perf_counter() - t0
    alpha_seq = total_accepted / max(total_evaluated, 1)
    draft_util = total_accepted / max(total_drafted, 1)
    mean_tokens_per_step = total_emitted_in_spec / max(verify_steps, 1)
    res = {
        "generated_tokens": generated,
        "num_generated_total": len(generated),
        "verify_steps": verify_steps,
        "total_accepted": total_accepted,
        "total_evaluated_drafts": total_evaluated,
        "total_drafted": total_drafted,
        "total_emitted_in_spec": total_emitted_in_spec,
        "alpha_per_token": alpha_seq,
        "draft_utilization": draft_util,
        "mean_tokens_per_step": mean_tokens_per_step,
        "accepted_hist": accepted_hist,
        "elapsed_s": elapsed_s,
    }
    if mode == "probabilistic":
        res["analytical_tv_overlap"] = tv_overlap_sum / max(total_evaluated, 1)
    return res


@torch.no_grad()
def verify_leviathan_lossless_theorem(
    model: nn.Module,
    prompt_ids: torch.Tensor,
    temperature: float = 0.7,
    n_trials: int = 20000,
    seed: int = 12345,
) -> dict:
    """
    Numerical verification of Leviathan et al. (2023) lossless rejection sampling:
    On real draft (W_MSB) and target (W_4) logits at a prompt boundary, draw
    n_trials samples via speculative rejection sampling and compare empirical
    histogram against exact target distribution p_target.
    """
    set_model_mode(model, "target_split")
    lt = model(input_ids=prompt_ids, use_cache=False).logits[0, -1, :]
    set_model_mode(model, "draft")
    ld = model(input_ids=prompt_ids, use_cache=False).logits[0, -1, :]

    p = F.softmax(lt / temperature, dim=-1)
    q = F.softmax(ld / temperature, dim=-1)
    exact_alpha = torch.minimum(p, q).sum().item()

    rng = torch.Generator(device=prompt_ids.device)
    rng.manual_seed(seed)
    d = torch.multinomial(q, num_samples=n_trials, replacement=True, generator=rng)
    u = torch.rand(n_trials, device=prompt_ids.device, generator=rng)
    acc_prob = torch.clamp(p[d] / q[d].clamp(min=1e-12), max=1.0)
    accepted = u <= acc_prob

    res = torch.clamp(p - q, min=0.0)
    res_prob = res / res.sum().clamp(min=1e-12)
    n_rej = int((~accepted).sum().item())
    corr = torch.multinomial(res_prob, num_samples=max(n_rej, 1), replacement=True, generator=rng)
    emitted = d.clone()
    if n_rej > 0:
        emitted[~accepted] = corr[:n_rej]

    emp_counts = torch.bincount(emitted, minlength=p.shape[0]).float()
    emp_dist = emp_counts / n_trials
    l1_tv_dist = 0.5 * (emp_dist - p).abs().sum().item()
    # Compare with direct sampling from p with same n_trials (Monte Carlo floor)
    direct = torch.multinomial(p, num_samples=n_trials, replacement=True, generator=rng)
    direct_dist = torch.bincount(direct, minlength=p.shape[0]).float() / n_trials
    mc_floor_tv = 0.5 * (direct_dist - p).abs().sum().item()

    return {
        "n_trials": n_trials,
        "temperature": temperature,
        "exact_analytical_alpha": exact_alpha,
        "empirical_accept_rate": accepted.float().mean().item(),
        "spec_vs_target_tv_distance": l1_tv_dist,
        "direct_target_mc_floor_tv_distance": mc_floor_tv,
    }


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = "cuda"
    assert torch.cuda.is_available(), "CUDA GPU required"

    t_start = time.perf_counter()
    print("=" * 90)
    print("Experiment 1B: End-to-End BitSplit-Spec Speculative Decoding on Qwen2.5-0.5B-Instruct")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    print("=" * 90)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).to(device)
    model.eval()

    # Keep pristine FP32 weights on CPU for exact config reconstruction
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # Build orthonormal H_64 and verify equivalence with butterfly FWHT
    H64 = make_hadamard(GROUP_SIZE, device=device, dtype=torch.float32)
    x_chk = torch.randn(8, 896, device=device, dtype=torch.float32)
    fwht_err = (fwht_butterfly(x_chk, GROUP_SIZE) - apply_fwht_block64(x_chk, H64)).abs().max().item()
    ortho_err = (H64 @ H64.T - torch.eye(GROUP_SIZE, device=device)).abs().max().item()
    print(f"FWHT-64 butterfly vs H64 max err: {fwht_err:.2e} | Orthonormality err: {ortho_err:.2e}")
    assert fwht_err < 1e-5 and ortho_err < 1e-5

    # Prepare tokenized prompts & FP32 baseline trajectories (for target-vs-FP32 KL check)
    prepared_prompts = []
    fp32_refs = {}
    print("\nPreparing 5 prompts & FP32 reference trajectories...")
    with torch.no_grad():
        for p in PROMPTS:
            chat_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": p["text"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inp_ids = tokenizer(chat_text, return_tensors="pt").input_ids.to(device)
            # Generate 100 FP32 tokens for target KL fidelity measurement
            out_fp32 = model.generate(inp_ids, max_new_tokens=TOKENS_PER_PROMPT, do_sample=False, use_cache=True)
            fp32_logits = model(out_fp32[:, :-1], use_cache=False).logits[0, inp_ids.shape[1] - 1 :, :].cpu()
            fp32_refs[p["id"]] = (out_fp32.cpu(), fp32_logits)
            prepared_prompts.append({
                "id": p["id"],
                "category": p["category"],
                "prompt_len": int(inp_ids.shape[1]),
                "input_ids": inp_ids,
            })
            print(f"  [{p['id']:16s}] prompt_tokens={inp_ids.shape[1]:3d}")

    configs = [
        {
            "id": "config1_naive_2bit_all",
            "label": "Config 1: Naive 2-bit MSB (No Hadamard, ALL linear layers split)",
            "split_attn": True,
            "hadamard_mlp": False,
            "mlp_type": "naive2",
            "naive": True,
            "clip": 1.0,
        },
        {
            "id": "config2_zc_2bit_mlp_noh",
            "label": "Config 2: Zero-centered 2-bit MSB (No Hadamard; Attn/Emb/LM 4-bit, MLP split)",
            "split_attn": False,
            "hadamard_mlp": False,
            "mlp_type": "zc2",
            "naive": False,
            "clip": 1.0,
        },
        {
            "id": "config3_fwht_zc_2bit_mlp",
            "label": "Config 3: FWHT(64) + Zero-centered 2-bit MSB (Attn 4-bit, MLP split, unclipped)",
            "split_attn": False,
            "hadamard_mlp": True,
            "mlp_type": "zc2",
            "naive": False,
            "clip": 1.0,
        },
        {
            "id": "config3b_fwht_balanced_2bit_mlp",
            "label": "Config 3b: FWHT(64) + Optimal Balanced-Clipped ZC 2-bit MSB (clip=0.88, norm-matched)",
            "split_attn": False,
            "hadamard_mlp": True,
            "mlp_type": "zc2",
            "naive": False,
            "clip": 0.88,
        },
        {
            "id": "config4_fwht_ternary_158_mlp",
            "label": "Config 4: FWHT(64) + Optimal 1.58-bit Ternary MSB + exact W4 residual LSB (Attn 4-bit, MLP split)",
            "split_attn": False,
            "hadamard_mlp": True,
            "mlp_type": "ternary158_w4",
            "naive": False,
            "clip": 1.0,
        },
        {
            "id": "config4b_fwht_ternary12_2bitlsb_mlp",
            "label": "Config 4b: FWHT(64) + Uniform 1.58-bit Ternary MSB + 2-bit LSB (3.58b exact, clip=0.80)",
            "split_attn": False,
            "hadamard_mlp": True,
            "mlp_type": "ternary12_2bitlsb",
            "naive": False,
            "clip": 0.80,
        },
    ]

    all_results = {
        "experiment": "Experiment 1B: End-to-End Real LLM Speculative Draft Acceptance Rate for BitSplit-Spec",
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "model_dir": MODEL_DIR,
        "dtype": "float32",
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "group_size": GROUP_SIZE,
        "tokens_per_prompt": TOKENS_PER_PROMPT,
        "num_prompts": len(PROMPTS),
        "total_target_tokens_per_eval": TOKENS_PER_PROMPT * len(PROMPTS),
        "k_values": K_VALUES,
        "prob_temperature": PROB_TEMPERATURE,
        "prob_seed": PROB_SEED,
        "fwht_verification": {
            "block_size": GROUP_SIZE,
            "butterfly_vs_matrix_max_abs_err": fwht_err,
            "orthonormality_max_abs_err": ortho_err,
        },
        "prompts": [
            {"id": p["id"], "category": p["category"], "prompt_len": p["prompt_len"]}
            for p in prepared_prompts
        ],
        "configs": {},
    }

    for cfg in configs:
        cid = cfg["id"]
        print("\n" + "=" * 90)
        print(f"RUNNING {cfg['label']}")
        print("=" * 90)
        q_stats = build_config_model(base_state, model, H64, cfg, device=device)
        print(
            f"  Quantization check: split_layers={q_stats['n_split_linear_layers']}, "
            f"4bit_only={q_stats['n_4bit_only_linear_layers']}, "
            f"max|W4-(Wmsb+Wlsb)|={q_stats['max_abs_w4_minus_wmsb_plus_wlsb']:.2e}, "
            f"MLP W4 SQNR={q_stats['mlp_target_sqnr_db']:.2f} dB, "
            f"MLP MSB-vs-W4 SQNR={q_stats['mlp_msb_vs_target_sqnr_db']:.2f} dB, "
            f"||Wmsb||/||W4||={q_stats['mlp_msb_to_target_rms_ratio']:.4f}"
        )

        # Measure Target W_4 KL vs FP32 across all 5 prompts
        tgt_kl_list = []
        with torch.no_grad():
            set_model_mode(model, "target_split")
            for p in prepared_prompts:
                out_fp32, fp32_logits = fp32_refs[p["id"]]
                tgt_logits = model(out_fp32[:, :-1].to(device), use_cache=False).logits[0, p["prompt_len"] - 1 :, :]
                kl_val = F.kl_div(
                    F.log_softmax(tgt_logits, dim=-1),
                    F.softmax(fp32_logits.to(device), dim=-1),
                    reduction="batchmean",
                ).item()
                tgt_kl_list.append(kl_val)
        q_stats["target_kl_vs_fp32_mean"] = sum(tgt_kl_list) / len(tgt_kl_list)
        print(f"  Target W_4 fidelity: mean KL(FP32 || W_4) = {q_stats['target_kl_vs_fp32_mean']:.4f}")

        # Generate standalone autoregressive W_4 greedy reference tokens (100 + max(K)) for every prompt
        ref_len = TOKENS_PER_PROMPT + max(K_VALUES) + 1
        greedy_refs: Dict[str, List[int]] = {}
        ref_samples: Dict[str, str] = {}
        for p in prepared_prompts:
            refs = greedy_target_reference(model, p["input_ids"], ref_len)
            greedy_refs[p["id"]] = refs
            ref_samples[p["id"]] = tokenizer.decode(refs[:TOKENS_PER_PROMPT], skip_special_tokens=True)[:160]

        # Run Leviathan lossless sampling theorem numerical check on Config 3
        leviathan_check = None
        if cid == "config3_fwht_zc_2bit_mlp":
            leviathan_check = verify_leviathan_lossless_theorem(
                model, prepared_prompts[4]["input_ids"], temperature=PROB_TEMPERATURE
            )
            print(
                f"  Leviathan lossless check (20k trials): exact_alpha={leviathan_check['exact_analytical_alpha']*100:.2f}%, "
                f"emp_alpha={leviathan_check['empirical_accept_rate']*100:.2f}%, "
                f"TV(spec,target)={leviathan_check['spec_vs_target_tv_distance']:.4f} "
                f"(direct MC floor={leviathan_check['direct_target_mc_floor_tv_distance']:.4f})"
            )

        cfg_res = {
            "label": cfg["label"],
            "params": {k: v for k, v in cfg.items() if k not in ("id", "label")},
            "quantization_stats": q_stats,
            "target_sample_snippets": ref_samples,
            "greedy": {},
            "probabilistic": {},
        }
        if leviathan_check is not None:
            cfg_res["leviathan_lossless_check"] = leviathan_check

        # Evaluate Greedy & Probabilistic for K=4 and K=6
        for K in K_VALUES:
            k_key = f"K={K}"

            # --- 1. Greedy Exact Match ---
            g_prompts = {}
            g_tot_acc = g_tot_eval = g_tot_draft = g_tot_emit = g_tot_steps = 0
            g_exact_100_matched = 0
            g_exact_all_matched = 0
            g_exact_all_total = 0

            for p in prepared_prompts:
                pid = p["id"]
                r = speculative_decode(
                    model, p["input_ids"], TOKENS_PER_PROMPT, K=K, mode="greedy"
                )
                gen = r["generated_tokens"]
                ref = greedy_refs[pid]
                matched_100 = sum(1 for a, b in zip(gen[:TOKENS_PER_PROMPT], ref[:TOKENS_PER_PROMPT]) if a == b)
                matched_all = sum(1 for a, b in zip(gen, ref[: len(gen)]) if a == b)
                assert matched_100 == TOKENS_PER_PROMPT, (
                    f"LOSSLESSNESS VIOLATION in {cid} K={K} {pid}: matched {matched_100}/{TOKENS_PER_PROMPT}!"
                )
                assert matched_all == len(gen), (
                    f"LOSSLESSNESS VIOLATION (overshoot) in {cid} K={K} {pid}: matched {matched_all}/{len(gen)}!"
                )

                g_exact_100_matched += matched_100
                g_exact_all_matched += matched_all
                g_exact_all_total += len(gen)
                g_tot_acc += r["total_accepted"]
                g_tot_eval += r["total_evaluated_drafts"]
                g_tot_draft += r["total_drafted"]
                g_tot_emit += r["total_emitted_in_spec"]
                g_tot_steps += r["verify_steps"]

                g_prompts[pid] = {
                    "category": p["category"],
                    "exact_match_100": f"{matched_100}/{TOKENS_PER_PROMPT}",
                    "exact_match_all": f"{matched_all}/{len(gen)}",
                    "exact_match_pct": 100.0 * matched_100 / TOKENS_PER_PROMPT,
                    "verify_steps": r["verify_steps"],
                    "total_accepted": r["total_accepted"],
                    "total_evaluated_drafts": r["total_evaluated_drafts"],
                    "alpha_pct": r["alpha_per_token"] * 100.0,
                    "draft_utilization_pct": r["draft_utilization"] * 100.0,
                    "mean_tokens_per_step": r["mean_tokens_per_step"],
                    "accepted_hist": r["accepted_hist"],
                    "elapsed_s": round(r["elapsed_s"], 3),
                }

            g_alpha = g_tot_acc / max(g_tot_eval, 1)
            g_tau = g_tot_emit / max(g_tot_steps, 1)
            g_util = g_tot_acc / max(g_tot_draft, 1)
            g_geom_tau = (1.0 - g_alpha ** (K + 1)) / (1.0 - g_alpha) if g_alpha < 0.999999 else float(K + 1)

            cfg_res["greedy"][k_key] = {
                "overall": {
                    "exact_match_tokens_500": f"{g_exact_100_matched}/{TOKENS_PER_PROMPT * len(PROMPTS)}",
                    "exact_match_all_emitted": f"{g_exact_all_matched}/{g_exact_all_total}",
                    "exact_match_pct": 100.0 * g_exact_100_matched / (TOKENS_PER_PROMPT * len(PROMPTS)),
                    "verify_steps": g_tot_steps,
                    "total_accepted": g_tot_acc,
                    "total_evaluated_drafts": g_tot_eval,
                    "total_drafted": g_tot_draft,
                    "total_emitted_in_spec": g_tot_emit,
                    "alpha_pct": g_alpha * 100.0,
                    "draft_utilization_pct": g_util * 100.0,
                    "mean_tokens_per_step": g_tau,
                    "iid_geometric_predicted_tau": g_geom_tau,
                },
                "per_prompt": g_prompts,
            }

            print(
                f"  [Greedy {k_key}] Match={g_exact_100_matched}/500 (100.0%) | "
                f"alpha={g_alpha*100:5.2f}% | mean_toks/step={g_tau:.3f} (geom={g_geom_tau:.3f}) | "
                f"by prompt: "
                + ", ".join(f"{pid[:4]}={g_prompts[pid]['alpha_pct']:.1f}%({g_prompts[pid]['mean_tokens_per_step']:.2f})" for pid in g_prompts)
            )

            # --- 2. Probabilistic Rejection Sampling (Leviathan et al., T=0.7) ---
            p_prompts = {}
            p_tot_acc = p_tot_eval = p_tot_draft = p_tot_emit = p_tot_steps = 0
            p_tv_weighted_sum = 0.0

            for idx, p in enumerate(prepared_prompts):
                pid = p["id"]
                r = speculative_decode(
                    model,
                    p["input_ids"],
                    TOKENS_PER_PROMPT,
                    K=K,
                    mode="probabilistic",
                    temperature=PROB_TEMPERATURE,
                    seed=PROB_SEED + idx * 100 + K,
                )
                p_tot_acc += r["total_accepted"]
                p_tot_eval += r["total_evaluated_drafts"]
                p_tot_draft += r["total_drafted"]
                p_tot_emit += r["total_emitted_in_spec"]
                p_tot_steps += r["verify_steps"]
                p_tv_weighted_sum += r["analytical_tv_overlap"] * r["total_evaluated_drafts"]

                p_prompts[pid] = {
                    "category": p["category"],
                    "verify_steps": r["verify_steps"],
                    "total_accepted": r["total_accepted"],
                    "total_evaluated_drafts": r["total_evaluated_drafts"],
                    "alpha_pct": r["alpha_per_token"] * 100.0,
                    "analytical_tv_overlap_pct": r["analytical_tv_overlap"] * 100.0,
                    "draft_utilization_pct": r["draft_utilization"] * 100.0,
                    "mean_tokens_per_step": r["mean_tokens_per_step"],
                    "accepted_hist": r["accepted_hist"],
                    "elapsed_s": round(r["elapsed_s"], 3),
                }

            p_alpha = p_tot_acc / max(p_tot_eval, 1)
            p_tv = p_tv_weighted_sum / max(p_tot_eval, 1)
            p_tau = p_tot_emit / max(p_tot_steps, 1)
            p_util = p_tot_acc / max(p_tot_draft, 1)
            p_geom_tau = (1.0 - p_alpha ** (K + 1)) / (1.0 - p_alpha) if p_alpha < 0.999999 else float(K + 1)

            cfg_res["probabilistic"][k_key] = {
                "overall": {
                    "temperature": PROB_TEMPERATURE,
                    "verify_steps": p_tot_steps,
                    "total_accepted": p_tot_acc,
                    "total_evaluated_drafts": p_tot_eval,
                    "total_drafted": p_tot_draft,
                    "total_emitted_in_spec": p_tot_emit,
                    "alpha_pct": p_alpha * 100.0,
                    "analytical_tv_overlap_pct": p_tv * 100.0,
                    "draft_utilization_pct": p_util * 100.0,
                    "mean_tokens_per_step": p_tau,
                    "iid_geometric_predicted_tau": p_geom_tau,
                },
                "per_prompt": p_prompts,
            }

            print(
                f"  [Prob   {k_key}] T={PROB_TEMPERATURE} | emp_alpha={p_alpha*100:5.2f}% "
                f"(TV={p_tv*100:5.2f}%) | mean_toks/step={p_tau:.3f} (geom={p_geom_tau:.3f}) | "
                f"by prompt: "
                + ", ".join(f"{pid[:4]}={p_prompts[pid]['alpha_pct']:.1f}%({p_prompts[pid]['mean_tokens_per_step']:.2f})" for pid in p_prompts)
            )

        all_results["configs"][cid] = cfg_res

    all_results["total_wall_time_s"] = round(time.perf_counter() - t_start, 2)

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 90)
    print(f"DONE in {all_results['total_wall_time_s']:.1f}s! Full results saved to {OUT_JSON}")
    print("=" * 90)

    # Print clean summary table
    print("\n=== SUMMARY TABLE (5 Prompts x 100 Tokens = 500 Tokens Total) ===")
    print(
        f"{'Config':36s} | {'Match':>7s} | "
        f"{'Gr K=4 a% / tau':>15s} | {'Gr K=6 a% / tau':>15s} | "
        f"{'Pr K=4 a% / tau':>15s} | {'Pr K=6 a% / tau':>15s}"
    )
    print("-" * 116)
    for cfg in configs:
        cid = cfg["id"]
        c = all_results["configs"][cid]
        g4 = c["greedy"]["K=4"]["overall"]
        g6 = c["greedy"]["K=6"]["overall"]
        p4 = c["probabilistic"]["K=4"]["overall"]
        p6 = c["probabilistic"]["K=6"]["overall"]
        print(
            f"{cid:36s} | {g4['exact_match_tokens_500']:>7s} | "
            f"{g4['alpha_pct']:5.1f}% / {g4['mean_tokens_per_step']:5.3f} | "
            f"{g6['alpha_pct']:5.1f}% / {g6['mean_tokens_per_step']:5.3f} | "
            f"{p4['alpha_pct']:5.1f}% / {p4['mean_tokens_per_step']:5.3f} | "
            f"{p6['alpha_pct']:5.1f}% / {p6['mean_tokens_per_step']:5.3f}"
        )


if __name__ == "__main__":
    main()
