"""
Reproducible Head-to-Head Prefill + Decode Benchmark:
Zero-PCIe BitSplit-Spec (bitsplit_llm.exe) vs llama.cpp (llama-completion / llama-bench)
on Qwen2.5-14B-Instruct (ctx=4096, FP16 KV, greedy temp=0).

Example usage:
  python benchmarks/run_showdown_14b.py \
      --engine engine/bitsplit_llm.exe \
      --model-bsplit /path/to/qwen25_14b.bsplit \
      --tokenizer /path/to/Qwen2.5-14B-Instruct/tokenizer.json \
      --llama-cli /path/to/llama-completion.exe \
      --llama-bench /path/to/llama-bench.exe \
      --model-gguf /path/to/qwen2.5-14b-instruct-q4_k_m-00001-of-00003.gguf \
      --out benchmarks/results/showdown_14b_local.json
"""

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

SHORT_PROMPTS = [
    ("ru_prose", "Объясни в 4 предложениях, почему локальные нейросети упираются в скорость оперативной памяти."),
    ("rust_code", "Write a clean, idiomatic Rust implementation of an LRU cache using HashMap and a doubly-linked list or VecDeque with get and put methods. Output code only."),
    ("json_report", "Output a valid JSON object representing a GPU benchmark report for RTX 2060 Super with fields: gpu, vram_gb, bandwidth_gb_s, architecture, and an array of 4 test_cases each having name, batch_size, latency_ms, and tok_per_sec. Output JSON only."),
]

LONG_PROMPTS = [
    (
        "long_128",
        "You are a GPU compiler and systems engineer optimizing LLM inference on an NVIDIA GeForce RTX 2060 SUPER (Turing sm_75, 34 SMs, 8 GB GDDR6 at 448 GB/s, PCIe 3.0 x16 at 13 GB/s) paired with an Intel Core i3-12100F (4 P-cores with AVX-VNNI, 32 GB DDR4-3200). Explain in 3 concise bullet points why splitting 4-bit MLP weights into 2-bit MSB in VRAM and 2-bit LSB in RAM enables zero-PCIe speculative decoding while keeping prompt prefill fast via async 2-bit DMA."
    ),
    (
        "long_256",
        "You are a GPU compiler and systems engineer optimizing Qwen2.5-14B-Instruct inference (48 transformer layers, hidden_size=5120, intermediate_size=13824, 40 query heads, 8 KV heads GQA, head_dim=128, vocab_size=152064, context=4096 with 768 MiB FP16 KV cache) on a consumer PC with an NVIDIA GeForce RTX 2060 SUPER (Turing TU106 sm_75, 34 SMs, 2176 CUDA cores, 272 2nd-gen Tensor Cores, 8 GB GDDR6 at 448 GB/s, 4 MB L2 cache, PCIe 3.0 x16 with 13 GB/s H2D bandwidth) and an Intel Core i3-12100F (Alder Lake, 4 physical P-cores, AVX2 + AVX-VNNI, 32 GB dual-channel DDR4-3200). Traditional layer-offloading engines such as llama.cpp must place 10 to 16 full layers on the 4-core CPU, turning every generated token into a DDR4 memory bandwidth bottleneck and slowing prompt processing on CPU-bound layers. By contrast, BitSplit keeps all attention weights and the top 2 bits (MSB) of all MLP weights in VRAM, promotes the bottom 2 bits (LSB) of outer sandwich layers into remaining VRAM headroom, and streams only 2-bit LSB weights asynchronously over PCIe during prefill while running native Turing Tensor Cores and FlashAttention-2. Summarize in 3 short bullet points the main latency and bandwidth advantages of this hybrid architecture."
    ),
    (
        "long_500",
        "You are a senior CUDA and Rust systems architect reviewing a bare-metal inference engine designed specifically to run Qwen2.5-14B-Instruct (48 layers, hidden_size=5120, intermediate_size=13824, 40 query heads, 8 key-value heads with GQA ratio 5, head_dim=128, vocab_size=152064, context window 4096 tokens with 768 MiB FP16 KV cache) on a mid-range workstation equipped with an NVIDIA GeForce RTX 2060 SUPER (Turing architecture sm_75, 34 streaming multiprocessors, 2176 FP32 CUDA cores, 272 second-generation Tensor Cores supporting FP16 HMMA and INT8 IMMA instructions, 8 GB GDDR6 memory on a 256-bit bus rated at 448 GB/s peak bandwidth, 4 MB L2 cache, connected over PCIe 3.0 x16 delivering 13.0 GB/s sustained host-to-device pinned DMA) and an Intel Core i3-12100F processor (Alder Lake, 4 physical Golden Cove P-cores with AVX2, FMA, F16C, and AVX-VNNI instructions, 12 MB L3 cache, 32 GB dual-channel DDR4-3200 memory delivering ~32.5 GB/s sustained read bandwidth). "
        "Review the two operating regimes of the BitSplit-Spec engine:\n"
        "1. Autoregressive Decode Regime (Zero-PCIe BitSplit-Spec + Adaptive Sandwich): All 4-bit Attention projections, all 2-bit MLP MSB weights, and both MSB+LSB of 18 outer sandwich layers reside permanently in GDDR6 VRAM, while the 417 MiB token embedding table resides in host RAM. During drafting, the GPU alone generates K=3 draft tokens at ~43 tok/s using only VRAM weights with zero CPU involvement and zero PCIe transfers. During verification, a single captured CUDA Graph runs all 48 layers in lockstep with a 4-thread AVX-VNNI CPU pool via zero-copy PCIe mapped flags, verifying all K+1=4 tokens in parallel for 100% bit-exact lossless output relative to full 4-bit weights.\n"
        "2. Prompt Prefill Regime (Dual-Stream Async 2-bit DMA + Hybrid Tensor Cores + FlashAttention-2): Because prompt processing is compute-bound rather than memory-bound, transferring only the 2-bit LSB weights of the 30 split layers requires just 1.59 GB over pinned PCIe 3.0 x16 (~123 ms), which overlaps 100% behind GPU compute via double-buffered CUDA events. For prompts up to 128 tokens, fused INT8 mma.m8n8k16 kernels avoid writing dequantized FP16 weights to GDDR6; for prompts above 128 tokens, STG.128 vectorized dequantization feeds M-chunked FP16->FP32 Tensor Cores alongside native mma.m16n8k8 FlashAttention-2.\n"
        "In 3 concise bullet points, evaluate the strongest architectural trade-offs and the next potential optimization bottleneck."
    ),
]


def chatml(p: str) -> str:
    return (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        f"<|im_start|>user\n{p}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def run_cmd(cmd, cwd=None):
    t0 = time.perf_counter()
    res = subprocess.run(
        cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        print(f"[ERROR rc={res.returncode}] {' '.join(map(str, cmd))}")
        print(res.stdout[-2500:])
        sys.exit(res.returncode)
    return res.stdout, dt


def parse_bitsplit(out: str):
    d = {}
    m = re.search(r"VRAM after KV\(\d+\) alloc:\s+([0-9.]+)\s+GiB used", out)
    if m: d["vram_gib"] = float(m.group(1))
    m = re.search(r"Prefill\s*:\s*(\d+)\s+toks in\s+([0-9.]+)\s+ms\s+\(\s*([0-9.]+)\s+tok/s\)", out)
    if m:
        d["prompt_toks"] = int(m.group(1))
        d["prefill_ms"] = float(m.group(2))
        d["prefill_tps"] = float(m.group(3))
    m = re.search(r"Decode\s*:\s*(\d+)\s+toks in\s+([0-9.]+)\s+ms\s+\(\s*([0-9.]+)\s+tok/s\)", out)
    if m:
        d["gen_toks"] = int(m.group(1))
        d["gen_ms"] = float(m.group(2))
        d["gen_tps"] = float(m.group(3))
    m = re.search(
        r"Spec\s*:\s*steps=(\d+)\s*\|\s*accept=(\d+)/(\d+)\s*\(([0-9.]+)%\)\s*\|\s*mean_tok/step=([0-9.]+)\s*\|\s*draft=([0-9.]+)ms\s*\(([0-9.]+)ms/step\)\s*\|\s*verify=([0-9.]+)ms\s*\(([0-9.]+)ms/step\)",
        out,
    )
    if m:
        d["steps"] = int(m.group(1))
        d["accept_num"] = int(m.group(2))
        d["accept_den"] = int(m.group(3))
        d["accept_pct"] = float(m.group(4))
        d["mean_tok_per_step"] = float(m.group(5))
        d["draft_ms"] = float(m.group(6))
        d["draft_ms_step"] = float(m.group(7))
        d["verify_ms"] = float(m.group(8))
        d["verify_ms_step"] = float(m.group(9))
    m = re.search(r"EXACT LOSSLESS CHECK:\s*(.+)", out)
    if m: d["lossless_check"] = m.group(1).strip()
    return d


def parse_bitsplit_profile(out: str):
    res = {}
    for m in re.finditer(r"TC Prefill\s+L=\s*(\d+):\s+([0-9.]+)\s+ms\s+\(\s*([0-9.]+)\s+tok/s\)", out):
        res[f"pp{m.group(1)}"] = {"ms": float(m.group(2)), "tps": float(m.group(3))}
    for key, pat in [
        ("attn_512_ms", r"Attn Q4 cuBLAS \(48L\)\s*:\s*([0-9.]+)\s+ms"),
        ("mlp_512_ms", r"MLP W2_FULL cuBLAS\s*:\s*([0-9.]+)\s+ms"),
        ("gqa_512_ms", r"GQA FlashAttn-2 MMA\s*:\s*([0-9.]+)\s+ms"),
        ("pcie_512_ms", r"PCIe W_LSB H2D\s*:\s*([0-9.]+)\s+ms"),
    ]:
        m = re.search(pat, out)
        if m: res[key] = float(m.group(1))
    return res


def parse_llama(out: str):
    d = {}
    m = re.search(r"prompt eval time\s*=\s*([0-9.]+)\s+ms\s*/\s*(\d+)\s+tokens\s*\([^,]+,\s*([0-9.]+)\s+tokens per second\)", out)
    if m:
        d["prefill_ms"] = float(m.group(1))
        d["prompt_toks"] = int(m.group(2))
        d["prefill_tps"] = float(m.group(3))
    m = re.search(r"\beval time\s*=\s*([0-9.]+)\s+ms\s*/\s*(\d+)\s+runs\s*\([^,]+,\s*([0-9.]+)\s+tokens per second\)", out)
    if m:
        d["gen_ms"] = float(m.group(1))
        d["gen_toks"] = int(m.group(2))
        d["gen_tps"] = float(m.group(3))
    m = re.search(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU", out)
    if m:
        d["gpu_layers"] = int(m.group(1))
        d["total_layers"] = int(m.group(2))
    return d


def parse_llama_bench(out: str):
    res = {}
    for line in out.splitlines():
        m = re.search(r"\|\s*(pp\d+)\s*\|\s*([0-9.]+)\s*±\s*([0-9.]+)\s*\|", line)
        if m:
            res[m.group(1)] = {"tps": float(m.group(2)), "std": float(m.group(3))}
    return res


def main():
    ap = argparse.ArgumentParser(description="Head-to-head Prefill + Decode showdown vs llama.cpp")
    ap.add_argument("--engine", type=Path, default=Path("engine/bitsplit_llm.exe"))
    ap.add_argument("--model-bsplit", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--llama-cli", type=Path, required=True, help="Path to llama-completion(.exe)")
    ap.add_argument("--llama-bench", type=Path, required=True, help="Path to llama-bench(.exe)")
    ap.add_argument("--model-gguf", type=Path, required=True, help="Path to Qwen2.5-14B GGUF")
    ap.add_argument("--sandwich-layers", type=int, default=18, help="GPU full-4b outer layers (default 18 for 8GB VRAM)")
    ap.add_argument("--llama-ngl", type=int, default=38, help="Hand-tuned peak -ngl for llama.cpp (default 38 for 8GB VRAM)")
    ap.add_argument("--threads", type=int, default=4, help="Physical P-cores for decode (default 4)")
    ap.add_argument("--out", type=Path, default=Path("benchmarks/results/showdown_14b_local.json"))
    args = ap.parse_args()

    engine_dir = args.engine.resolve().parent
    ngl_s = str(args.llama_ngl)
    sand_s = str(args.sandwich_layers)
    thr_s = str(args.threads)

    results = {
        "model": "Qwen2.5-14B-Instruct (ctx=4096, FP16 KV, greedy temp=0)",
        "sandwich_layers": args.sandwich_layers,
        "llama_ngl": args.llama_ngl,
        "verify_exact": {},
        "short_runs": {},
        "long_runs": {},
        "synthetic_prefill": {},
    }

    for tag, lsb_l, ptext, ntok in [
        ("short_0L_128", 0, SHORT_PROMPTS[0][1], 128),
        (f"short_{sand_s}L_128", args.sandwich_layers, SHORT_PROMPTS[0][1], 128),
        (f"long_{sand_s}L_64", args.sandwich_layers, LONG_PROMPTS[2][1], 64),
    ]:
        print(f"\n>>> [VERIFY-EXACT] {tag}...", flush=True)
        out, _ = run_cmd([
            str(args.engine.resolve()), "--model", str(args.model_bsplit.resolve()),
            "--tokenizer", str(args.tokenizer.resolve()), "--cpu-embed",
            "--gpu-lsb-layers", str(lsb_l), "--verify-exact", "--draft-k", "3",
            "--max-tokens", str(ntok), "--ctx", "4096", "--threads", thr_s,
            "--no-stream", "--prompt", ptext,
        ], cwd=str(engine_dir))
        m = re.search(r"EXACT LOSSLESS CHECK:\s*(.+)", out)
        status = m.group(1).strip() if m else "UNKNOWN"
        print(f"    -> {status}", flush=True)
        results["verify_exact"][tag] = status

    for pname, ptext in SHORT_PROMPTS:
        print(f"\n==================== SHORT PROMPT: {pname} ====================", flush=True)
        pr = {}
        for lkey, lflags in [
            ("llama_fit_fp16", ["--fit", "on"]),
            (f"llama_ngl{ngl_s}_fp16", ["-ngl", ngl_s]),
            (f"llama_ngl{ngl_s}_q8kv", ["-ngl", ngl_s, "-ctk", "q8_0", "-ctv", "q8_0"]),
        ]:
            out, _ = run_cmd([
                str(args.llama_cli.resolve()), "-m", str(args.model_gguf.resolve()), "-fa", "on",
                "-c", "4096", "-t", thr_s, "-tb", str(args.threads * 2), "--load-mode", "none",
                "--temp", "0", "-n", "128", "-no-cnv", "-p", chatml(ptext),
            ] + lflags)
            pr[lkey] = parse_llama(out)
            print(f"  {lkey:24s}: pp={pr[lkey].get('prefill_tps',0):6.1f} tok/s | tg={pr[lkey].get('gen_tps',0):6.2f} tok/s", flush=True)

        for bkey, bflags in [
            ("bitsplit_0L_spec3", ["--gpu-lsb-layers", "0", "--mode", "spec", "--draft-k", "3"]),
            (f"bitsplit_{sand_s}L_k1", ["--gpu-lsb-layers", sand_s, "--mode", "k1"]),
            (f"bitsplit_{sand_s}L_spec3", ["--gpu-lsb-layers", sand_s, "--mode", "spec", "--draft-k", "3"]),
            (f"bitsplit_{sand_s}L_draft", ["--gpu-lsb-layers", sand_s, "--mode", "draft-only"]),
        ]:
            out, _ = run_cmd([
                str(args.engine.resolve()), "--model", str(args.model_bsplit.resolve()),
                "--tokenizer", str(args.tokenizer.resolve()), "--cpu-embed",
                "--max-tokens", "128", "--ctx", "4096", "--threads", thr_s,
                "--no-stream", "--prompt", ptext,
            ] + bflags, cwd=str(engine_dir))
            pr[bkey] = parse_bitsplit(out)
            print(f"  {bkey:24s}: pp={pr[bkey].get('prefill_tps',0):6.1f} tok/s | tg={pr[bkey].get('gen_tps',0):6.2f} tok/s", flush=True)
        results["short_runs"][pname] = pr

    for pname, ptext in LONG_PROMPTS:
        print(f"\n==================== LONG PROMPT: {pname} ====================", flush=True)
        pr = {}
        for lkey, lflags in [("llama_fit_fp16", ["--fit", "on"]), (f"llama_ngl{ngl_s}_fp16", ["-ngl", ngl_s])]:
            out, _ = run_cmd([
                str(args.llama_cli.resolve()), "-m", str(args.model_gguf.resolve()), "-fa", "on",
                "-c", "4096", "-t", thr_s, "-tb", str(args.threads * 2), "--load-mode", "none",
                "--temp", "0", "-n", "64", "-no-cnv", "-p", chatml(ptext),
            ] + lflags)
            pr[lkey] = parse_llama(out)
            print(f"  {lkey:24s}: pp={pr[lkey].get('prefill_tps',0):6.1f} tok/s | tg={pr[lkey].get('gen_tps',0):6.2f} tok/s", flush=True)
        for bkey, bflags in [
            ("bitsplit_0L_spec3", ["--gpu-lsb-layers", "0", "--mode", "spec", "--draft-k", "3"]),
            (f"bitsplit_{sand_s}L_spec3", ["--gpu-lsb-layers", sand_s, "--mode", "spec", "--draft-k", "3"]),
        ]:
            out, _ = run_cmd([
                str(args.engine.resolve()), "--model", str(args.model_bsplit.resolve()),
                "--tokenizer", str(args.tokenizer.resolve()), "--cpu-embed",
                "--max-tokens", "64", "--ctx", "4096", "--threads", thr_s,
                "--no-stream", "--prompt", ptext,
            ] + bflags, cwd=str(engine_dir))
            pr[bkey] = parse_bitsplit(out)
            print(f"  {bkey:24s}: pp={pr[bkey].get('prefill_tps',0):6.1f} tok/s | tg={pr[bkey].get('gen_tps',0):6.2f} tok/s", flush=True)
        results["long_runs"][pname] = pr

    print("\n==================== SYNTHETIC WARM PREFILL SWEEP (pp52..pp512) ====================", flush=True)
    for lkey, lflags in [("llama_bench_fit", ["-fitt", "512", "-fitc", "4096"]), (f"llama_bench_ngl{ngl_s}", ["-ngl", ngl_s])]:
        out, _ = run_cmd([
            str(args.llama_bench.resolve()), "-m", str(args.model_gguf.resolve()),
            "-t", str(args.threads * 2), "-fa", "1", "-lm", "none",
            "-p", "52,80,128,256,512", "-n", "0", "-r", "3",
        ] + lflags)
        results["synthetic_prefill"][lkey] = parse_llama_bench(out)

    for bkey, lsb_l in [("bitsplit_0L_profile", 0), (f"bitsplit_{sand_s}L_profile", args.sandwich_layers)]:
        out, _ = run_cmd([
            str(args.engine.resolve()), "--model", str(args.model_bsplit.resolve()),
            "--tokenizer", str(args.tokenizer.resolve()), "--cpu-embed",
            "--profile", "--threads", thr_s, "--gpu-lsb-layers", str(lsb_l),
        ], cwd=str(engine_dir))
        results["synthetic_prefill"][bkey] = parse_bitsplit_profile(out)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved complete showdown to {args.out}", flush=True)


if __name__ == "__main__":
    main()
