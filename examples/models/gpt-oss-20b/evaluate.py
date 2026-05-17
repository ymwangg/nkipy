"""Benchmarking and accuracy validation for GPT-OSS-20B.

Usage:
    # Benchmark
    python evaluate.py --benchmark -n 100 --model ~/models/gpt-oss-20b

    # Generate HF baseline
    python evaluate.py --generate-baseline -n 20 --model ~/models/gpt-oss-20b --output baseline.pt

    # Validate against baseline
    python evaluate.py --validate -n 20 --model ~/models/gpt-oss-20b --baseline-path baseline.pt
"""
import argparse
import json
import os
import sys
import time

import torch
from transformers import AutoTokenizer

from config import get_config
from model import GptOss20B, build_rope_cache
from run_gpu import load_model


def _percentile(data, pct):
    if not data:
        return 0.0
    sorted_data = sorted(data)
    k = (len(sorted_data) - 1) * (pct / 100.0)
    f = int(k)
    c = f + 1
    if c >= len(sorted_data):
        return sorted_data[f]
    return sorted_data[f] + (k - f) * (sorted_data[c] - sorted_data[f])


def run_once(model, input_ids, max_new_tokens, cos_cache, sin_cache, kv_caches):
    """Run a single generation pass and collect timing."""
    # Reset KV caches
    for cache_k, cache_v in kv_caches:
        cache_k.zero_()
        cache_v.zero_()

    token_times = []
    start = time.perf_counter()
    for i, _token in enumerate(model.generate(input_ids, max_new_tokens, cos_cache, sin_cache, kv_caches)):
        now = time.perf_counter()
        if i == 0:
            ttft_ms = (now - start) * 1000.0
            prev = now
        else:
            token_times.append((now - prev) * 1000.0)
            prev = now

    end = time.perf_counter()
    return {
        "ttft_ms": ttft_ms,
        "decode_latencies_ms": token_times,
        "num_tokens": len(token_times) + 1,
        "total_time_ms": (end - start) * 1000.0,
    }


def benchmark(model, input_ids, max_new_tokens, cos_cache, sin_cache, kv_caches, num_warmup=2, num_runs=5):
    """Benchmark generation with warmup."""
    run_reports = []
    total = num_warmup + num_runs

    for run_idx in range(total):
        is_warmup = run_idx < num_warmup
        label = f"warmup {run_idx+1}/{num_warmup}" if is_warmup else f"run {run_idx-num_warmup+1}/{num_runs}"
        print(f"[benchmark] {label}...")

        report = run_once(model, input_ids, max_new_tokens, cos_cache, sin_cache, kv_caches)

        if not is_warmup:
            run_reports.append(report)
            tps = report["num_tokens"] / (report["total_time_ms"] / 1000.0) if report["total_time_ms"] > 0 else 0
            print(f"  TTFT={report['ttft_ms']:.1f}ms  tokens={report['num_tokens']}  throughput={tps:.1f} tok/s")

    n = len(run_reports)
    if n == 0:
        return {}

    avg_ttft = sum(r["ttft_ms"] for r in run_reports) / n
    avg_total = sum(r["total_time_ms"] for r in run_reports) / n
    num_tokens = run_reports[0]["num_tokens"]
    all_decode = [lat for r in run_reports for lat in r["decode_latencies_ms"]]
    throughput = num_tokens / (avg_total / 1000.0) if avg_total > 0 else 0.0

    result = {
        "ttft_ms": round(avg_ttft, 3),
        "decode_latency_p50_ms": round(_percentile(all_decode, 50), 3),
        "decode_latency_p90_ms": round(_percentile(all_decode, 90), 3),
        "decode_latency_p99_ms": round(_percentile(all_decode, 99), 3),
        "num_tokens": num_tokens,
        "total_time_ms": round(avg_total, 3),
        "throughput_tokens_per_sec": round(throughput, 2),
    }

    print("\n=== Benchmark Results ===")
    for k, v in result.items():
        print(f"  {k}: {v}")
    print("=========================\n")
    return result


def generate_hf_baseline(model_name, prompt, max_new_tokens):
    """Generate reference token IDs using HuggingFace transformers."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_name)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")

    print(f"[baseline] Loading HF model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, config=config, dtype=torch.bfloat16, device_map="auto")
    model.eval()

    # Patch MXFP4 weights
    from run_gpu import dequantize_mxfp4
    from safetensors import safe_open
    import glob

    files = sorted(glob.glob(os.path.join(model_name, "model*.safetensors")))
    raw_state = {}
    for fpath in files:
        with safe_open(fpath, framework="pt") as f:
            for key in f.keys():
                if "blocks" in key or "scales" in key or "proj_bias" in key:
                    raw_state[key] = f.get_tensor(key)

    for layer_id in range(config.num_hidden_layers):
        prefix = f"model.layers.{layer_id}.mlp.experts"
        for proj in ["gate_up_proj", "down_proj"]:
            blocks_key = f"{prefix}.{proj}_blocks"
            scales_key = f"{prefix}.{proj}_scales"
            bias_key = f"{prefix}.{proj}_bias"
            if blocks_key in raw_state:
                dequant = dequantize_mxfp4(raw_state[blocks_key], raw_state[scales_key]).transpose(1, 2)
                param = getattr(model.model.layers[layer_id].mlp.experts, proj)
                with torch.no_grad():
                    param.copy_(dequant.to(param.device))
                if bias_key in raw_state:
                    bias_param = getattr(model.model.layers[layer_id].mlp.experts, f"{proj}_bias")
                    with torch.no_grad():
                        bias_param.copy_(raw_state[bias_key].to(bias_param.device))

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    input_ids = inputs["input_ids"]

    print(f"[baseline] Generating {max_new_tokens} tokens (greedy)...")
    with torch.inference_mode():
        outputs = model.generate(input_ids=input_ids, max_new_tokens=max_new_tokens, do_sample=False)

    generated = outputs[:, input_ids.shape[1]:]
    text = tokenizer.decode(generated[0], skip_special_tokens=True)
    print(f"[baseline] Output: {text[:200]}")
    return generated.T.unsqueeze(-1)  # [num_tokens, B, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--max-new-tokens", type=int, default=16)
    parser.add_argument("prompt", nargs="?", default="The capital of France is")
    parser.add_argument("--model", default=os.path.expanduser("~/models/gpt-oss-20b"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-seq-len", type=int, default=4096)

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--benchmark", action="store_true")
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--generate-baseline", action="store_true")

    parser.add_argument("--benchmark-warmup", type=int, default=2)
    parser.add_argument("--benchmark-runs", type=int, default=5)
    parser.add_argument("--benchmark-output", type=str, default="benchmark_report.json")
    parser.add_argument("--baseline-path", type=str, default="baseline_tokens.pt")
    parser.add_argument("--output", type=str, default="baseline_tokens.pt")

    args = parser.parse_args()

    if args.generate_baseline:
        ref_ids = generate_hf_baseline(args.model, args.prompt, args.max_new_tokens)
        torch.save(ref_ids, args.output)
        print(f"[baseline] Saved to {args.output}")
        return

    # Load model
    device = args.device
    model, config = load_model(args.model, device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = tokenizer(args.prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)

    cos_cache, sin_cache = build_rope_cache(
        config.head_dim, args.max_seq_len,
        config.rope_theta, config.rope_scaling_factor,
        config.rope_original_max_position_embeddings,
        device=device, dtype=torch.bfloat16,
    )
    kv_caches = [
        (
            torch.zeros(1, args.max_seq_len, config.num_kv_heads, config.head_dim, dtype=torch.bfloat16, device=device),
            torch.zeros(1, args.max_seq_len, config.num_kv_heads, config.head_dim, dtype=torch.bfloat16, device=device),
        )
        for _ in range(config.num_layers)
    ]

    if args.benchmark:
        result = benchmark(
            model, input_ids, args.max_new_tokens, cos_cache, sin_cache, kv_caches,
            num_warmup=args.benchmark_warmup, num_runs=args.benchmark_runs,
        )
        with open(args.benchmark_output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Saved to {args.benchmark_output}")

    elif args.validate:
        # Reset caches
        for ck, cv in kv_caches:
            ck.zero_()
            cv.zero_()
        token_ids = []
        for i, tok in enumerate(model.generate(input_ids, args.max_new_tokens, cos_cache, sin_cache, kv_caches)):
            token_ids.append(tok.cpu())
        sub = torch.stack(token_ids)

        ref = torch.load(args.baseline_path, weights_only=True)
        n = min(len(ref), len(sub))
        matches = (ref[:n].reshape(n, -1) == sub[:n].reshape(n, -1)).float()
        mismatched = int((matches == 0).sum().item())
        status = "PASS" if mismatched == 0 else "FAIL"
        print(f"\n=== Validation: {status} ===")
        print(f"  Tokens checked: {n}")
        print(f"  Mismatches: {mismatched}")
        print(f"  Accuracy: {matches.mean():.4f}")
        if mismatched > 0:
            sys.exit(1)


if __name__ == "__main__":
    main()
