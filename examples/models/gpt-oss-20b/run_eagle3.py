"""Speculative decoding with EAGLE3 + GPT-OSS-20B.

Usage:
    python run_eagle3.py -n 100 "The capital of France is"
"""
import argparse
import os
import time

import torch
from transformers import AutoTokenizer

from config import get_config
from model import build_rope_cache
from eagle3 import speculative_generate
from eagle3.speculative import load_eagle3
from run_gpu import load_model


def main():
    parser = argparse.ArgumentParser(description="GPT-OSS-20B speculative decoding with EAGLE3")
    parser.add_argument("-n", "--max-new-tokens", type=int, default=100)
    parser.add_argument("prompt", nargs="?", default="The capital of France is")
    parser.add_argument("--model", default=os.path.expanduser("~/models/gpt-oss-20b"))
    parser.add_argument("--draft-model", default=os.path.expanduser("~/models/EAGLE3-gpt-oss-20b"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-seq-len", type=int, default=4096)
    args = parser.parse_args()

    device = args.device

    print(f"Loading base model from {args.model}...")
    base_model, config = load_model(args.model, device)

    print(f"Loading EAGLE3 draft model from {args.draft_model}...")
    draft_model = load_eagle3(args.draft_model, base_model, device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = tokenizer(args.prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)

    # Shared RoPE cache (both use YaRN with same params)
    cos_cache, sin_cache = build_rope_cache(
        config.head_dim, args.max_seq_len,
        config.rope_theta, config.rope_scaling_factor,
        config.rope_original_max_position_embeddings,
        device=device, dtype=torch.bfloat16,
    )

    B = 1
    kv_caches_base = [
        (
            torch.zeros(B, args.max_seq_len, config.num_kv_heads, config.head_dim, dtype=torch.bfloat16, device=device),
            torch.zeros(B, args.max_seq_len, config.num_kv_heads, config.head_dim, dtype=torch.bfloat16, device=device),
        )
        for _ in range(config.num_layers)
    ]
    kv_cache_draft = (
        torch.zeros(B, args.max_seq_len, draft_model.n_kv_heads, draft_model.head_dim, dtype=torch.bfloat16, device=device),
        torch.zeros(B, args.max_seq_len, draft_model.n_kv_heads, draft_model.head_dim, dtype=torch.bfloat16, device=device),
    )

    print(f"Generating {args.max_new_tokens} tokens (EAGLE3 speculative)...")
    print(f"\n{args.prompt}", end="", flush=True)

    start = time.time()
    generated_ids = []
    total_accepted = 0
    total_steps = 0

    for token, was_accepted in speculative_generate(
        base_model, draft_model, input_ids,
        max_new_tokens=args.max_new_tokens,
        cos_cache=cos_cache, sin_cache=sin_cache,
        kv_caches_base=kv_caches_base,
        kv_cache_draft=kv_cache_draft,
    ):
        if len(generated_ids) == 0:
            ttft = time.time() - start
        token_id = token[0, 0].item()
        if token_id == 200002:
            break
        generated_ids.append(token_id)
        print(tokenizer.decode([token_id]), end="", flush=True)
        if was_accepted:
            total_accepted += 1
        total_steps += 1

    elapsed = time.time() - start
    n_tokens = len(generated_ids)
    decode_time = elapsed - ttft if n_tokens > 1 else 0
    decode_tps = (n_tokens - 1) / decode_time if decode_time > 0 else 0
    acc_rate = total_accepted / total_steps if total_steps > 0 else 0

    print(f"\n\n--- EAGLE3 Speculative Decoding Stats ---")
    print(f"TTFT: {ttft*1000:.0f} ms")
    print(f"Tokens: {n_tokens}")
    print(f"Decode: {decode_tps:.1f} tok/s")
    print(f"Total: {elapsed:.2f}s")
    print(f"Acceptance rate: {acc_rate:.1%} ({total_accepted}/{total_steps})")


if __name__ == "__main__":
    main()
