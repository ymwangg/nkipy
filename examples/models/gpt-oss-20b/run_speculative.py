"""Speculative decoding with P-EAGLE + GPT-OSS-20B.

Usage:
    python run_speculative.py -n 100 "The capital of France is"
    python run_speculative.py -n 200 --num-speculative 4 "Explain gravity:"
"""
import argparse
import os
import sys
import time

import torch
from transformers import AutoTokenizer

from config import get_config
from model import GptOss20B, build_rope_cache
from p_eagle import PEagleModel, speculative_generate
from p_eagle.model import build_llama3_rope_cache
from p_eagle.speculative import load_p_eagle
from run_gpu import load_model


def main():
    parser = argparse.ArgumentParser(description="GPT-OSS-20B speculative decoding with P-EAGLE")
    parser.add_argument("-n", "--max-new-tokens", type=int, default=100)
    parser.add_argument("prompt", nargs="?", default="The capital of France is")
    parser.add_argument("--model", default=os.path.expanduser("~/models/gpt-oss-20b"))
    parser.add_argument("--draft-model", default=os.path.expanduser("~/models/GPT-OSS-20B-P-EAGLE"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--num-speculative", type=int, default=3)
    args = parser.parse_args()

    device = args.device

    # Load base model
    print(f"Loading base model from {args.model}...")
    base_model, config = load_model(args.model, device)

    # Load draft model
    print(f"Loading P-EAGLE draft model from {args.draft_model}...")
    draft_model = load_p_eagle(args.draft_model, base_model, device)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = tokenizer(args.prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    context_len = input_ids.shape[1]

    # Base model RoPE cache
    cos_cache_base, sin_cache_base = build_rope_cache(
        config.head_dim, args.max_seq_len,
        config.rope_theta, config.rope_scaling_factor,
        config.rope_original_max_position_embeddings,
        device=device, dtype=torch.bfloat16,
    )

    # Draft model RoPE cache (Llama3-style)
    cos_cache_draft, sin_cache_draft = build_llama3_rope_cache(
        draft_model.head_dim, args.max_seq_len,
        base=draft_model.rope_theta,
        factor=draft_model.rope_factor,
        low_freq_factor=draft_model.rope_low_freq_factor,
        high_freq_factor=draft_model.rope_high_freq_factor,
        original_max_pos=draft_model.rope_original_max_pos,
        device=device, dtype=torch.bfloat16,
    )

    # KV caches for base model
    B = 1
    kv_caches_base = [
        (
            torch.zeros(B, args.max_seq_len, config.num_kv_heads, config.head_dim, dtype=torch.bfloat16, device=device),
            torch.zeros(B, args.max_seq_len, config.num_kv_heads, config.head_dim, dtype=torch.bfloat16, device=device),
        )
        for _ in range(config.num_layers)
    ]

    # KV caches for draft model
    kv_caches_draft = [
        (
            torch.zeros(B, args.max_seq_len, draft_model.n_kv_heads, draft_model.head_dim, dtype=torch.bfloat16, device=device),
            torch.zeros(B, args.max_seq_len, draft_model.n_kv_heads, draft_model.head_dim, dtype=torch.bfloat16, device=device),
        )
        for _ in range(draft_model.n_layers)
    ]

    print(f"Generating {args.max_new_tokens} tokens (speculative, K={args.num_speculative})...")
    print(f"\n{args.prompt}", end="", flush=True)

    start = time.time()
    generated_ids = []
    total_accepted = 0
    total_drafted = 0
    num_verify_steps = 0

    for token, accepted in speculative_generate(
        base_model, draft_model, input_ids,
        max_new_tokens=args.max_new_tokens,
        num_speculative=args.num_speculative,
        cos_cache_base=cos_cache_base, sin_cache_base=sin_cache_base,
        kv_caches_base=kv_caches_base,
        cos_cache_draft=cos_cache_draft, sin_cache_draft=sin_cache_draft,
        kv_caches_draft=kv_caches_draft,
    ):
        if len(generated_ids) == 0:
            ttft = time.time() - start

        token_id = token[0, 0].item()
        if token_id == 200002:  # EOS
            break
        generated_ids.append(token_id)
        print(tokenizer.decode([token_id]), end="", flush=True)

        if accepted > 0:
            total_accepted += 1
        else:
            num_verify_steps += 1
            total_drafted += args.num_speculative

    elapsed = time.time() - start
    n_tokens = len(generated_ids)
    decode_time = elapsed - ttft if n_tokens > 1 else 0
    decode_tps = (n_tokens - 1) / decode_time if decode_time > 0 else 0

    acceptance_rate = total_accepted / total_drafted if total_drafted > 0 else 0

    print(f"\n\n--- Speculative Decoding Stats ---")
    print(f"TTFT: {ttft*1000:.0f} ms")
    print(f"Tokens: {n_tokens}")
    print(f"Decode: {decode_tps:.1f} tok/s")
    print(f"Total: {elapsed:.2f}s")
    print(f"Acceptance rate: {acceptance_rate:.1%} ({total_accepted}/{total_drafted})")
    print(f"Verify steps: {num_verify_steps}")
    print(f"Avg tokens/step: {n_tokens / max(num_verify_steps, 1):.1f}")


if __name__ == "__main__":
    main()
