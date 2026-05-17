"""GPU/CPU inference for GPT-OSS-20B with MXFP4 dequantization.

Self-contained PyTorch implementation — no nkipy or Trainium dependencies.

Usage:
    python run_gpu.py -n 100 "The capital of France is"
    python run_gpu.py --device cpu -n 20 "Hello world"
"""
import argparse
import glob
import os
import sys
import time

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from config import Config, get_config
from model import GptOss20B, build_rope_cache

# FP4 (E2M1) lookup table
_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequantize_mxfp4(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 blocks + E8M0 scales to bfloat16.

    Args:
        blocks: [... , num_blocks, 16] uint8 (32 fp4 values packed as 16 bytes)
        scales: [..., num_blocks] uint8 (shared exponent per block of 32)
    """
    prefix_shape = blocks.shape[:-2]
    num_blocks = blocks.shape[-2]

    low = blocks & 0x0F
    high = (blocks >> 4) & 0x0F
    nibbles = torch.stack([low, high], dim=-1).reshape(*prefix_shape, num_blocks, 32)

    values = _FP4_LUT[nibbles.long()]
    scale_float = torch.pow(2.0, scales.float() - 127.0).unsqueeze(-1)

    return (values * scale_float).reshape(*prefix_shape, num_blocks * 32).to(torch.bfloat16)


def load_model(model_path: str, device: str = "cuda") -> tuple:
    """Load GPT-OSS-20B from raw safetensors with MXFP4 dequantization."""
    config = get_config(model_path)
    model = GptOss20B(config)

    # Load raw safetensors
    files = sorted(glob.glob(os.path.join(model_path, "model*.safetensors")))
    state = {}
    for fpath in files:
        with safe_open(fpath, framework="pt") as f:
            for key in f.keys():
                state[key] = f.get_tensor(key)

    # Map weights into model
    model.embed_tokens.weight.data.copy_(state["model.embed_tokens.weight"])
    model.norm.weight.data.copy_(state["model.norm.weight"])
    model.lm_head.weight.data.copy_(state["lm_head.weight"])

    for layer_id in range(config.num_layers):
        prefix = f"model.layers.{layer_id}"
        layer = model.layers[layer_id]

        # Attention QKV + O (with bias)
        q_w = state[f"{prefix}.self_attn.q_proj.weight"]
        k_w = state[f"{prefix}.self_attn.k_proj.weight"]
        v_w = state[f"{prefix}.self_attn.v_proj.weight"]
        layer.attention.qkv_proj.weight.data.copy_(torch.cat([q_w, k_w, v_w], dim=0))
        q_b = state[f"{prefix}.self_attn.q_proj.bias"]
        k_b = state[f"{prefix}.self_attn.k_proj.bias"]
        v_b = state[f"{prefix}.self_attn.v_proj.bias"]
        layer.attention.qkv_proj.bias.data.copy_(torch.cat([q_b, k_b, v_b], dim=0))

        layer.attention.o_proj.weight.data.copy_(state[f"{prefix}.self_attn.o_proj.weight"])
        layer.attention.o_proj.bias.data.copy_(state[f"{prefix}.self_attn.o_proj.bias"])
        layer.attention.sinks.data.copy_(state[f"{prefix}.self_attn.sinks"])

        # Norms
        layer.input_layernorm.weight.data.copy_(state[f"{prefix}.input_layernorm.weight"])
        layer.post_attention_layernorm.weight.data.copy_(state[f"{prefix}.post_attention_layernorm.weight"])

        # Router
        layer.moe.router.weight.data.copy_(state[f"{prefix}.mlp.router.weight"])
        layer.moe.router.bias.data.copy_(state[f"{prefix}.mlp.router.bias"])

        # MoE experts (MXFP4 dequantization)
        for proj, param_w, param_b in [
            ("gate_up_proj", layer.moe.gate_up_weight, layer.moe.gate_up_bias),
            ("down_proj", layer.moe.down_weight, layer.moe.down_bias),
        ]:
            blocks = state[f"{prefix}.mlp.experts.{proj}_blocks"]
            scales = state[f"{prefix}.mlp.experts.{proj}_scales"]
            bias = state[f"{prefix}.mlp.experts.{proj}_bias"]

            # Dequant: [n_experts, out_features, in_features]
            # Model param: [n_experts, in_features, out_features]
            dequant = dequantize_mxfp4(blocks, scales).transpose(1, 2)
            param_w.data.copy_(dequant)
            param_b.data.copy_(bias)

    model = model.to(dtype=torch.bfloat16, device=device)
    model.eval()
    return model, config


def main():
    parser = argparse.ArgumentParser(description="GPT-OSS-20B GPU/CPU inference")
    parser.add_argument("-n", "--max-new-tokens", type=int, default=50)
    parser.add_argument("prompt", nargs="?", default="The capital of France is")
    parser.add_argument("--model", default=os.path.expanduser("~/models/gpt-oss-20b"))
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--compile", action="store_true", help="Use torch.compile for decode")
    args = parser.parse_args()

    device = args.device
    print(f"Loading model from {args.model} onto {device}...")
    model, config = load_model(args.model, device)

    if args.compile and device == "cuda":
        print("Compiling model with torch.compile...")
        model = torch.compile(model, mode="reduce-overhead")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = tokenizer(args.prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    context_len = input_ids.shape[1]

    # Build RoPE cache
    cos_cache, sin_cache = build_rope_cache(
        config.head_dim, args.max_seq_len,
        config.rope_theta, config.rope_scaling_factor,
        config.rope_original_max_position_embeddings,
        device=device, dtype=torch.bfloat16,
    )

    # Allocate KV caches
    B = 1
    kv_caches = [
        (
            torch.zeros(B, args.max_seq_len, config.num_kv_heads, config.head_dim, dtype=torch.bfloat16, device=device),
            torch.zeros(B, args.max_seq_len, config.num_kv_heads, config.head_dim, dtype=torch.bfloat16, device=device),
        )
        for _ in range(config.num_layers)
    ]

    print(f"Generating {args.max_new_tokens} tokens...")
    print(f"\n{args.prompt}", end="", flush=True)

    start = time.time()
    generated_ids = []
    for i, next_token in enumerate(model.generate(input_ids, args.max_new_tokens, cos_cache, sin_cache, kv_caches)):
        if i == 0:
            ttft = time.time() - start
        token_id = next_token[0, 0].item()
        if token_id == 200002:  # EOS
            break
        generated_ids.append(token_id)
        print(tokenizer.decode([token_id]), end="", flush=True)

    elapsed = time.time() - start
    n_tokens = len(generated_ids)
    decode_time = elapsed - ttft if n_tokens > 1 else 0
    decode_tps = (n_tokens - 1) / decode_time if decode_time > 0 else 0

    print(f"\n\n--- Stats ---")
    print(f"TTFT: {ttft*1000:.0f} ms")
    print(f"Tokens: {n_tokens}")
    print(f"Decode: {decode_tps:.1f} tok/s")
    print(f"Total: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
