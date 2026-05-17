#!/usr/bin/env python3
"""Pre-shard GPT-OSS-20B weights for tensor parallelism.

Handles MXFP4-quantized MoE expert weights (blocks + scales format)
by dequantizing to bfloat16 before sharding.
"""
import glob
import os

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig

# FP4 (E2M1) lookup table indexed by 4-bit value
_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequantize_mxfp4(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 blocks + scales to bfloat16.

    Args:
        blocks: uint8 tensor of shape [..., num_blocks, 16] (32 fp4 values packed as 16 bytes)
        scales: uint8 tensor of shape [..., num_blocks] (E8M0 shared exponent per block)

    Returns:
        Dequantized bfloat16 tensor of shape [..., num_blocks * 32]
    """
    prefix_shape = blocks.shape[:-2]
    num_blocks = blocks.shape[-2]

    # Unpack 16 bytes into 32 fp4 nibbles per block
    low_nibbles = blocks & 0x0F
    high_nibbles = (blocks >> 4) & 0x0F
    # Interleave: [low0, high0, low1, high1, ...] -> 32 values per block
    nibbles = torch.stack([low_nibbles, high_nibbles], dim=-1)  # [..., num_blocks, 16, 2]
    nibbles = nibbles.reshape(*prefix_shape, num_blocks, 32)  # [..., num_blocks, 32]

    # Look up FP4 values
    values = _FP4_LUT[nibbles.long()]  # [..., num_blocks, 32] float32

    # E8M0 scale: 2^(e - 127)
    scale_float = torch.pow(2.0, scales.float() - 127.0)  # [..., num_blocks]
    scale_float = scale_float.unsqueeze(-1)  # [..., num_blocks, 1]

    # Apply scale
    dequantized = values * scale_float  # [..., num_blocks, 32]

    # Reshape to [..., num_blocks * 32]
    return dequantized.reshape(*prefix_shape, num_blocks * 32).to(torch.bfloat16)


def load_raw_weights(model_path: str) -> dict:
    """Load all tensors from safetensors files in model_path."""
    state = {}
    patterns = [
        os.path.join(model_path, "model*.safetensors"),
        os.path.join(model_path, "*.safetensors"),
    ]
    files = []
    for p in patterns:
        files.extend(glob.glob(p))
    files = sorted(set(files))

    for fpath in files:
        with safe_open(fpath, framework="pt") as f:
            for key in f.keys():
                state[key] = f.get_tensor(key)
    return state


def preshard_model(
    model_name: str,
    output_dir: str,
    world_size: int,
    head_dim: int,
):
    os.makedirs(output_dir, exist_ok=True)

    config = AutoConfig.from_pretrained(model_name)
    n_layers = config.num_hidden_layers
    n_kv_heads = config.num_key_value_heads

    print(f"[1/3] Loading raw weights from `{model_name}`...")
    state = load_raw_weights(model_name)

    print(f"[2/3] Dequantizing MXFP4 experts and building {world_size} shards...")

    # Dequantize all MXFP4 expert weights up front
    expert_weights = {}
    for layer_id in range(n_layers):
        prefix = f"model.layers.{layer_id}.mlp.experts"

        for proj in ["gate_up_proj", "down_proj"]:
            blocks_key = f"{prefix}.{proj}_blocks"
            scales_key = f"{prefix}.{proj}_scales"
            bias_key = f"{prefix}.{proj}_bias"

            if blocks_key in state:
                dequant = dequantize_mxfp4(state[blocks_key], state[scales_key])
                expert_weights[(layer_id, proj)] = dequant
                if bias_key in state:
                    expert_weights[(layer_id, f"{proj}_bias")] = state[bias_key]

    for rank in range(world_size):
        processed = {}

        # Embedding and final norm
        if "model.embed_tokens.weight" in state:
            processed["tok_embedding"] = state["model.embed_tokens.weight"]
        if "model.norm.weight" in state:
            processed["norm_weight"] = state["model.norm.weight"]

        # LM head (column-sharded)
        if "lm_head.weight" in state:
            lm_head = state["lm_head.weight"]  # [vocab, hidden]
            lm_head_parts = lm_head.chunk(world_size, dim=0)
            processed["lm_head_weight"] = lm_head_parts[rank].T  # [hidden, vocab/ws]

        for layer_id in range(n_layers):
            prefix = f"model.layers.{layer_id}"

            # Attention: QKV (column-sharded) and O (row-sharded)
            q_weight = state.get(f"{prefix}.self_attn.q_proj.weight")
            k_weight = state.get(f"{prefix}.self_attn.k_proj.weight")
            v_weight = state.get(f"{prefix}.self_attn.v_proj.weight")
            o_weight = state.get(f"{prefix}.self_attn.o_proj.weight")

            q_bias = state.get(f"{prefix}.self_attn.q_proj.bias")
            k_bias = state.get(f"{prefix}.self_attn.k_proj.bias")
            v_bias = state.get(f"{prefix}.self_attn.v_proj.bias")
            o_bias = state.get(f"{prefix}.self_attn.o_proj.bias")

            if q_weight is not None:
                # Column-shard Q
                q_parts = q_weight.chunk(world_size, dim=0)
                q_w = q_parts[rank]

                # KV: shard by KV heads
                n_local_kv = max(1, n_kv_heads // world_size)
                kv_head_start = rank * n_local_kv
                kv_head_end = kv_head_start + n_local_kv
                k_w = k_weight.reshape(n_kv_heads, head_dim, -1)[kv_head_start:kv_head_end].reshape(-1, k_weight.shape[1])
                v_w = v_weight.reshape(n_kv_heads, head_dim, -1)[kv_head_start:kv_head_end].reshape(-1, v_weight.shape[1])

                # Combined QKV: [hidden, q_dim + k_dim + v_dim]
                qkv_weight = torch.cat([q_w.T, k_w.T, v_w.T], dim=-1)
                processed[f"layers.{layer_id}.qkv_weight"] = qkv_weight

                # Biases (sharded same way)
                if q_bias is not None:
                    q_b = q_bias.chunk(world_size, dim=0)[rank]
                    k_b = k_bias.reshape(n_kv_heads, head_dim)[kv_head_start:kv_head_end].reshape(-1)
                    v_b = v_bias.reshape(n_kv_heads, head_dim)[kv_head_start:kv_head_end].reshape(-1)
                    processed[f"layers.{layer_id}.qkv_bias"] = torch.cat([q_b, k_b, v_b])

            if o_weight is not None:
                # Row-shard O: split input dim
                o_parts = o_weight.chunk(world_size, dim=1)
                processed[f"layers.{layer_id}.o_weight"] = o_parts[rank].T

                if o_bias is not None:
                    processed[f"layers.{layer_id}.o_bias"] = o_bias

            # Norm weights (replicated)
            input_ln = state.get(f"{prefix}.input_layernorm.weight")
            post_ln = state.get(f"{prefix}.post_attention_layernorm.weight")
            if input_ln is not None:
                processed[f"layers.{layer_id}.input_weight"] = input_ln
            if post_ln is not None:
                processed[f"layers.{layer_id}.post_attention_weight"] = post_ln

            # Router (replicated)
            router_w = state.get(f"{prefix}.mlp.router.weight")
            router_b = state.get(f"{prefix}.mlp.router.bias")
            if router_w is not None:
                router = router_w.T  # [hidden, n_experts]
                if router_b is not None:
                    processed[f"layers.{layer_id}.router_weight"] = router
                    processed[f"layers.{layer_id}.router_bias"] = router_b
                else:
                    processed[f"layers.{layer_id}.router_weight"] = router

            # MoE expert weights (dequantized, then sharded)
            if (layer_id, "gate_up_proj") in expert_weights:
                # gate_up_proj: [n_experts, 2*intermediate, hidden_in]
                gate_up = expert_weights[(layer_id, "gate_up_proj")]
                down = expert_weights[(layer_id, "down_proj")]

                # Shard gate and up halves separately on intermediate dim
                intermediate = gate_up.shape[1] // 2
                gate = gate_up[:, :intermediate, :]  # [n_experts, intermediate, hidden]
                up = gate_up[:, intermediate:, :]

                gate_part = gate.chunk(world_size, dim=1)[rank]
                up_part = up.chunk(world_size, dim=1)[rank]
                gate_up_sharded = torch.cat([gate_part, up_part], dim=1)

                # Transpose to [n_experts, hidden, 2*intermediate/ws]
                processed[f"layers.{layer_id}.gate_up_weight"] = gate_up_sharded.transpose(1, 2)

                # down_proj: [n_experts, hidden_out, intermediate]
                # Row-shard on intermediate dim (dim=2)
                down_part = down.chunk(world_size, dim=2)[rank]
                # Transpose to [n_experts, intermediate/ws, hidden_out]
                processed[f"layers.{layer_id}.down_weight"] = down_part.transpose(1, 2)

                # Expert biases (if present)
                if (layer_id, "gate_up_proj_bias") in expert_weights:
                    gu_bias = expert_weights[(layer_id, "gate_up_proj_bias")]
                    # [n_experts, 2*intermediate] -> shard gate/up halves
                    gu_gate_b = gu_bias[:, :intermediate]
                    gu_up_b = gu_bias[:, intermediate:]
                    gu_gate_b_part = gu_gate_b.chunk(world_size, dim=1)[rank]
                    gu_up_b_part = gu_up_b.chunk(world_size, dim=1)[rank]
                    processed[f"layers.{layer_id}.gate_up_bias"] = torch.cat(
                        [gu_gate_b_part, gu_up_b_part], dim=1
                    )

                if (layer_id, "down_proj_bias") in expert_weights:
                    processed[f"layers.{layer_id}.down_bias"] = expert_weights[
                        (layer_id, "down_proj_bias")
                    ]

        # Make contiguous and save
        for name in processed:
            processed[name] = processed[name].contiguous()

        path = os.path.join(output_dir, f"shard_{rank}.safetensors")
        save_file(processed, path)
        print(f"  Saved shard {rank} ({len(processed)} tensors)")

    print(f"[3/3] Done! {world_size} shards saved in {output_dir}.")


if __name__ == "__main__":
    """
    Usage:
    python tensor_preparation.py --model-name ~/models/gpt-oss-20b --world-size 8 --head-dim 64 --output-dir tmp_gpt_oss_20b_TP8
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Pre-shard GPT-OSS-20B into safetensors using a custom TP plan."
    )
    parser.add_argument(
        "--model-name", required=True, help="HF repo or local path"
    )
    parser.add_argument("--output-dir", default="sharded_safetensors")
    parser.add_argument(
        "--world-size", type=int, required=True, help="Number of tensor-parallel ranks"
    )
    parser.add_argument("--head-dim", type=int, default=64, help="The head dim size")

    args = parser.parse_args()

    preshard_model(
        args.model_name,
        args.output_dir,
        args.world_size,
        args.head_dim,
    )
