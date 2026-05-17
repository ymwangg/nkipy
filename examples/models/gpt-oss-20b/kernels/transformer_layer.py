import nkipy.distributed.collectives as cc
import numpy as np
import torch.distributed as dist
from config import Config
from nkipy.core import tensor_apis

from .attention import attention_kernel
from .feedforward import feedforward_kernel
from .rmsnorm import rmsnorm_kernel
from .softmax import softmax_kernel


def transformer_layer(
    x,
    start_pos,
    # weights
    qkv_weight,
    qkv_bias,
    o_weight,
    o_bias,
    input_weight,
    # kv cache
    cache_k,
    cache_v,
    post_attention_weight,
    router_weight,
    router_bias,
    gate_up_weight,
    gate_up_bias,
    down_weight,
    down_bias,
    configs: Config,
    layer_idx: int = 0,
):
    """
    Single transformer layer for GPT-OSS-20B.

    Supports alternating sliding_attention / full_attention via layer_types.
    When start_pos is None: prefill mode (process full context)
    When start_pos is provided: decode mode (process single token)
    """
    is_sliding = (
        configs.layer_types[layer_idx] == "sliding_attention"
        if layer_idx < len(configs.layer_types)
        else False
    )

    # Apply input RMSNorm
    norm_x = rmsnorm_kernel(x, input_weight, configs.norm_eps)

    # Attention (with bias, sliding window, YaRN RoPE)
    h1 = attention_kernel(
        norm_x,
        qkv_weight,
        qkv_bias,
        configs.num_heads,
        configs.head_dim,
        configs.num_kv_heads,
        cache_k,
        cache_v,
        start_pos=start_pos,
        o_weight=o_weight,
        o_bias=o_bias,
        rope_theta=configs.rope_theta,
        rope_scaling_factor=configs.rope_scaling_factor,
        rope_original_max_position_embeddings=configs.rope_original_max_position_embeddings,
        is_sliding=is_sliding,
        sliding_window=configs.sliding_window,
    )

    # Residual connection after attention
    z = x + h1

    # Get shapes
    B, L, D = z.shape
    n_experts = router_weight.shape[-1]
    top_k = configs.num_experts_per_tok

    # Apply RMSNorm before MoE
    norm_z = rmsnorm_kernel(z, post_attention_weight, configs.norm_eps)

    # Router scores [B, L, n_experts]
    router_logits = np.matmul(norm_z, router_weight) + router_bias

    # Initialize output tensor
    output = np.empty_like(z)

    # Process each batch separately
    for b in range(B):
        for t in range(L):
            token_input = norm_z[b, t, :]
            token_logits = router_logits[b, t]

            # Apply softmax to normalize routing weights
            token_logits = softmax_kernel(token_logits)

            # Get top-k experts for this token
            top_k_logits, top_k_indices = tensor_apis.topk(token_logits, k=top_k)
            top_k_logits /= np.sum(top_k_logits, axis=-1, keepdims=True)

            # Process through each selected expert
            token_output = tensor_apis.zeros((D), dtype=output.dtype)

            for e in range(top_k):
                expert_idx = top_k_indices[e]
                weight = top_k_logits[e]

                expert_output = feedforward_kernel(
                    token_input,
                    gate_up_weight[expert_idx],
                    down_weight[expert_idx],
                    swiglu_limit=configs.swiglu_limit,
                    gate_up_bias=gate_up_bias[expert_idx],
                    down_bias=down_bias[expert_idx],
                )

                token_output += weight * expert_output

            output[b, t] = token_output

    # All-reduce for tensor parallelism
    output = cc.all_reduce(
        output, replica_groups=[list(range(dist.get_world_size()))], reduce_op=np.add
    )

    # Add residual connection
    final_output = z + output

    return final_output
