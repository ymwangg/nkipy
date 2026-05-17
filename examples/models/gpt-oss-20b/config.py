from dataclasses import dataclass, field
from typing import List

from transformers import AutoConfig


@dataclass
class Config:
    hidden_size: int
    num_heads: int
    head_dim: int
    num_kv_heads: int
    num_layers: int
    num_experts_per_tok: int
    num_experts: int
    intermediate_size: int = 2880
    norm_eps: float = 1e-5
    rope_theta: float = 150000.0
    rope_scaling_factor: float = 32.0
    rope_original_max_position_embeddings: int = 4096
    sliding_window: int = 128
    layer_types: List[str] = field(default_factory=list)
    swiglu_limit: float = 7.0
    vocab_size: int = 201088


def get_config(model_name):
    hf_config = AutoConfig.from_pretrained(model_name)
    cfg_dict = hf_config.to_dict()

    # rope_scaling or rope_parameters depending on transformers version
    rope_cfg = cfg_dict.get("rope_scaling") or cfg_dict.get("rope_parameters", {})

    return Config(
        hidden_size=hf_config.hidden_size,
        intermediate_size=hf_config.intermediate_size,
        num_heads=hf_config.num_attention_heads,
        head_dim=hf_config.head_dim,
        num_kv_heads=hf_config.num_key_value_heads,
        norm_eps=hf_config.rms_norm_eps,
        num_layers=hf_config.num_hidden_layers,
        num_experts_per_tok=hf_config.num_experts_per_tok,
        num_experts=hf_config.num_local_experts,
        sliding_window=hf_config.sliding_window,
        layer_types=hf_config.layer_types,
        rope_theta=rope_cfg.get("rope_theta", 150000.0),
        rope_scaling_factor=rope_cfg.get("factor", 32.0),
        rope_original_max_position_embeddings=rope_cfg.get(
            "original_max_position_embeddings", 4096
        ),
        swiglu_limit=hf_config.swiglu_limit,
        vocab_size=hf_config.vocab_size,
    )
