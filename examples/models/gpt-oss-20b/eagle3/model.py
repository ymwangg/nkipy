"""EAGLE3 draft model for speculative decoding with GPT-OSS-20B.

Single-layer Llama-style drafter with truncated 64k vocabulary,
YaRN RoPE (matching base model), and norm_before_residual.
"""

import math
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import build_rope_cache


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


def apply_rotary_emb(xq, xk, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)
    half = xq.shape[-1] // 2
    xq0, xq1 = xq[..., :half], xq[..., half:]
    xk0, xk1 = xk[..., :half], xk[..., half:]
    xq_out = torch.cat([xq0 * cos - xq1 * sin, xq0 * sin + xq1 * cos], dim=-1)
    xk_out = torch.cat([xk0 * cos - xk1 * sin, xk0 * sin + xk1 * cos], dim=-1)
    return xq_out, xk_out


class Attention(nn.Module):
    def __init__(self, hidden_size, n_heads, n_kv_heads, head_dim, input_size):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads
        self.scaling = 1.0 / math.sqrt(head_dim)

        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        self.q_proj = nn.Linear(input_size, q_dim, bias=False)
        self.k_proj = nn.Linear(input_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(input_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, hidden_size, bias=False)

    def forward(self, x, start_pos, cos, sin, cache_k, cache_v):
        B, S, _ = x.shape

        xq = self.q_proj(x).reshape(B, S, self.n_heads, self.head_dim)
        xk = self.k_proj(x).reshape(B, S, self.n_kv_heads, self.head_dim)
        xv = self.v_proj(x).reshape(B, S, self.n_kv_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, cos, sin)

        cache_k[:, start_pos:start_pos + S] = xk
        cache_v[:, start_pos:start_pos + S] = xv

        k_len = start_pos + S
        keys = cache_k[:, :k_len]
        values = cache_v[:, :k_len]

        if self.n_rep > 1:
            keys = keys.unsqueeze(3).expand(-1, -1, -1, self.n_rep, -1).reshape(B, k_len, self.n_heads, self.head_dim)
            values = values.unsqueeze(3).expand(-1, -1, -1, self.n_rep, -1).reshape(B, k_len, self.n_heads, self.head_dim)

        xq = xq.transpose(1, 2)
        keys = keys.transpose(1, 2)
        values = values.transpose(1, 2)

        attn_weights = torch.matmul(xq, keys.transpose(-2, -1)) * self.scaling
        if S > 1:
            mask = torch.triu(torch.full((S, k_len), -1e5, device=x.device, dtype=attn_weights.dtype), diagonal=start_pos + 1)
            attn_weights = attn_weights + mask[None, None]

        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(x.dtype)
        output = torch.matmul(attn_weights, values)
        output = output.transpose(1, 2).reshape(B, S, -1)
        return self.o_proj(output)


class MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Eagle3Model(nn.Module):
    """EAGLE3 single-layer draft model with truncated vocabulary."""

    def __init__(self, config_path):
        super().__init__()
        with open(config_path) as f:
            cfg = json.load(f)

        self.hidden_size = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.intermediate_size = cfg["intermediate_size"]
        self.vocab_size = cfg["vocab_size"]
        self.draft_vocab_size = cfg.get("draft_vocab_size", cfg.get("truncated_vocab_size", 64000))
        self.eps = cfg["rms_norm_eps"]

        # YaRN RoPE (same as base model)
        rope_cfg = cfg.get("rope_scaling", {})
        self.rope_theta = cfg.get("rope_theta", 150000.0)
        self.rope_scaling_factor = rope_cfg.get("factor", 32.0)
        self.rope_original_max_pos = rope_cfg.get("original_max_position_embeddings", 4096)

        # FC to project 3*hidden aux states -> hidden
        self.fc = nn.Linear(3 * self.hidden_size, self.hidden_size, bias=False)
        self.input_norm = RMSNorm(3 * self.hidden_size, self.eps)

        # Single decoder layer (input is 2*hidden_size: embeds + hidden concat)
        self.hidden_norm = RMSNorm(self.hidden_size, self.eps)
        self.input_layernorm = RMSNorm(self.hidden_size, self.eps)
        self.self_attn = Attention(
            self.hidden_size, self.n_heads, self.n_kv_heads, self.head_dim,
            input_size=2 * self.hidden_size,
        )
        self.post_attention_layernorm = RMSNorm(self.hidden_size, self.eps)
        self.mlp = MLP(self.hidden_size, self.intermediate_size)

        self.norm = RMSNorm(self.hidden_size, self.eps)

        # Truncated lm_head (64k vocab)
        self.lm_head = nn.Linear(self.hidden_size, self.draft_vocab_size, bias=False)

        # Draft-to-target mapping
        self.register_buffer("d2t", torch.arange(self.draft_vocab_size, dtype=torch.int32))

    def combine_hidden_states(self, aux_hidden_states):
        """Project [B, S, 3*H] -> [B, S, H] with norm_before_fc."""
        return self.fc(self.input_norm(aux_hidden_states))

    def forward(self, input_ids, start_pos, hidden_states, cos_cache, sin_cache, kv_cache):
        """Single-layer forward pass.

        Args:
            input_ids: [B, S] token ids
            start_pos: int position
            hidden_states: [B, S, H] projected aux hidden from base model
            cos_cache/sin_cache: YaRN RoPE caches
            kv_cache: (cache_k, cache_v) for the single layer
        """
        B, S = input_ids.shape
        cos = cos_cache[start_pos:start_pos + S]
        sin = sin_cache[start_pos:start_pos + S]

        embeds = self.embed_tokens(input_ids)

        # norm_before_residual: norm hidden first, then use as residual
        normed_hidden = self.hidden_norm(hidden_states)
        residual = normed_hidden

        # Concatenate normed embeds + normed hidden for attention
        normed_embeds = self.input_layernorm(embeds)
        attn_input = torch.cat([normed_embeds, normed_hidden], dim=-1)

        cache_k, cache_v = kv_cache
        h = residual + self.self_attn(attn_input, start_pos, cos, sin, cache_k, cache_v)
        out = h + self.mlp(self.post_attention_layernorm(h))

        out = self.norm(out)
        logits = self.lm_head(out)
        return logits

    def get_target_token(self, draft_token_id):
        """Map draft token ID to target vocabulary ID."""
        return draft_token_id + self.d2t[draft_token_id].item()
