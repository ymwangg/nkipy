"""P-EAGLE draft model for speculative decoding with GPT-OSS-20B.

Architecture: 4-layer Llama-style transformer that takes both token embeddings
and auxiliary hidden states from the base model to predict next tokens.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_llama3_rope_cache(head_dim, max_seq_len, base=500000.0, factor=8.0,
                            low_freq_factor=1.0, high_freq_factor=4.0,
                            original_max_pos=8192, device="cuda", dtype=torch.float32):
    """Build Llama3-style RoPE cache with frequency scaling."""
    dim = head_dim
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim))

    # Llama3 frequency scaling
    low_freq_wavelen = original_max_pos / low_freq_factor
    high_freq_wavelen = original_max_pos / high_freq_factor

    wavelens = 2 * math.pi / freqs
    smooth = (original_max_pos / wavelens - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smooth = smooth.clamp(0, 1)

    # Interpolate between original and scaled frequencies
    scaled_freqs = freqs / factor
    freqs = torch.where(wavelens > low_freq_wavelen,
                        scaled_freqs,
                        torch.where(wavelens < high_freq_wavelen,
                                    freqs,
                                    (1 - smooth) * scaled_freqs + smooth * freqs))

    t = torch.arange(max_seq_len, device=device, dtype=torch.float64)
    angles = torch.outer(t, freqs).float()

    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rotary_emb(xq, xk, cos, sin):
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)

    half = xq.shape[-1] // 2
    xq0, xq1 = xq[..., :half], xq[..., half:]
    xk0, xk1 = xk[..., :half], xk[..., half:]

    xq_out = torch.cat([xq0 * cos - xq1 * sin, xq0 * sin + xq1 * cos], dim=-1)
    xk_out = torch.cat([xk0 * cos - xk1 * sin, xk0 * sin + xk1 * cos], dim=-1)
    return xq_out, xk_out


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x.float().pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class Attention(nn.Module):
    def __init__(self, hidden_size, n_heads, n_kv_heads, head_dim, input_size=None):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.n_rep = n_heads // n_kv_heads
        self.scaling = 1.0 / math.sqrt(head_dim)

        q_dim = n_heads * head_dim
        kv_dim = n_kv_heads * head_dim
        qkv_input = input_size or hidden_size

        self.q_proj = nn.Linear(qkv_input, q_dim, bias=False)
        self.k_proj = nn.Linear(qkv_input, kv_dim, bias=False)
        self.v_proj = nn.Linear(qkv_input, kv_dim, bias=False)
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


class DecoderLayer(nn.Module):
    def __init__(self, hidden_size, n_heads, n_kv_heads, head_dim,
                 intermediate_size, eps, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        # Layer 0 has 2*hidden_size input to attention (embeds + hidden concat)
        attn_input_size = 2 * hidden_size if layer_idx == 0 else hidden_size
        self.self_attn = Attention(hidden_size, n_heads, n_kv_heads, head_dim,
                                   input_size=attn_input_size)
        self.mlp = MLP(hidden_size, intermediate_size)
        self.input_layernorm = RMSNorm(hidden_size, eps)
        self.post_attention_layernorm = RMSNorm(hidden_size, eps)
        if layer_idx == 0:
            self.hidden_norm = RMSNorm(hidden_size, eps)

    def forward(self, embeds, hidden_states, start_pos, cos, sin, cache_k, cache_v):
        if self.layer_idx == 0:
            # First layer: norm both inputs then concatenate for attention
            normed_embeds = self.input_layernorm(embeds)
            normed_hidden = self.hidden_norm(hidden_states)
            attn_input = torch.cat([normed_embeds, normed_hidden], dim=-1)
            residual = hidden_states
        else:
            residual = hidden_states
            attn_input = self.input_layernorm(hidden_states)

        h = residual + self.self_attn(attn_input, start_pos, cos, sin, cache_k, cache_v)
        out = h + self.mlp(self.post_attention_layernorm(h))
        return out


class PEagleModel(nn.Module):
    """P-EAGLE draft model for speculative decoding.

    Takes token embeddings and auxiliary hidden states from the base model,
    produces draft logits for speculative verification.
    """

    def __init__(self, config_path):
        super().__init__()
        import json
        with open(config_path) as f:
            cfg = json.load(f)

        self.hidden_size = cfg["hidden_size"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv_heads = cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.n_layers = cfg["num_hidden_layers"]
        self.intermediate_size = cfg["intermediate_size"]
        self.vocab_size = cfg["vocab_size"]
        self.draft_vocab_size = cfg.get("draft_vocab_size", self.vocab_size)
        self.eps = cfg["rms_norm_eps"]
        self.ptd_token_id = cfg.get("ptd_token_id", 201020)

        # Rope config
        rope_cfg = cfg.get("rope_scaling", {})
        self.rope_theta = cfg.get("rope_theta", 500000.0)
        self.rope_factor = rope_cfg.get("factor", 8.0)
        self.rope_low_freq_factor = rope_cfg.get("low_freq_factor", 1.0)
        self.rope_high_freq_factor = rope_cfg.get("high_freq_factor", 4.0)
        self.rope_original_max_pos = rope_cfg.get("original_max_position_embeddings", 8192)

        # Embedding
        self.embed_tokens = nn.Embedding(self.vocab_size, self.hidden_size)

        # FC to project 3*hidden_size auxiliary states to hidden_size
        self.fc = nn.Linear(3 * self.hidden_size, self.hidden_size, bias=False)

        # Decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(self.hidden_size, self.n_heads, self.n_kv_heads,
                         self.head_dim, self.intermediate_size, self.eps, i)
            for i in range(self.n_layers)
        ])

        self.norm = RMSNorm(self.hidden_size, self.eps)
        self.lm_head = nn.Linear(self.hidden_size, self.draft_vocab_size, bias=False)

        # Draft-to-target vocab mapping
        self.register_buffer("d2t", torch.arange(self.draft_vocab_size, dtype=torch.long))
        # Mask hidden state for parallel drafting
        self.register_buffer("mask_hidden", torch.zeros(1, 1, 3 * self.hidden_size))

    def forward(self, input_ids, positions, hidden_states, cos_cache, sin_cache, kv_caches):
        """Forward pass of the draft model.

        Args:
            input_ids: [B, S] token ids (shifted by 1 from base model)
            positions: start_pos for KV cache
            hidden_states: [B, S, hidden_size] projected auxiliary hidden states
            cos_cache/sin_cache: RoPE caches
            kv_caches: list of (cache_k, cache_v) per layer
        """
        B, S = input_ids.shape
        start_pos = positions

        cos = cos_cache[start_pos:start_pos + S]
        sin = sin_cache[start_pos:start_pos + S]

        embeds = self.embed_tokens(input_ids)

        x = hidden_states
        for i, layer in enumerate(self.layers):
            cache_k, cache_v = kv_caches[i]
            x = layer(embeds, x, start_pos, cos, sin, cache_k, cache_v)

        x = self.norm(x)
        logits = self.lm_head(x)
        return logits

    def combine_hidden_states(self, aux_hidden_states):
        """Project concatenated auxiliary hidden states [B, S, 3*H] -> [B, S, H]."""
        return self.fc(aux_hidden_states)
