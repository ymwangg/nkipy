"""Pure PyTorch implementation of GPT-OSS-20B for GPU/CPU inference."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config


def _yarn_find_correction_dim(num_rotations, dim, base, max_position_embeddings):
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def _yarn_find_correction_range(beta_fast, beta_slow, dim, base, max_pos):
    low = math.floor(_yarn_find_correction_dim(beta_fast, dim, base, max_pos))
    high = math.ceil(_yarn_find_correction_dim(beta_slow, dim, base, max_pos))
    return max(int(low), 0), min(int(high), dim - 1)


def _yarn_linear_ramp_mask(low, high, dim, device):
    if low == high:
        high += 0.001
    t = torch.arange(dim, dtype=torch.float32, device=device)
    return ((t - low) / (high - low)).clamp(0, 1)


def build_rope_cache(
    head_dim, max_seq_len, base, factor, original_max_pos, device, dtype=torch.float32
):
    """Build YaRN-scaled RoPE cos/sin cache."""
    dim = head_dim
    freq_extra = 1.0 / (base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim))
    freq_inter = 1.0 / (factor * base ** (torch.arange(0, dim, 2, device=device, dtype=torch.float64) / dim))

    low, high = _yarn_find_correction_range(32.0, 1.0, dim, base, original_max_pos)
    inv_freq_mask = 1.0 - _yarn_linear_ramp_mask(low, high, dim // 2, device).to(torch.float64)

    inv_freq = freq_inter * (1 - inv_freq_mask) + freq_extra * inv_freq_mask

    t = torch.arange(max_seq_len, device=device, dtype=torch.float64)
    freqs = torch.outer(t, inv_freq).float()

    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rotary_emb(xq, xk, cos, sin):
    """Apply RoPE. cos/sin shape: [seq_len, head_dim//2]."""
    cos = cos.unsqueeze(0).unsqueeze(2)  # [1, S, 1, D/2]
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
    def __init__(self, config: Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.n_heads = config.num_heads
        self.n_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.is_sliding = config.layer_types[layer_idx] == "sliding_attention"
        self.scaling = 1.0 / math.sqrt(self.head_dim)

        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim

        self.qkv_proj = nn.Linear(config.hidden_size, q_dim + 2 * kv_dim, bias=True)
        self.o_proj = nn.Linear(q_dim, config.hidden_size, bias=True)
        self.sinks = nn.Parameter(torch.zeros(self.n_heads))

    def forward(self, x, start_pos, cos, sin, cache_k, cache_v):
        B, S, _ = x.shape

        qkv = self.qkv_proj(x)
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        xq = qkv[..., :q_dim].reshape(B, S, self.n_heads, self.head_dim)
        xk = qkv[..., q_dim:q_dim + kv_dim].reshape(B, S, self.n_kv_heads, self.head_dim)
        xv = qkv[..., q_dim + kv_dim:].reshape(B, S, self.n_kv_heads, self.head_dim)

        xq, xk = apply_rotary_emb(xq, xk, cos, sin)

        # KV cache update
        cache_k[:, start_pos:start_pos + S] = xk
        cache_v[:, start_pos:start_pos + S] = xv

        k_len = start_pos + S
        keys = cache_k[:, :k_len]    # [B, k_len, n_kv, D]
        values = cache_v[:, :k_len]

        # GQA expand KV heads
        if self.n_rep > 1:
            keys = keys.unsqueeze(3).expand(-1, -1, -1, self.n_rep, -1).reshape(B, k_len, self.n_heads, self.head_dim)
            values = values.unsqueeze(3).expand(-1, -1, -1, self.n_rep, -1).reshape(B, k_len, self.n_heads, self.head_dim)

        # BSHD -> BHSD
        xq = xq.transpose(1, 2)        # [B, n_heads, S, D]
        keys = keys.transpose(1, 2)    # [B, n_heads, k_len, D]
        values = values.transpose(1, 2)

        # Attention scores: [B, n_heads, S, k_len]
        attn_weights = torch.matmul(xq, keys.transpose(-2, -1)) * self.scaling

        # Causal + sliding window mask (only needed for prefill; decode S=1 is always causal)
        if S > 1:
            mask = torch.triu(torch.full((S, k_len), -1e5, device=x.device, dtype=attn_weights.dtype), diagonal=start_pos + 1)
            if self.is_sliding:
                mask += torch.tril(torch.full((S, k_len), -1e5, device=x.device, dtype=attn_weights.dtype), diagonal=start_pos - self.config.sliding_window)
            attn_weights = attn_weights + mask[None, None]
        elif self.is_sliding and k_len > self.config.sliding_window:
            # Decode: mask out positions beyond sliding window
            mask = torch.zeros(1, 1, 1, k_len, device=x.device, dtype=attn_weights.dtype)
            mask[:, :, :, :k_len - self.config.sliding_window] = -1e5
            attn_weights = attn_weights + mask

        # Attention sinks
        sinks = self.sinks.reshape(1, -1, 1, 1).expand(B, -1, S, -1)
        combined = torch.cat([attn_weights, sinks], dim=-1)
        combined = combined - combined.amax(dim=-1, keepdim=True)
        probs = F.softmax(combined, dim=-1, dtype=torch.float32)
        attn_weights = probs[..., :-1].to(x.dtype)

        output = torch.matmul(attn_weights, values)
        output = output.transpose(1, 2).reshape(B, S, -1)
        return self.o_proj(output)


class MoELayer(nn.Module):
    ALPHA = 1.702

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.n_experts = config.num_experts
        self.top_k = config.num_experts_per_tok
        self.limit = config.swiglu_limit

        self.router = nn.Linear(config.hidden_size, self.n_experts, bias=True)
        self.gate_up_weight = nn.Parameter(torch.empty(self.n_experts, config.hidden_size, 2 * config.intermediate_size))
        self.gate_up_bias = nn.Parameter(torch.zeros(self.n_experts, 2 * config.intermediate_size))
        self.down_weight = nn.Parameter(torch.empty(self.n_experts, config.intermediate_size, config.hidden_size))
        self.down_bias = nn.Parameter(torch.zeros(self.n_experts, config.hidden_size))

    def _apply_gate(self, gate_up):
        """Interleaved gate/up split with clamped sigmoid gating."""
        gate = gate_up[..., ::2]
        up = gate_up[..., 1::2]
        gate = gate.clamp(max=self.limit)
        up = up.clamp(min=-self.limit, max=self.limit)
        glu = gate * torch.sigmoid(gate * self.ALPHA)
        return (up + 1) * glu

    def forward(self, x):
        B, S, D = x.shape
        x_flat = x.reshape(-1, D)
        N = x_flat.shape[0]

        # Router: softmax over top-k only
        router_logits = self.router(x_flat)
        top_values, top_indices = torch.topk(router_logits, self.top_k, dim=-1)
        routing_weights = F.softmax(top_values, dim=-1, dtype=torch.float32).to(x.dtype)

        # Fast path for decode (single token): avoid scatter/gather overhead
        if N == 1:
            output = torch.zeros(1, D, device=x.device, dtype=x.dtype)
            for k in range(self.top_k):
                eidx = top_indices[0, k]
                gate_up = x_flat @ self.gate_up_weight[eidx] + self.gate_up_bias[eidx]
                gated = self._apply_gate(gate_up)
                expert_out = gated @ self.down_weight[eidx] + self.down_bias[eidx]
                output += routing_weights[0, k] * expert_out
            return output.reshape(B, S, D)

        # Prefill: process each expert that has tokens routed to it
        output = torch.zeros_like(x_flat)
        expert_mask = F.one_hot(top_indices, num_classes=self.n_experts)  # [N, top_k, n_experts]
        expert_mask = expert_mask.permute(2, 1, 0)  # [n_experts, top_k, N]

        for expert_idx in range(self.n_experts):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            if token_idx.numel() == 0:
                continue

            expert_input = x_flat[token_idx]
            gate_up = expert_input @ self.gate_up_weight[expert_idx] + self.gate_up_bias[expert_idx]
            gated = self._apply_gate(gate_up)
            expert_out = gated @ self.down_weight[expert_idx] + self.down_bias[expert_idx]

            weights = routing_weights[token_idx, top_k_pos].unsqueeze(-1)
            output.index_add_(0, token_idx, (weights * expert_out).to(x.dtype))

        return output.reshape(B, S, D)


class TransformerLayer(nn.Module):
    def __init__(self, config: Config, layer_idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.attention = Attention(config, layer_idx)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.moe = MoELayer(config)

    def forward(self, x, start_pos, cos, sin, cache_k, cache_v):
        h = x + self.attention(self.input_layernorm(x), start_pos, cos, sin, cache_k, cache_v)
        out = h + self.moe(self.post_attention_layernorm(h))
        return out


class GptOss20B(nn.Module):
    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerLayer(config, i) for i in range(config.num_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, start_pos, cos_cache, sin_cache, kv_caches,
                aux_layer_indices=None):
        """Forward pass. If aux_layer_indices is provided, also returns auxiliary hidden states."""
        x = self.embed_tokens(input_ids)
        seq_len = x.shape[1]

        cos = cos_cache[start_pos:start_pos + seq_len]
        sin = sin_cache[start_pos:start_pos + seq_len]

        aux_states = [] if aux_layer_indices else None
        for i, layer in enumerate(self.layers):
            cache_k, cache_v = kv_caches[i]
            x = layer(x, start_pos, cos, sin, cache_k, cache_v)
            if aux_layer_indices and i in aux_layer_indices:
                aux_states.append(x)

        x = self.norm(x)
        logits = self.lm_head(x[:, -1:, :])

        if aux_layer_indices:
            return logits, aux_states
        return logits

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, cos_cache, sin_cache, kv_caches):
        """Generate tokens autoregressively with KV cache."""
        B, context_len = input_ids.shape

        # Prefill: process full context, cache all KV
        logits = self(input_ids, 0, cos_cache, sin_cache, kv_caches)
        next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        yield next_token

        # Decode: one token at a time, reusing cached KV
        for pos in range(context_len, context_len + max_new_tokens - 1):
            logits = self(next_token, pos, cos_cache, sin_cache, kv_caches)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            yield next_token
