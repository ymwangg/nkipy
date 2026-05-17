"""Speculative decoding with P-EAGLE draft model and GPT-OSS-20B base model."""

import os

import torch
from safetensors import safe_open

from .model import PEagleModel, build_llama3_rope_cache


def load_p_eagle(model_path, base_model, device="cuda"):
    """Load P-EAGLE model, sharing embed_tokens and lm_head with base model."""
    config_path = os.path.join(model_path, "config.json")
    draft = PEagleModel(config_path)

    weight_path = os.path.join(model_path, "model.safetensors")
    with safe_open(weight_path, framework="pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}

    # Map weights: midlayer -> layer 0, layers.1-3 -> layers 1-3
    layer_map = {"midlayer": 0}
    for i in range(1, 4):
        layer_map[f"layers.{i}"] = i

    for src_prefix, layer_idx in layer_map.items():
        layer = draft.layers[layer_idx]
        layer.self_attn.q_proj.weight.data.copy_(state[f"{src_prefix}.self_attn.q_proj.weight"])
        layer.self_attn.k_proj.weight.data.copy_(state[f"{src_prefix}.self_attn.k_proj.weight"])
        layer.self_attn.v_proj.weight.data.copy_(state[f"{src_prefix}.self_attn.v_proj.weight"])
        layer.self_attn.o_proj.weight.data.copy_(state[f"{src_prefix}.self_attn.o_proj.weight"])
        layer.mlp.gate_proj.weight.data.copy_(state[f"{src_prefix}.mlp.gate_proj.weight"])
        layer.mlp.up_proj.weight.data.copy_(state[f"{src_prefix}.mlp.up_proj.weight"])
        layer.mlp.down_proj.weight.data.copy_(state[f"{src_prefix}.mlp.down_proj.weight"])
        layer.input_layernorm.weight.data.copy_(state[f"{src_prefix}.input_layernorm.weight"])
        layer.post_attention_layernorm.weight.data.copy_(state[f"{src_prefix}.post_attention_layernorm.weight"])
        if layer_idx == 0:
            layer.hidden_norm.weight.data.copy_(state[f"{src_prefix}.hidden_norm.weight"])

    draft.fc.weight.data.copy_(state["fc.weight"])
    draft.norm.weight.data.copy_(state["norm.weight"])

    if "d2t" in state:
        draft.d2t.copy_(state["d2t"])
    if "mask_hidden" in state:
        draft.mask_hidden.copy_(state["mask_hidden"].reshape(1, 1, -1))

    # Share embed_tokens and lm_head with base model
    draft.embed_tokens.weight = base_model.embed_tokens.weight
    draft.lm_head.weight = base_model.lm_head.weight

    draft = draft.to(dtype=torch.bfloat16, device=device)
    draft.eval()
    return draft


@torch.inference_mode()
def speculative_generate(
    base_model, draft_model, input_ids,
    max_new_tokens, num_speculative=3,
    cos_cache_base=None, sin_cache_base=None, kv_caches_base=None,
    cos_cache_draft=None, sin_cache_draft=None, kv_caches_draft=None,
    aux_layer_indices=None,
):
    """Generate tokens using speculative decoding with P-EAGLE.

    Yields (token_ids_tensor, was_draft_accepted_bool) per token.
    """
    if aux_layer_indices is None:
        n_layers = base_model.config.num_layers
        aux_layer_indices = [2, n_layers // 2, n_layers - 3]

    B = input_ids.shape[0]
    device = input_ids.device
    context_len = input_ids.shape[1]

    # === Prefill base model (collect aux hidden states) ===
    logits, aux_states = base_model(
        input_ids, 0, cos_cache_base, sin_cache_base, kv_caches_base,
        aux_layer_indices=aux_layer_indices,
    )
    first_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    base_pos = context_len

    # Build combined aux for draft prefill
    full_aux = torch.cat(aux_states, dim=-1)  # [B, context_len, 3*H]
    full_hidden = draft_model.combine_hidden_states(full_aux)

    # Prefill draft model
    _ = draft_model(input_ids, 0, full_hidden, cos_cache_draft, sin_cache_draft, kv_caches_draft)
    draft_pos = context_len

    # Last-position aux for next draft step
    last_aux = torch.cat([s[:, -1:, :] for s in aux_states], dim=-1)
    last_hidden = draft_model.combine_hidden_states(last_aux)

    yield first_token, True
    generated = 1
    prev_token = first_token

    while generated < max_new_tokens:
        # === Draft phase: parallel drafting (single forward pass for K tokens) ===
        K = min(num_speculative, max_new_tokens - generated)

        # Build input: [prev_token, mask_token, mask_token, ...]
        mask_id = draft_model.ptd_token_id
        mask_ids = torch.full((B, K - 1), mask_id, dtype=prev_token.dtype, device=device)
        draft_input_ids = torch.cat([prev_token, mask_ids], dim=1)  # [B, K]

        # Build hidden states: [last_hidden, mask_hidden, mask_hidden, ...]
        mask_h = draft_model.combine_hidden_states(
            draft_model.mask_hidden.expand(B, 1, -1)
        )
        if K > 1:
            hidden_input = torch.cat([last_hidden, mask_h.expand(B, K - 1, -1)], dim=1)
        else:
            hidden_input = last_hidden

        # Single forward pass produces logits for all K positions
        draft_logits = draft_model(
            draft_input_ids, draft_pos, hidden_input,
            cos_cache_draft, sin_cache_draft, kv_caches_draft,
        )
        draft_ids = draft_logits.argmax(dim=-1)  # [B, K]
        draft_pos += K

        # === Verify: run base model on [prev_token, draft_0, ..., draft_{K-1}] ===
        # prev_token at base_pos, draft tokens at base_pos+1..base_pos+K
        # The output at position i predicts the token AFTER verify_ids[i]
        verify_ids = torch.cat([prev_token, draft_ids], dim=1)  # [B, 1+K]
        x = base_model.embed_tokens(verify_ids)
        S = x.shape[1]
        cos_b = cos_cache_base[base_pos:base_pos + S]
        sin_b = sin_cache_base[base_pos:base_pos + S]

        aux_states = []
        for i, layer in enumerate(base_model.layers):
            cache_k, cache_v = kv_caches_base[i]
            x = layer(x, base_pos, cos_b, sin_b, cache_k, cache_v)
            if i in aux_layer_indices:
                aux_states.append(x.clone())

        x_normed = base_model.norm(x)
        full_logits = base_model.lm_head(x_normed)  # [B, 1+K, vocab]
        verify_tokens = full_logits.argmax(dim=-1)  # [B, 1+K]
        # verify_tokens[0, 0] = base prediction after prev_token = should be draft_ids[0]
        # verify_tokens[0, i] = base prediction after seeing prev_token + draft_ids[:i]

        # === Accept/reject ===
        accepted = 0
        for i in range(K):
            if verify_tokens[0, i].item() == draft_ids[0, i].item():
                accepted += 1
            else:
                break

        # Advance base_pos for prev_token + accepted draft tokens
        base_pos += 1 + accepted

        # Yield accepted draft tokens
        for i in range(accepted):
            generated += 1
            yield draft_ids[:, i:i+1], True
            if generated >= max_new_tokens:
                return

        # Yield the correction token
        correction = verify_tokens[:, accepted:accepted+1]
        generated += 1
        yield correction, False
        if generated >= max_new_tokens:
            return

        # === Roll back KV caches beyond accepted positions ===
        rollback_end = base_pos + (K - accepted)
        for cache_k, cache_v in kv_caches_base:
            cache_k[:, base_pos:rollback_end] = 0
            cache_v[:, base_pos:rollback_end] = 0

        # Roll back draft KV cache
        old_draft_pos = draft_pos
        draft_pos = draft_pos - K + accepted + 1
        for cache_k, cache_v in kv_caches_draft:
            cache_k[:, draft_pos:old_draft_pos] = 0
            cache_v[:, draft_pos:old_draft_pos] = 0

        # Update hidden state for next iteration
        prev_token = correction
        # aux_states has shape [B, 1+K, H] — take position 'accepted' (after prev_token)
        aux_idx = accepted
        last_aux = torch.cat([s[:, aux_idx:aux_idx+1, :] for s in aux_states], dim=-1)
        last_hidden = draft_model.combine_hidden_states(last_aux)
