"""Speculative decoding with EAGLE3 draft model and GPT-OSS-20B base model."""

import os

import torch
from safetensors import safe_open

from .model import Eagle3Model


def load_eagle3(model_path, base_model, device="cuda"):
    """Load EAGLE3 model, sharing embed_tokens with base model."""
    config_path = os.path.join(model_path, "config.json")
    draft = Eagle3Model(config_path)

    weight_path = os.path.join(model_path, "model.safetensors")
    with safe_open(weight_path, framework="pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}

    # Layer 0
    draft.self_attn.q_proj.weight.data.copy_(state["layers.0.self_attn.q_proj.weight"])
    draft.self_attn.k_proj.weight.data.copy_(state["layers.0.self_attn.k_proj.weight"])
    draft.self_attn.v_proj.weight.data.copy_(state["layers.0.self_attn.v_proj.weight"])
    draft.self_attn.o_proj.weight.data.copy_(state["layers.0.self_attn.o_proj.weight"])
    draft.mlp.gate_proj.weight.data.copy_(state["layers.0.mlp.gate_proj.weight"])
    draft.mlp.up_proj.weight.data.copy_(state["layers.0.mlp.up_proj.weight"])
    draft.mlp.down_proj.weight.data.copy_(state["layers.0.mlp.down_proj.weight"])
    draft.input_layernorm.weight.data.copy_(state["layers.0.input_layernorm.weight"])
    draft.post_attention_layernorm.weight.data.copy_(state["layers.0.post_attention_layernorm.weight"])
    draft.hidden_norm.weight.data.copy_(state["layers.0.hidden_norm.weight"])

    # FC, norm, lm_head
    draft.fc.weight.data.copy_(state["fc.weight"])
    draft.norm.weight.data.copy_(state["norm.weight"])
    draft.lm_head.weight.data.copy_(state["lm_head.weight"])

    # d2t mapping
    if "d2t" in state:
        draft.d2t.copy_(state["d2t"])

    # Share embed_tokens with base model (full vocab)
    draft.embed_tokens = base_model.embed_tokens

    draft = draft.to(dtype=torch.bfloat16, device=device)
    draft.eval()
    return draft


@torch.inference_mode()
def speculative_generate(
    base_model, draft_model, input_ids,
    max_new_tokens, num_speculative=3,
    cos_cache=None, sin_cache=None, kv_caches_base=None,
    kv_cache_draft=None,
    aux_layer_indices=None,
):
    """Generate tokens using speculative decoding with EAGLE3.

    Uses the same RoPE cache for both models (YaRN, matching base).
    K=1 for correctness (sequential draft, single-token verify).

    Yields (token_tensor, was_accepted) per generated token.
    """
    if aux_layer_indices is None:
        n_layers = base_model.config.num_layers
        aux_layer_indices = [2, n_layers // 2, n_layers - 3]

    B = input_ids.shape[0]
    device = input_ids.device
    context_len = input_ids.shape[1]

    # d2t mapping for converting draft predictions to target vocab
    d2t = draft_model.d2t.long()

    # === Prefill base model ===
    logits, aux_states = base_model(
        input_ids, 0, cos_cache, sin_cache, kv_caches_base,
        aux_layer_indices=aux_layer_indices,
    )
    first_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    base_pos = context_len

    # Prefill draft model
    full_aux = torch.cat(aux_states, dim=-1)
    full_hidden = draft_model.combine_hidden_states(full_aux)
    _ = draft_model(input_ids, 0, full_hidden, cos_cache, sin_cache, kv_cache_draft)
    draft_pos = context_len

    # Last aux for next step
    last_aux = torch.cat([s[:, -1:, :] for s in aux_states], dim=-1)
    last_hidden = draft_model.combine_hidden_states(last_aux)

    yield first_token, True
    generated = 1
    prev_token = first_token

    while generated < max_new_tokens:
        # === Draft: predict one token ===
        draft_logits = draft_model(
            prev_token, draft_pos, last_hidden,
            cos_cache, sin_cache, kv_cache_draft,
        )
        draft_pred = draft_logits[:, -1, :].argmax(dim=-1)  # [B] in draft vocab
        # Map to target vocab
        draft_target = (draft_pred + d2t[draft_pred]).unsqueeze(-1)  # [B, 1]
        draft_pos += 1

        # === Verify: run base model on prev_token to get ground truth ===
        logits, aux_states = base_model(
            prev_token, base_pos, cos_cache, sin_cache, kv_caches_base,
            aux_layer_indices=aux_layer_indices,
        )
        base_pred = logits[:, -1, :].argmax(dim=-1, keepdim=True)  # [B, 1]
        base_pos += 1

        # Update aux hidden states
        last_aux = torch.cat([s[:, -1:, :] for s in aux_states], dim=-1)
        last_hidden = draft_model.combine_hidden_states(last_aux)

        # === Accept/reject ===
        if draft_target[0, 0].item() == base_pred[0, 0].item():
            yield draft_target, True
            generated += 1
            prev_token = draft_target
            if generated >= max_new_tokens:
                return
        else:
            # Reject: use base model's prediction, rollback draft KV
            yield base_pred, False
            generated += 1
            prev_token = base_pred

            # Rollback draft cache (the draft wrote at draft_pos-1 for the wrong token)
            cache_k, cache_v = kv_cache_draft
            cache_k[:, draft_pos - 1:draft_pos] = 0
            cache_v[:, draft_pos - 1:draft_pos] = 0
            draft_pos -= 1

            if generated >= max_new_tokens:
                return

            # Feed the correction through the draft model to keep it in sync
            _ = draft_model(
                base_pred, draft_pos, last_hidden,
                cos_cache, sin_cache, kv_cache_draft,
            )
            draft_pos += 1
