"""GPU reference inference for GPT-OSS-20B with MXFP4 dequantization."""
import argparse
import os
import sys
import time

import torch
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# FP4 (E2M1) lookup table
_FP4_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def dequantize_mxfp4(blocks: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP4 blocks + scales to bfloat16."""
    prefix_shape = blocks.shape[:-2]
    num_blocks = blocks.shape[-2]

    low_nibbles = blocks & 0x0F
    high_nibbles = (blocks >> 4) & 0x0F
    nibbles = torch.stack([low_nibbles, high_nibbles], dim=-1)
    nibbles = nibbles.reshape(*prefix_shape, num_blocks, 32)

    values = _FP4_LUT[nibbles.long()]

    scale_float = torch.pow(2.0, scales.float() - 127.0)
    scale_float = scale_float.unsqueeze(-1)

    dequantized = values * scale_float
    return dequantized.reshape(*prefix_shape, num_blocks * 32).to(torch.bfloat16)


def load_and_patch_model(model_path, device="cuda"):
    """Load the model and patch in dequantized MXFP4 expert weights."""
    config = AutoConfig.from_pretrained(model_path)
    if hasattr(config, "quantization_config"):
        delattr(config, "quantization_config")

    print("Loading model skeleton...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        config=config,
        dtype=torch.bfloat16,
        device_map=device,
    )

    # Load raw safetensors to get MXFP4 blocks/scales
    import glob
    safetensor_files = sorted(glob.glob(os.path.join(model_path, "model*.safetensors")))

    print("Dequantizing MXFP4 expert weights...")
    raw_state = {}
    for fpath in safetensor_files:
        with safe_open(fpath, framework="pt") as f:
            for key in f.keys():
                if "blocks" in key or "scales" in key or "proj_bias" in key:
                    raw_state[key] = f.get_tensor(key)

    # Patch each layer's expert weights
    n_layers = config.num_hidden_layers
    for layer_id in range(n_layers):
        prefix = f"model.layers.{layer_id}.mlp.experts"

        for proj in ["gate_up_proj", "down_proj"]:
            blocks_key = f"{prefix}.{proj}_blocks"
            scales_key = f"{prefix}.{proj}_scales"
            bias_key = f"{prefix}.{proj}_bias"

            if blocks_key in raw_state:
                # dequant shape: [n_experts, out_features, in_features]
                # Model param shape: [n_experts, in_features, out_features]
                dequant = dequantize_mxfp4(raw_state[blocks_key], raw_state[scales_key])
                dequant = dequant.transpose(1, 2)

                param_name = f"model.layers.{layer_id}.mlp.experts.{proj}"
                parts = param_name.split(".")
                obj = model
                for p in parts[:-1]:
                    obj = getattr(obj, p)
                param = getattr(obj, parts[-1])
                with torch.no_grad():
                    param.copy_(dequant.to(param.device))

            if bias_key in raw_state:
                bias_param_name = f"model.layers.{layer_id}.mlp.experts.{proj}_bias"
                parts = bias_param_name.split(".")
                obj = model
                for p in parts[:-1]:
                    obj = getattr(obj, p)
                param = getattr(obj, parts[-1])
                with torch.no_grad():
                    param.copy_(raw_state[bias_key].to(param.device))

    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", "--max-new-tokens", type=int, default=16)
    parser.add_argument("prompt", nargs="?", default="The capital of France is")
    parser.add_argument("--model", default=os.path.expanduser("~/models/gpt-oss-20b"))
    args = parser.parse_args()

    print(f"Loading model from {args.model}...")
    model = load_and_patch_model(args.model)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = tokenizer(args.prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    print(f"Generating {args.max_new_tokens} tokens...")
    print(f"\n{args.prompt}", end="", flush=True)

    start = time.time()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )

    generated = outputs[0, input_len:]
    end = time.time()

    text = tokenizer.decode(generated, skip_special_tokens=True)
    print(text)

    elapsed = end - start
    n_tokens = len(generated)
    print(f"\nGenerated {n_tokens} tokens in {elapsed:.2f}s ({n_tokens/elapsed:.1f} tok/s)")


if __name__ == "__main__":
    main()
