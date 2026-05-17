# GPT-OSS-20B GPU Reference Implementation

Self-contained PyTorch implementation of GPT-OSS-20B (MoE, 32 experts, top-4).

Key architectural features:
- Alternating sliding window (128 tokens) and full attention layers
- YaRN RoPE scaling (factor 32, 131K context)
- Attention bias on QKV and output projections
- Clamped SiLU activation (swiglu_limit=7.0)
- Grouped query attention (64 heads, 8 KV heads, head_dim=64)
- MXFP4-quantized expert weights (dequantized at load time)

## Requirements

```
torch
transformers
safetensors
```

## Quickstart

```sh
python run_gpu.py -n 100 "The capital of France is"
```

Options:
```sh
python run_gpu.py --device cpu -n 20 "Hello"       # CPU inference
python run_gpu.py --max-seq-len 8192 -n 500 "..."  # Larger KV cache
```

## Benchmarking

```sh
python evaluate.py --benchmark -n 100 --model ~/models/gpt-oss-20b \
    --benchmark-warmup 2 --benchmark-runs 5
```

## Accuracy Validation

```sh
# 1. Generate HF baseline
python evaluate.py --generate-baseline -n 20 --model ~/models/gpt-oss-20b --output baseline.pt

# 2. Validate
python evaluate.py --validate -n 20 --model ~/models/gpt-oss-20b --baseline-path baseline.pt
```

## Files

| File | Purpose |
|---|---|
| `model.py` | Pure PyTorch model (attention, MoE, RoPE, RMSNorm) |
| `run_gpu.py` | Weight loading with MXFP4 dequantization + generation |
| `evaluate.py` | Benchmarking and accuracy validation |
| `config.py` | Model configuration from HuggingFace config |
| `tensor_preparation.py` | Pre-shard weights for multi-device inference |
