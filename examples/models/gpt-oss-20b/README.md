# GPT-OSS-20B on Trainium

A GPU reference implementation of GPT-OSS-20B (MoE, 32 experts, top-4) for AWS Trainium.

Key architectural features:
- Alternating sliding window (128 tokens) and full attention layers
- YaRN RoPE scaling (factor 32, 131K context)
- Attention bias on QKV and output projections
- Clamped SiLU activation (swiglu_limit=7.0)
- Grouped query attention (64 heads, 8 KV heads, head_dim=64)

## Setup

``` sh
cd nkipy
uv sync --all-groups
source .venv/bin/activate
cd examples/models/gpt-oss-20b
```

## Quickstart

`test.sh` handles weight preparation and runs a generation end-to-end:

``` sh
./test.sh
```

Or run generation directly (assumes weights are already prepared):

``` sh
WEIGHTS=./tmp_gpt_oss_20b
TP=8

torchrun --nproc-per-node $TP gpt_oss_20b.py \
    -n 500 --checkpoint $WEIGHTS --model ~/models/gpt-oss-20b \
    "The capital of France is"
```

## Benchmarking

Measure TTFT, decode latency percentiles (p50/p90/p99), and throughput:

``` sh
torchrun --nproc-per-node $TP evaluate.py --benchmark \
    -n 100 --checkpoint $WEIGHTS --model ~/models/gpt-oss-20b \
    --benchmark-warmup 2 --benchmark-runs 5 \
    --benchmark-output benchmark_report.json
```

## Accuracy validation

### 1. Generate a HF baseline (no torchrun needed)

``` sh
python evaluate.py --generate-baseline \
    -n 20 --model ~/models/gpt-oss-20b \
    --output baseline_tokens.pt
```

### 2. Validate NKIPy output against the baseline

``` sh
torchrun --nproc-per-node $TP evaluate.py --validate \
    -n 20 --checkpoint $WEIGHTS --model ~/models/gpt-oss-20b \
    --baseline-path baseline_tokens.pt
```

## Weight preparation

If you need to prepare weights separately from `test.sh`:

``` sh
python tensor_preparation.py \
    --model-name ~/models/gpt-oss-20b \
    --world-size 8 --head-dim 64 \
    --output-dir ./tmp_gpt_oss_20b
```

## Files

| File | Purpose |
|---|---|
| `gpt_oss_20b.py` | Model definition (`GptOss20BModel`) and text generation |
| `evaluate.py` | Benchmarking, accuracy validation, and HF baseline generation |
| `test.sh` | Smoke test: prepares weights and runs generation |
| `config.py` | Model configuration |
| `tensor_preparation.py` | Download and shard HF weights for tensor parallelism |
