#!/bin/bash
# Test script for GPT-OSS-20B on Trainium
# Usage: bash test.sh

set -e

echo "=========================================="
echo "GPT-OSS-20B Test Script"
echo "=========================================="

# Step 1: Clean compilation cache
echo ""
echo "[1/3] Cleaning compilation cache..."
rm -rf build/ 2>/dev/null || true
echo "Done"

# Step 2: Check and prepare weights
echo ""
echo "[2/3] Checking weights..."

MODEL_PATH="$HOME/models/gpt-oss-20b"
WEIGHTS_PATH="./tmp_gpt_oss_20b"
TP_DEGREE=8 # Tensor parallelism

if [ ! -d "$WEIGHTS_PATH" ]; then
    echo "Weights not found. Converting..."
    python tensor_preparation.py --model-name "$MODEL_PATH" --world-size "$TP_DEGREE" --head-dim 64 --output-dir="$WEIGHTS_PATH"
    echo "Weights prepared"
else
    echo "Weights found at $WEIGHTS_PATH"
fi

# Step 3: Run example
echo ""
echo "[3/3] Running GPT-OSS-20B inference..."
echo "=========================================="

export NEURON_RT_ASYNC_EXEC_MAX_INFLIGHT_REQUESTS=16
torchrun --nproc-per-node "$TP_DEGREE" gpt_oss_20b.py -n 500 --checkpoint "$WEIGHTS_PATH" --model "$MODEL_PATH"

echo ""
echo "=========================================="
echo "Test passed!"
echo "=========================================="
