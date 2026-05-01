#!/usr/bin/env python3
"""
Feedforward Layer Example using KernelGen Backend

This example demonstrates how to:
1. Define a feedforward projection with SiLU activation using NKIPy
2. Compile it using the kernelgen backend (MLIR-based)
3. Use knob() annotations to guide hardware tiling and memory placement
4. Execute on Neuron hardware via DeviceKernel
5. Validate correctness against NumPy reference
6. Benchmark performance

The kernelgen backend generates MLIR linalg/tensor IR instead of HLO,
and supports the knob() API for hardware placement and tiling hints.

The kernel implements: output = SiLU(x @ weight)
where SiLU(z) = z * sigmoid(z). Every intermediate tensor is annotated
with knob() to guide the compiler's layout inference and tiling decisions.
"""

import time

import numpy as np

from nkipy.core.compile import trace
from nkipy.core.knob import knob
from nkipy.runtime import DeviceKernel, DeviceTensor

# Tile sizes — must divide tensor dimensions evenly.
# NISA hardware processes data in 128-element partitions.
matmul_tile = [128, 128]
matmul_reduction = [128]
elem_tile = [128, 128]


def feedforward(x, weight):
    """Linear projection with SiLU activation.

    Computes: output = SiLU(x @ weight)
    where SiLU(z) = z * sigmoid(z)

    Args:
        x: Input tensor [seq_len, hidden_size]
        weight: Projection weight [hidden_size, out_size]

    Returns:
        Output tensor [seq_len, out_size]
    """
    # Linear projection
    hidden = x @ weight
    knob(hidden, mem_space="SharedHbm", tile_size=matmul_tile,
         reduction_tile=matmul_reduction)

    # SiLU activation: z * sigmoid(z)
    neg_h = -hidden
    knob(neg_h, mem_space="Sbuf", tile_size=elem_tile)

    exp_neg = np.exp(neg_h)
    knob(exp_neg, mem_space="Sbuf", tile_size=elem_tile)

    one_plus = exp_neg + 1.0
    knob(one_plus, mem_space="Sbuf", tile_size=elem_tile)

    sigmoid = 1.0 / one_plus
    knob(sigmoid, mem_space="Sbuf", tile_size=elem_tile)

    result = hidden * sigmoid
    knob(result, mem_space="SharedHbm", tile_size=elem_tile)

    return result


def main():
    print("=" * 80)
    print("Feedforward Layer Example (KernelGen Backend)")
    print("=" * 80)

    seq_len = 256
    hidden_size = 256
    warmup_iterations = 5
    benchmark_iterations = 10

    print("\nConfiguration:")
    print(f"  Sequence length: {seq_len}")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Backend: kernelgen (MLIR)")
    print(f"  Data type: float32")

    print("\n[1/6] Creating test data...")
    np.random.seed(42)
    x = ((np.random.rand(seq_len, hidden_size) - 0.5) * 0.1).astype(np.float32)
    weight = ((np.random.rand(hidden_size, hidden_size) - 0.5) * 0.1).astype(
        np.float32
    )
    print(f"  Created x: {x.shape}, weight: {weight.shape}")

    print("\n[2/6] Compiling kernel with kernelgen backend...")
    compile_start = time.time()

    traced_kernel = trace(feedforward, backend="kernelgen")
    kernel = DeviceKernel.compile_and_load(
        traced_kernel,
        x,
        weight,
        name="feedforward",
        use_cached_if_exists=False,
    )

    compile_time = time.time() - compile_start
    print(f"  Kernel compiled in {compile_time:.2f} seconds")
    print(f"  Kernel name: {kernel.name}")

    print("\n[3/6] Creating device tensors...")
    device_x = DeviceTensor.from_numpy(x)
    device_weight = DeviceTensor.from_numpy(weight)
    output = np.zeros((seq_len, hidden_size), dtype=np.float32)
    device_output = DeviceTensor.from_numpy(output)
    print("  Created device tensors for inputs and output")

    print("\n[4/6] Executing kernel...")
    kernel(
        inputs={"in_tensor_0": device_x, "in_tensor_1": device_weight},
        outputs={"output": device_output},
    )
    result = device_output.numpy()
    print(f"  Output shape: {result.shape}, dtype: {result.dtype}")

    print("\n[5/6] Validating correctness...")
    reference = feedforward(x, weight)

    try:
        np.testing.assert_allclose(result, reference, rtol=5e-2, atol=5e-2)
        print("  Output matches NumPy reference within tolerance")

        rel_error = np.abs(result - reference) / (np.abs(reference) + 1e-8)
        print(f"  Max relative error: {np.max(rel_error):.6f}")
        print(f"  Mean relative error: {np.mean(rel_error):.6f}")
    except AssertionError as e:
        print(f"  Validation failed: {e}")
        return

    print("\n[6/6] Benchmarking performance...")
    stats = kernel.benchmark(
        inputs={"in_tensor_0": device_x, "in_tensor_1": device_weight},
        outputs={"output": device_output},
        warmup_iter=warmup_iterations,
        benchmark_iter=benchmark_iterations,
    )

    print("\n  Performance Results:")
    print("  " + "-" * 40)
    print(f"  Mean time:    {stats.mean_ms:.3f} ms")
    print(f"  Min time:     {stats.min_ms:.3f} ms")
    print(f"  Max time:     {stats.max_ms:.3f} ms")
    print(f"  Std dev:      {stats.std_dev_ms:.3f} ms")
    print("  " + "-" * 40)

    print(f"\n{'=' * 80}")
    print("Example completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
