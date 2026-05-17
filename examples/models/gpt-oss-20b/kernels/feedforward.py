import numpy as np


def silu_kernel_(x, limit: float = 0.0):
    """SiLU (Swish) activation with optional clamping (GPT-OSS swiglu_limit)."""
    result = x * (1 / (1 + np.exp(-x)))
    if limit > 0:
        result = np.clip(result, -limit, limit)
    return result


def feedforward_kernel(
    x, gate_up_weight, down_weight, swiglu_limit: float = 0.0,
    gate_up_bias=None, down_bias=None,
):
    """Feed-forward network kernel with clamped SiLU activation and gating."""
    mm_gup = np.matmul(x, gate_up_weight)
    if gate_up_bias is not None:
        mm_gup = mm_gup + gate_up_bias

    xg, x_V = np.split(mm_gup, 2, axis=-1)

    swish = silu_kernel_(xg, limit=swiglu_limit)

    x0 = swish * x_V
    result = x0 @ down_weight
    if down_bias is not None:
        result = result + down_bias
    return result
