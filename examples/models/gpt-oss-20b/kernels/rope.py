import numpy as np


def _yarn_find_correction_dim(num_rotations, dim, base, max_position_embeddings):
    return (dim * np.log(max_position_embeddings / (num_rotations * 2 * np.pi))) / (
        2 * np.log(base)
    )


def _yarn_find_correction_range(
    beta_fast, beta_slow, dim, base, max_position_embeddings
):
    low = np.floor(
        _yarn_find_correction_dim(beta_fast, dim, base, max_position_embeddings)
    )
    high = np.ceil(
        _yarn_find_correction_dim(beta_slow, dim, base, max_position_embeddings)
    )
    low = max(low, 0)
    high = min(high, dim - 1)
    return int(low), int(high)


def _yarn_linear_ramp_mask(low, high, dim):
    if low == high:
        high += 0.001
    linear_func = (np.arange(dim, dtype=np.float32) - low) / (high - low)
    return np.clip(linear_func, 0, 1)


def compute_cos_sin_cache(
    head_dim: int,
    max_seq_len: int,
    base: float = 150000.0,
    factor: float = 32.0,
    original_max_position_embeddings: int = 4096,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
    dtype=np.float32,
):
    """Compute cosine and sine cache for YaRN-scaled RoPE.

    Comptime: This function uses only numpy operations on constant arguments.
    When compiled for Trainium, these computations execute at compile time and
    the resulting arrays are baked into the HLO graph as constants.
    """
    dim = head_dim
    freq_extra = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    freq_inter = 1.0 / (
        factor * base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    )

    low, high = _yarn_find_correction_range(
        beta_fast, beta_slow, dim, base, original_max_position_embeddings
    )
    inv_freq_mask = 1.0 - _yarn_linear_ramp_mask(low, high, dim // 2).astype(
        np.float64
    )

    inv_freq = freq_inter * (1 - inv_freq_mask) + freq_extra * inv_freq_mask

    t = np.arange(max_seq_len, dtype=np.float64)
    freqs = np.outer(t, inv_freq).astype(np.float32)

    return np.cos(freqs).astype(dtype), np.sin(freqs).astype(dtype)


def apply_rotary_emb_kernel(xq, xk, freqs_cos, freqs_sin):
    """Apply rotary position embedding to query and key tensors."""
    freqs_cos = np.expand_dims(freqs_cos, axis=(0, 2))
    freqs_sin = np.expand_dims(freqs_sin, axis=(0, 2))

    half_h = xq.shape[-1] // 2
    xq0 = xq[:, :, :, :half_h]
    xq1 = xq[:, :, :, half_h:]

    xk0 = xk[:, :, :, :half_h]
    xk1 = xk[:, :, :, half_h:]

    xq_out_0 = xq0 * freqs_cos - xq1 * freqs_sin
    xq_out_1 = xq0 * freqs_sin + xq1 * freqs_cos

    xk_out_0 = xk0 * freqs_cos - xk1 * freqs_sin
    xk_out_1 = xk0 * freqs_sin + xk1 * freqs_cos

    xq_out = np.concatenate([xq_out_0, xq_out_1], axis=-1)
    xk_out = np.concatenate([xk_out_0, xk_out_1], axis=-1)

    return xq_out, xk_out
