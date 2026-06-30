"""A tiny NumPy attention implementation that makes KV caching concrete.

This module is deliberately not a high-performance transformer. It is a
teaching artifact that shows which tensors can be reused during autoregressive
inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from time import perf_counter
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class DecodeMetrics:
    """Simple operation counters for a decode pass."""

    tokens: int
    heads: int
    head_dim: int
    kv_projection_rows: int
    attention_score_pairs: int
    elapsed_seconds: float

    @property
    def projection_reuse_factor(self) -> float:
        """How many fewer K/V projection rows a cached decode performs."""

        if self.kv_projection_rows == 0:
            return 0.0
        cached_rows = self.tokens
        return self.kv_projection_rows / cached_rows


@dataclass(frozen=True)
class DecodeResult:
    outputs: FloatArray
    metrics: DecodeMetrics


@dataclass(frozen=True)
class TinyWeights:
    """Projection tensors for a one-layer, decoder-only attention toy."""

    wq: FloatArray  # [d_model, heads, head_dim]
    wk: FloatArray  # [d_model, heads, head_dim]
    wv: FloatArray  # [d_model, heads, head_dim]
    wo: FloatArray  # [heads, head_dim, d_model]

    @property
    def heads(self) -> int:
        return int(self.wq.shape[1])

    @property
    def head_dim(self) -> int:
        return int(self.wq.shape[2])

    @property
    def d_model(self) -> int:
        return int(self.wq.shape[0])


def make_toy_inputs(
    tokens: int = 12,
    heads: int = 2,
    head_dim: int = 8,
    seed: int = 0,
) -> tuple[FloatArray, TinyWeights]:
    """Create deterministic toy token embeddings and projection weights."""

    if tokens <= 0:
        raise ValueError("tokens must be positive")
    if heads <= 0:
        raise ValueError("heads must be positive")
    if head_dim <= 0:
        raise ValueError("head_dim must be positive")

    rng = np.random.default_rng(seed)
    d_model = heads * head_dim
    x = rng.normal(size=(tokens, d_model)).astype(np.float64) / sqrt(d_model)
    weights = TinyWeights(
        wq=(rng.normal(size=(d_model, heads, head_dim)) / sqrt(d_model)).astype(np.float64),
        wk=(rng.normal(size=(d_model, heads, head_dim)) / sqrt(d_model)).astype(np.float64),
        wv=(rng.normal(size=(d_model, heads, head_dim)) / sqrt(d_model)).astype(np.float64),
        wo=(rng.normal(size=(heads, head_dim, d_model)) / sqrt(d_model)).astype(np.float64),
    )
    return x, weights


def stable_softmax(logits: FloatArray, axis: int = -1) -> FloatArray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    result: FloatArray = exp / np.sum(exp, axis=axis, keepdims=True)
    return result


def project(x: FloatArray, weight: FloatArray) -> FloatArray:
    """Project token embeddings to per-head Q/K/V tensors."""

    return cast(FloatArray, np.einsum("td,dhm->thm", x, weight, optimize=True))


def attend_last_token(q_t: FloatArray, keys: FloatArray, values: FloatArray) -> FloatArray:
    """Apply causal attention for one query token against cached prefix K/V.

    Args:
        q_t: Query for the current token, shape ``[heads, head_dim]``.
        keys: Cached keys for all visible tokens, shape ``[seq, heads, head_dim]``.
        values: Cached values for all visible tokens, shape ``[seq, heads, head_dim]``.

    Returns:
        Per-head attention output for the current token, shape
        ``[heads, head_dim]``.
    """

    if keys.shape != values.shape:
        raise ValueError("keys and values must have the same shape")
    if keys.ndim != 3 or q_t.ndim != 2:
        raise ValueError("expected q_t [heads, head_dim] and keys/values [seq, heads, head_dim]")
    scale: Final[float] = 1.0 / sqrt(q_t.shape[-1])
    scores = np.einsum("hd,shd->hs", q_t, keys, optimize=True) * scale
    probs = stable_softmax(scores, axis=-1)
    return cast(FloatArray, np.einsum("hs,shd->hd", probs, values, optimize=True))


def full_recompute_decode(x: FloatArray, weights: TinyWeights) -> DecodeResult:
    """Decode by recomputing K/V for the full visible prefix each step.

    This mirrors the naive mental model: for token ``t``, run Q/K/V projections
    over tokens ``0..t`` and attend the last query to the full prefix.
    """

    start = perf_counter()
    outputs: list[FloatArray] = []
    kv_projection_rows = 0
    attention_pairs = 0

    for end in range(1, x.shape[0] + 1):
        prefix = x[:end]
        q = project(prefix, weights.wq)
        k = project(prefix, weights.wk)
        v = project(prefix, weights.wv)
        kv_projection_rows += end
        attention_pairs += end * weights.heads
        y_heads = attend_last_token(q[-1], k, v)
        y = np.einsum("hm,hmd->d", y_heads, weights.wo, optimize=True)
        outputs.append(y)

    elapsed = perf_counter() - start
    return DecodeResult(
        outputs=cast(FloatArray, np.stack(outputs)),
        metrics=DecodeMetrics(
            tokens=x.shape[0],
            heads=weights.heads,
            head_dim=weights.head_dim,
            kv_projection_rows=kv_projection_rows,
            attention_score_pairs=attention_pairs,
            elapsed_seconds=elapsed,
        ),
    )


def cached_decode(x: FloatArray, weights: TinyWeights) -> DecodeResult:
    """Decode by appending one new K/V row to the cache at each step."""

    start = perf_counter()
    outputs: list[FloatArray] = []
    keys: list[FloatArray] = []
    values: list[FloatArray] = []
    kv_projection_rows = 0
    attention_pairs = 0

    for token_idx in range(x.shape[0]):
        token = x[token_idx : token_idx + 1]
        q = project(token, weights.wq)[0]
        k = project(token, weights.wk)[0]
        v = project(token, weights.wv)[0]
        keys.append(k)
        values.append(v)
        kv_projection_rows += 1
        key_tensor = np.stack(keys)
        value_tensor = np.stack(values)
        attention_pairs += key_tensor.shape[0] * weights.heads
        y_heads = attend_last_token(q, key_tensor, value_tensor)
        y = np.einsum("hm,hmd->d", y_heads, weights.wo, optimize=True)
        outputs.append(y)

    elapsed = perf_counter() - start
    return DecodeResult(
        outputs=cast(FloatArray, np.stack(outputs)),
        metrics=DecodeMetrics(
            tokens=x.shape[0],
            heads=weights.heads,
            head_dim=weights.head_dim,
            kv_projection_rows=kv_projection_rows,
            attention_score_pairs=attention_pairs,
            elapsed_seconds=elapsed,
        ),
    )


def compare_cached_vs_full(
    tokens: int = 12,
    heads: int = 2,
    head_dim: int = 8,
    seed: int = 0,
) -> dict[str, float | int]:
    """Run both decoders and return a compact comparison."""

    x, weights = make_toy_inputs(tokens=tokens, heads=heads, head_dim=head_dim, seed=seed)
    full = full_recompute_decode(x, weights)
    cached = cached_decode(x, weights)
    max_abs_diff = float(np.max(np.abs(full.outputs - cached.outputs)))
    return {
        "tokens": tokens,
        "heads": heads,
        "head_dim": head_dim,
        "max_abs_diff": max_abs_diff,
        "full_kv_projection_rows": full.metrics.kv_projection_rows,
        "cached_kv_projection_rows": cached.metrics.kv_projection_rows,
        "kv_projection_reduction": full.metrics.kv_projection_rows
        / cached.metrics.kv_projection_rows,
        "full_attention_pairs": full.metrics.attention_score_pairs,
        "cached_attention_pairs": cached.metrics.attention_score_pairs,
        "full_elapsed_ms": full.metrics.elapsed_seconds * 1000,
        "cached_elapsed_ms": cached.metrics.elapsed_seconds * 1000,
    }
