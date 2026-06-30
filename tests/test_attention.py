import numpy as np

from kv_cache_playbook.attention import (
    cached_decode,
    compare_cached_vs_full,
    full_recompute_decode,
    make_toy_inputs,
)


def test_cached_decode_matches_full_recompute() -> None:
    x, weights = make_toy_inputs(tokens=16, heads=2, head_dim=8, seed=123)
    full = full_recompute_decode(x, weights)
    cached = cached_decode(x, weights)
    np.testing.assert_allclose(full.outputs, cached.outputs, rtol=1e-10, atol=1e-10)


def test_cached_decode_projects_one_kv_row_per_token() -> None:
    result = compare_cached_vs_full(tokens=10, heads=2, head_dim=8, seed=0)
    assert result["full_kv_projection_rows"] == 55
    assert result["cached_kv_projection_rows"] == 10
    assert result["kv_projection_reduction"] == 5.5
    assert result["max_abs_diff"] < 1e-10
