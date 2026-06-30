from kv_cache_playbook.cache_math import (
    ModelSpec,
    estimate_kv_bytes,
    human_bytes,
    kv_bytes_per_token,
    max_tokens_for_memory,
)


def test_kv_bytes_per_token_for_tiny_model() -> None:
    spec = ModelSpec(
        name="test",
        layers=2,
        hidden_size=32,
        attention_heads=4,
        kv_heads=4,
        default_context=128,
    )
    # layers * K/V * kv_heads * head_dim * fp16 bytes = 2 * 2 * 4 * 8 * 2
    assert kv_bytes_per_token(spec, dtype="fp16") == 256


def test_estimate_scales_with_sequence_and_concurrency() -> None:
    spec = ModelSpec(
        name="test",
        layers=1,
        hidden_size=8,
        attention_heads=2,
        kv_heads=2,
        default_context=16,
    )
    one = estimate_kv_bytes(spec, sequence_length=10, concurrency=1, dtype="fp16")
    many = estimate_kv_bytes(spec, sequence_length=10, concurrency=4, dtype="fp16")
    assert many == 4 * one


def test_gqa_reduces_kv_bytes() -> None:
    mha = ModelSpec(
        "mha", layers=2, hidden_size=32, attention_heads=4, kv_heads=4, default_context=128
    )
    gqa = ModelSpec(
        "gqa", layers=2, hidden_size=32, attention_heads=4, kv_heads=1, default_context=128
    )
    assert kv_bytes_per_token(gqa) == kv_bytes_per_token(mha) / 4


def test_max_tokens_for_memory_has_headroom() -> None:
    spec = ModelSpec(
        "tiny", layers=2, hidden_size=32, attention_heads=4, kv_heads=4, default_context=128
    )
    full = max_tokens_for_memory(spec, memory_gib=0.001, utilization=1.0)
    headroom = max_tokens_for_memory(spec, memory_gib=0.001, utilization=0.5)
    assert 0 < headroom < full


def test_human_bytes() -> None:
    assert human_bytes(1024) == "1.00 KiB"
