"""Memory math for transformer KV caches.

The core formula is intentionally small enough to explain on a whiteboard:

    bytes_per_token = layers * 2 * kv_heads * head_dim * bytes_per_element

The factor of 2 is for the key tensor and the value tensor.  In models with
multi-query attention or grouped-query attention, ``kv_heads`` can be much
smaller than ``attention_heads``, which is why this module models them
separately.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import floor

DTYPE_BYTES: dict[str, float] = {
    "fp32": 4.0,
    "float32": 4.0,
    "bf16": 2.0,
    "bfloat16": 2.0,
    "fp16": 2.0,
    "float16": 2.0,
    "int8": 1.0,
    "fp8": 1.0,
    "int4": 0.5,
}


@dataclass(frozen=True)
class ModelSpec:
    """A model shape relevant to KV-cache memory.

    These bundled presets are deliberately "-like" profiles rather than claims
    about one exact checkpoint. They are meant for capacity planning exercises
    and interviews where the important thing is to understand the scaling law.
    Replace them with exact vendor/model values before making production
    capacity decisions.
    """

    name: str
    layers: int
    hidden_size: int
    attention_heads: int
    kv_heads: int
    default_context: int
    description: str = ""

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.attention_heads != 0:
            msg = "hidden_size must be divisible by attention_heads"
            raise ValueError(msg)
        return self.hidden_size // self.attention_heads

    @property
    def uses_gqa_or_mqa(self) -> bool:
        return self.kv_heads < self.attention_heads


MODEL_PRESETS: dict[str, ModelSpec] = {
    "mha-7b-like": ModelSpec(
        name="mha-7b-like",
        layers=32,
        hidden_size=4096,
        attention_heads=32,
        kv_heads=32,
        default_context=4096,
        description="7B-class decoder using full multi-head attention KV state.",
    ),
    "gqa-8b-like": ModelSpec(
        name="gqa-8b-like",
        layers=32,
        hidden_size=4096,
        attention_heads=32,
        kv_heads=8,
        default_context=8192,
        description="8B-class decoder using grouped-query attention to reduce KV memory.",
    ),
    "gqa-70b-like": ModelSpec(
        name="gqa-70b-like",
        layers=80,
        hidden_size=8192,
        attention_heads=64,
        kv_heads=8,
        default_context=8192,
        description="70B-class decoder shape using grouped-query attention.",
    ),
    "tiny-teaching": ModelSpec(
        name="tiny-teaching",
        layers=2,
        hidden_size=32,
        attention_heads=4,
        kv_heads=4,
        default_context=128,
        description="Tiny shape used in docs and tests.",
    ),
}


def get_model_spec(name: str) -> ModelSpec:
    """Return a bundled model preset by name."""

    try:
        return MODEL_PRESETS[name]
    except KeyError as exc:
        valid = ", ".join(sorted(MODEL_PRESETS))
        msg = f"unknown model preset {name!r}. Valid presets: {valid}"
        raise ValueError(msg) from exc


def dtype_nbytes(dtype: str) -> float:
    """Return bytes per element for a dtype label."""

    key = dtype.lower()
    try:
        return DTYPE_BYTES[key]
    except KeyError as exc:
        valid = ", ".join(sorted(DTYPE_BYTES))
        msg = f"unsupported dtype {dtype!r}. Valid dtypes: {valid}"
        raise ValueError(msg) from exc


def kv_elements_per_token(spec: ModelSpec) -> int:
    """Number of scalar KV-cache elements stored for one token."""

    return spec.layers * 2 * spec.kv_heads * spec.head_dim


def kv_bytes_per_token(spec: ModelSpec, dtype: str = "fp16") -> float:
    """Bytes of KV cache required by one token for one sequence."""

    return kv_elements_per_token(spec) * dtype_nbytes(dtype)


def estimate_kv_bytes(
    spec: ModelSpec,
    sequence_length: int,
    concurrency: int = 1,
    dtype: str = "fp16",
) -> float:
    """Estimate KV-cache bytes for active sequences.

    Args:
        spec: Model shape.
        sequence_length: Total cached tokens per request, including prompt and
            generated tokens.
        concurrency: Number of active requests.
        dtype: Element type for K and V tensors.

    Returns:
        Estimated cache bytes. Allocator overhead, padding, framework metadata,
        tensor alignment, and distributed-runtime effects are intentionally not
        included.
    """

    if sequence_length < 0:
        raise ValueError("sequence_length must be non-negative")
    if concurrency < 0:
        raise ValueError("concurrency must be non-negative")
    return kv_bytes_per_token(spec, dtype=dtype) * sequence_length * concurrency


def max_tokens_for_memory(
    spec: ModelSpec,
    memory_gib: float,
    dtype: str = "fp16",
    utilization: float = 0.9,
) -> int:
    """Return the number of token slots that fit into a KV memory budget.

    ``utilization`` reserves headroom for framework overhead, fragmentation,
    temporary tensors, CUDA graphs, and model weights.  It is not a substitute
    for production profiling, but it keeps examples from assuming 100% usable
    memory.
    """

    if memory_gib <= 0:
        raise ValueError("memory_gib must be positive")
    if not 0 < utilization <= 1:
        raise ValueError("utilization must be in (0, 1]")
    bytes_budget = memory_gib * (1024**3) * utilization
    return floor(bytes_budget / kv_bytes_per_token(spec, dtype=dtype))


def human_bytes(num_bytes: float) -> str:
    """Human-readable byte string."""

    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    value = float(num_bytes)
    for unit in units:
        if abs(value) < 1024.0 or unit == units[-1]:
            if unit == "B":
                return f"{value:.0f} {unit}"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    raise AssertionError("unreachable")


def estimate_rows(
    spec: ModelSpec,
    sequence_lengths: list[int],
    concurrencies: list[int],
    dtype: str = "fp16",
) -> list[dict[str, str]]:
    """Build a small table of KV-cache estimates."""

    rows: list[dict[str, str]] = []
    for seq_len in sequence_lengths:
        for concurrency in concurrencies:
            total = estimate_kv_bytes(
                spec,
                sequence_length=seq_len,
                concurrency=concurrency,
                dtype=dtype,
            )
            rows.append(
                {
                    "model": spec.name,
                    "dtype": dtype,
                    "sequence_length": str(seq_len),
                    "concurrency": str(concurrency),
                    "kv_per_token": human_bytes(kv_bytes_per_token(spec, dtype=dtype)),
                    "total_kv": human_bytes(total),
                }
            )
    return rows
