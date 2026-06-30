"""KV Cache Playbook.

A practical toolkit for explaining, estimating, and simulating transformer
key/value cache behavior in LLM inference systems.
"""

from .cache_math import ModelSpec, estimate_kv_bytes, kv_bytes_per_token
from .simulator import run_comparison

__all__ = ["ModelSpec", "estimate_kv_bytes", "kv_bytes_per_token", "run_comparison"]
