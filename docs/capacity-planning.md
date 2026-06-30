# KV Cache Capacity Planning

## Core formula

```text
bytes_per_token = num_layers * 2 * num_kv_heads * head_dim * bytes_per_element
```

Where:

- `num_layers`: decoder layers storing K/V state
- `2`: one tensor for keys and one tensor for values
- `num_kv_heads`: key/value heads, not necessarily query heads
- `head_dim`: hidden size divided by attention heads
- `bytes_per_element`: usually 2 for fp16/bf16, 1 for int8/fp8-style caches, 0.5 for int4-style estimates

For a batch of active requests:

```text
total_kv_bytes = bytes_per_token * cached_tokens_per_request * active_requests
```

## Why `kv_heads` matters

Classic multi-head attention has one K/V head per query head. Grouped-query attention and multi-query attention share K/V heads across query-head groups, reducing KV-cache memory without reducing the number of query heads by the same amount.

That means two models with the same hidden size and layer count can have very different KV memory footprints.

## Capacity is not just the formula

The formula is a lower-bound planning tool. Production deployments also need headroom for:

- model weights
- temporary tensors
- activation buffers
- CUDA/HIP graphs
- compiler/runtime metadata
- allocator alignment
- fragmentation
- speculative decoding buffers
- prefix-cache metadata
- tensor-parallel and pipeline-parallel layout choices

Use `--utilization` in this project to reserve rough headroom:

```bash
kvplay simulate --model gqa-8b-like --memory-gib 24 --utilization 0.85
```

## Useful interview/design-review questions

1. Are we measuring prompt tokens, generated tokens, or both?
2. Does the runtime allocate cache statically or grow it dynamically?
3. Is the cache contiguous per request or paged into blocks?
4. What happens if an active request needs to grow but there are no blocks left?
5. Can the scheduler preempt, evict, spill to CPU, or reject?
6. How do long prompts interact with short latency-sensitive requests?
7. How does GQA/MQA change the capacity model?
8. Does the cache representation work with compiled graphs?
