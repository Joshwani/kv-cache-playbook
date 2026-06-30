# Paged vs Contiguous KV Cache Allocation

## Contiguous reservation

A simple serving runtime can reserve one contiguous memory region per request. The reservation may be sized for the request's maximum prompt plus generated length.

Benefits:

- simple addressing
- simple implementation
- friendly to kernels that assume contiguous K/V storage

Costs:

- unused reserved space while generation is still in progress
- external fragmentation when differently sized requests arrive and depart
- rejected requests even when total free memory is large but no single free segment is large enough

## Paged allocation

Paged KV allocation divides each request's cache into fixed-size blocks. A request owns a logical sequence of blocks, but the physical blocks do not have to be adjacent.

Benefits:

- less up-front reservation
- reduced external fragmentation
- better fit for continuous batching and variable sequence lengths
- natural unit for prefix sharing, eviction, and block-level accounting

Costs:

- page-table/block-table metadata
- possible slack in the final block
- kernels need an indirection path from logical token positions to physical blocks
- page size becomes a real tuning parameter

## What the simulator models

This project models the allocator-level tradeoff, not a GPU kernel implementation. It uses token slots as the capacity unit and compares:

```text
reserved-contiguous: allocate prompt + decode upfront as one segment
paged-N: allocate ceil(used_tokens / N) blocks on demand
```

Run:

```bash
kvplay simulate --memory-gib 24 --requests 128 --page-size 16 --seed 7
```

Then look at:

- accepted versus rejected requests
- peak allocated tokens
- peak waste tokens
- external fragmentation
- mean waste over the simulation
