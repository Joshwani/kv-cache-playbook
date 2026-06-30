# 30-Minute KV Cache Onboarding Workshop

This is a lightweight facilitation guide for onboarding backend, virtualization, or platform engineers who do not yet know transformer internals.

## Goal

By the end, participants should be able to explain:

1. what the K and V tensors represent,
2. why autoregressive decode benefits from caching them,
3. why the cache creates a memory-capacity problem,
4. why paged/block allocation helps serving systems,
5. which metrics they would ask for in production.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Part 1: Mechanics, 7 minutes

Run:

```bash
kvplay teach --tokens 12 --heads 2 --head-dim 8
```

Ask:

- Why is `max_abs_diff` near zero?
- Why do `full_attention_pairs` and `cached_attention_pairs` match?
- Which work did caching remove?

Expected conclusion: KV caching avoids repeated K/V projection for past tokens. It does not avoid reading the visible prefix during attention.

## Part 2: Memory math, 7 minutes

Run:

```bash
kvplay estimate --model mha-7b-like --sequence-length 8192 --concurrency 32 --dtype fp16
kvplay estimate --model gqa-8b-like --sequence-length 8192 --concurrency 32 --dtype fp16
```

Ask:

- Why does changing `kv_heads` matter so much?
- How many active long-context users fit into a fixed memory budget?
- Which memory costs are missing from the formula?

Expected conclusion: `kv_heads`, context length, concurrency, and cache dtype dominate KV-cache capacity.

## Part 3: Allocation policy, 10 minutes

Run:

```bash
kvplay simulate --model gqa-8b-like --memory-gib 24 --requests 128 --arrival-spread 64 --seed 7
```

Ask:

- Why does the contiguous allocator reject more requests?
- Why can there be free memory and still a contiguous allocation failure?
- What should happen if a paged request cannot grow during decode?

Expected conclusion: paged allocation reduces up-front reservation and external fragmentation, but the scheduler still needs a policy for memory pressure.

## Part 4: Design-review close, 6 minutes

Open `docs/design-review-checklist.md` and ask each participant to choose the three questions they would add to a production readiness review.
