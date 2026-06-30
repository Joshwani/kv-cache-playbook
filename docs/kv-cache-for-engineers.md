# KV Cache for Engineers Who Are New to Transformers

## The one-sentence version

During autoregressive generation, a decoder-only transformer predicts one token at a time. KV caching saves the previously computed **keys** and **values** for each layer so the model does not recompute them for the entire prefix on every new token.

## What is cached?

In self-attention, each token embedding is projected into three tensors:

```text
Q = query: "what is this token looking for?"
K = key:   "what information does this token expose for lookup?"
V = value: "what information is returned if this token is attended to?"
```

For the current token, the model still needs a fresh query. For the previous tokens, their keys and values are already known. The cache stores those previous K/V tensors layer by layer.

## Autoregressive decode without cache

For token `t`, the naive path recomputes attention inputs for the whole visible prefix:

```text
step 1: project tokens [1]
step 2: project tokens [1, 2]
step 3: project tokens [1, 2, 3]
...
step T: project tokens [1, 2, ..., T]
```

That repeats the same K/V work many times.

## Autoregressive decode with cache

With a KV cache:

```text
step 1: compute K/V for token 1, append to cache
step 2: compute K/V for token 2, append to cache, attend over cached [1, 2]
step 3: compute K/V for token 3, append to cache, attend over cached [1, 2, 3]
...
```

The attention result is the same as the full recompute path. The difference is that old keys and values are reused instead of recomputed.

## What KV caching does not eliminate

KV caching does not make attention constant time. The current token still attends over its visible context, so the amount of K/V memory read generally grows with sequence length. This is why long-context inference can still become expensive even when caching is enabled.

## Why engineers should care

KV cache design affects:

- maximum concurrent requests
- time-to-first-token versus decode throughput
- memory fragmentation
- batching policy
- preemption and eviction behavior
- compatibility with static graph compilation
- whether long prompts crowd out short interactive requests

Run this repo's teaching demo:

```bash
kvplay teach --tokens 12 --heads 2 --head-dim 8
```

The most important line is the output difference between full recompute and cached decode. It should be near zero.
