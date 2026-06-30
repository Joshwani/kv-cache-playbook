# KV Cache Design Review Checklist

Use this checklist when reviewing a serving-runtime design, accelerator backend, or virtualization layer that needs to support LLM inference.

## Correctness

- Does cached decode produce the same logits as full-prefix recompute for deterministic settings?
- Are cache positions correct when prompts are chunked?
- Are attention masks correct when using left padding, sliding windows, or packed sequences?
- Are cache tensors invalidated correctly when requests are cancelled or preempted?
- Does the implementation handle batch reordering?

## Memory

- What is the exact KV-cache shape per layer?
- Are query heads and KV heads modeled separately?
- Is the dtype of the cache independent from the dtype of model weights?
- Is there explicit headroom for framework and vendor-runtime overhead?
- Can the allocator explain rejections with actionable metrics?

## Scheduling

- What happens when a request arrives and there is insufficient KV memory?
- What happens when an active request needs one more block and none are available?
- Is there preemption? If so, what state must be recomputed later?
- Are long prompts isolated from latency-sensitive short requests?
- Does the scheduler distinguish prefill pressure from decode pressure?

## Compiler/runtime integration

- Does the cache layout require dynamic shapes?
- Is there a static-cache mode for graph capture or compilation?
- Does the backend support the indexing/scatter operations needed by the cache update path?
- Can the runtime expose debug counters for allocated blocks, used tokens, and fragmentation?

## Observability

- Active requests
- Cached tokens
- Allocated token slots
- Free blocks
- Largest contiguous free segment, if applicable
- Cache hit rate for prefix caching, if implemented
- Eviction/preemption count
- Decode-time allocation failures
