# Known Limits

This project is intentionally small and educational.

It does not implement:

- production GPU kernels
- a complete transformer model
- tokenizer integration
- real prefix caching
- distributed KV cache transfer
- CPU/GPU cache offload
- beam-search cache branching
- speculative decoding cache reconciliation
- sliding-window attention kernels
- a Triton/vLLM-compatible serving engine

The simulator is useful for reasoning about memory policy, not for predicting exact tokens per second on a specific GPU or XPU. For production capacity planning, replace the bundled `*-like` model profiles with exact model metadata and validate against runtime traces.
