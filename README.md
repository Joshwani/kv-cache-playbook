# KV Cache Playbook

[![CI](https://github.com/Joshwani/kv-cache-playbook/actions/workflows/ci.yml/badge.svg)](https://github.com/Joshwani/kv-cache-playbook/actions/workflows/ci.yml)
[![Pages](https://github.com/Joshwani/kv-cache-playbook/actions/workflows/pages.yml/badge.svg)](https://github.com/Joshwani/kv-cache-playbook/actions/workflows/pages.yml)

[![Try it in your browser - no install](https://img.shields.io/badge/Try%20it%20in%20your%20browser-no%20install-58a6ff?style=for-the-badge&logo=python&logoColor=white)](https://Joshwani.github.io/kv-cache-playbook/)

A practical Python project for explaining, estimating, and simulating transformer **key/value (KV) cache** behavior in LLM inference systems.

This repo is intentionally narrower than a full inference server. It solves a real engineering need: helping teams reason about why KV caching speeds up autoregressive decoding, why it consumes so much memory, and why paged/block allocation became an important design pattern in high-throughput LLM serving.

## The core idea in one animation

![KV cache: reuse vs. recompute](web/kv-cache-flow.gif)

A token flows through the block (embed -> Q/K/V -> attention -> next token). With a **cached** decode, only the new token's K/V is projected and the past is read from the cache; with **full recompute**, every prior K/V is rebuilt each step. Both produce identical outputs - full recompute just does `1 + 2 + ... + t` projection work instead of `t`. You can step through this yourself, interactively, in the playground below.

## Run in your browser (no install)

The fastest way to build intuition: open the **[live playground](https://Joshwani.github.io/kv-cache-playbook/)**. It runs this project's *actual* Python in your browser via [Pyodide](https://pyodide.org) - no install, no server, nothing to set up.

[![Animated preview of the KV Cache Playbook browser playground](web/demo.svg)](https://Joshwani.github.io/kv-cache-playbook/)

- **Decode flow animation** - step token by token through the model and watch the KV cache grow, toggling cached vs full recompute to see reused vs wasted work light up.
- **KV memory estimator** - move sliders for context length, concurrency, dtype, and memory budget, and watch capacity change in real time. See how grouped-query attention shrinks the cache.
- **Teach demo** - run the cached-vs-full attention comparison and watch the projection-work savings (while the outputs stay identical).

Prefer the command line, or want the paged-allocation simulator? Keep reading.

## What this project demonstrates

| Engineering question | What the repo provides |
|---|---|
| What is KV cache, exactly? | A tiny NumPy decoder that compares full recompute vs cached decode and verifies identical outputs. |
| What work does KV caching remove? | Operation counters showing repeated K/V projection rows avoided during token-by-token generation. |
| Why can KV cache dominate serving memory? | A model-shape calculator using the core `layers * 2 * kv_heads * head_dim * bytes` formula. |
| Why does grouped-query attention matter? | Presets where `kv_heads < attention_heads`, making KV memory visibly smaller. |
| Why do serving engines use paged KV blocks? | A discrete-event simulator comparing contiguous reservation vs paged on-demand allocation. |
| How would I explain this in a design review? | Markdown docs, generated reports, interpretation prompts, and checklist-style review questions. |

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"

kvplay teach --tokens 12 --heads 2 --head-dim 8
kvplay estimate --model gqa-8b-like --sequence-length 8192 --concurrency 32 --dtype fp16
kvplay simulate --model gqa-8b-like --memory-gib 24 --requests 128 --arrival-spread 64 --seed 7
kvplay report --out reports/kv-cache-report.md --model gqa-8b-like --memory-gib 24 --seed 7
```

## Example: teaching demo

```bash
kvplay teach --tokens 12 --heads 2 --head-dim 8
```

The full path recomputes K/V projections for every prefix. The cached path appends one new K/V row per token.

For 12 tokens:

- full recompute processes `1 + 2 + ... + 12 = 78` K/V projection rows
- cached decode processes `12` K/V projection rows
- both produce the same attention outputs up to floating-point noise

That is the main intuition: **KV caching reuses the past keys and values, but the current query still attends over the visible prefix.**

## Example: memory estimate

```bash
kvplay estimate --model gqa-8b-like --sequence-length 8192 --concurrency 32 --dtype fp16
```

Core formula:

```text
bytes_per_token = num_layers * 2 * num_kv_heads * head_dim * bytes_per_element
```

The `2` is for key and value tensors. `num_kv_heads` is modeled separately from `num_attention_heads` because grouped-query and multi-query attention reduce KV cache size.

## Example: paged allocation simulation

```bash
kvplay simulate \
  --model gqa-8b-like \
  --memory-gib 24 \
  --requests 128 \
  --min-prompt 128 \
  --max-prompt 4096 \
  --min-decode 64 \
  --max-decode 512 \
  --arrival-spread 64 \
  --page-size 16 \
  --seed 7
```

The simulator runs the same workload through two simplified allocators:

1. `reserved-contiguous`: reserves one contiguous KV region for each request's full prompt + decode length.
2. `paged-16`: allocates fixed-size KV blocks on demand. Blocks do not have to be physically contiguous.

This makes it easy to discuss internal fragmentation, external fragmentation, headroom, rejection behavior, and scheduler policy.

## Project layout

```text
src/kv_cache_playbook/
  attention.py      # tiny full-recompute vs cached attention implementation
  cache_math.py     # KV memory formulas and model-shape presets
  simulator.py      # contiguous vs paged allocation simulator
  report.py         # Markdown report generator
  cli.py            # kvplay command-line interface

docs/
  kv-cache-for-engineers.md
  capacity-planning.md
  paged-vs-contiguous.md
  design-review-checklist.md
  onboarding-workshop.md
  known-limits.md

tests/
  test_attention.py
  test_cache_math.py
  test_simulator.py

web/                # in-browser playground (GitHub Pages + Pyodide)
  index.html
  app.js            # estimator + teach demo (Pyodide)
  anim.js           # interactive decode-flow animation
  styles.css
  demo.svg
  kv-cache-flow.gif # rendered manim explainer (README hero)

scripts/
  manim_kv_cache.py # manim scene that renders kv-cache-flow.gif
```

## Regenerating the animation

The README hero is rendered from [scripts/manim_kv_cache.py](scripts/manim_kv_cache.py) with [manim](https://www.manim.community/). It needs `ffmpeg` (and cairo/pango); no LaTeX is required because the scene uses Pango text.

```bash
python -m pip install -e ".[anim]"
manim -qm scripts/manim_kv_cache.py KVCacheFlow          # renders an MP4
ffmpeg -i media/videos/manim_kv_cache/720p30/KVCacheFlow.mp4 \
  -vf "fps=12,scale=900:-1:flags=lanczos,palettegen=stats_mode=diff" /tmp/pal.png
ffmpeg -i media/videos/manim_kv_cache/720p30/KVCacheFlow.mp4 -i /tmp/pal.png \
  -lavfi "fps=12,scale=900:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3" \
  web/kv-cache-flow.gif
```

The two-pass ffmpeg palette step keeps the committed GIF small (manim's native GIF export is hundreds of MB).

## Why this is useful in real teams

KV cache bugs and capacity mistakes often appear as production symptoms: unexpected out-of-memory errors, low concurrency, poor throughput under long prompts, mysterious fragmentation, or confusing tradeoffs between static and dynamic caches. A compact project like this gives engineers a shared vocabulary and reproducible experiments before they dive into framework-specific internals.

It does **not** claim to be a production inference server, a replacement for vLLM/Triton/Hugging Face Transformers, or a GPU kernel implementation.

## References

- Hugging Face Transformers KV cache docs: https://huggingface.co/docs/transformers/en/kv_cache
- Hugging Face Transformers cache explanation: https://huggingface.co/docs/transformers/cache_explanation
- vLLM PagedAttention design docs: https://docs.vllm.ai/en/latest/design/paged_attention/
- vLLM PagedAttention blog: https://vllm.ai/blog/2023-06-20-vllm
- PagedAttention paper: https://arxiv.org/abs/2309.06180
- PyTorch scaled dot-product attention docs: https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html
