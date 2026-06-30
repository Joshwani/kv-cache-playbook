#!/usr/bin/env bash
set -euo pipefail

kvplay models --verbose
kvplay teach --tokens 12 --heads 2 --head-dim 8
kvplay estimate --model gqa-8b-like --sequence-length 8192 --concurrency 32 --dtype fp16
kvplay simulate --model gqa-8b-like --memory-gib 24 --requests 128 --arrival-spread 64 --seed 7
kvplay report --out reports/kv-cache-report.md --model gqa-8b-like --memory-gib 24 --requests 128 --arrival-spread 64 --seed 7
