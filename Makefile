.PHONY: install test lint typecheck demo report

install:
	python -m pip install -U pip
	python -m pip install -e ".[dev]"

test:
	PYTHONPATH=src pytest

lint:
	ruff check src tests

typecheck:
	mypy src

demo:
	kvplay teach --tokens 12 --heads 2 --head-dim 8
	kvplay estimate --model gqa-8b-like --sequence-length 8192 --concurrency 32 --dtype fp16
	kvplay simulate --model gqa-8b-like --memory-gib 24 --requests 128 --arrival-spread 64 --seed 7

report:
	mkdir -p reports
	kvplay report --out reports/kv-cache-report.md --model gqa-8b-like --memory-gib 24 --requests 128 --arrival-spread 64 --seed 7
