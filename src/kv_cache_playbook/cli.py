"""Command-line interface for KV Cache Playbook."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from .attention import compare_cached_vs_full
from .cache_math import (
    MODEL_PRESETS,
    estimate_kv_bytes,
    get_model_spec,
    human_bytes,
    kv_bytes_per_token,
    max_tokens_for_memory,
)
from .formatting import format_table, percent
from .report import make_report, simulation_rows, write_report
from .simulator import make_workload, run_comparison


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kvplay",
        description="Explain, estimate, and simulate transformer KV-cache behavior.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    teach = sub.add_parser("teach", help="Show that cached attention matches full recompute.")
    teach.add_argument("--tokens", type=int, default=12)
    teach.add_argument("--heads", type=int, default=2)
    teach.add_argument("--head-dim", type=int, default=8)
    teach.add_argument("--seed", type=int, default=0)

    estimate = sub.add_parser("estimate", help="Estimate KV-cache memory for a model shape.")
    add_model_args(estimate)
    estimate.add_argument("--sequence-length", type=int, default=None)
    estimate.add_argument("--concurrency", type=int, default=1)

    simulate = sub.add_parser("simulate", help="Compare contiguous and paged KV allocation.")
    add_model_args(simulate)
    add_memory_args(simulate)
    add_workload_args(simulate)

    report = sub.add_parser("report", help="Generate a Markdown design-review report.")
    add_model_args(report)
    add_memory_args(report)
    add_workload_args(report)
    report.add_argument("--out", default="reports/kv-cache-report.md")

    models = sub.add_parser("models", help="List bundled model-shape presets.")
    models.add_argument("--verbose", action="store_true")
    return parser


def add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="gqa-8b-like", choices=sorted(MODEL_PRESETS))
    parser.add_argument("--dtype", default="fp16")


def add_memory_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--memory-gib", type=float, default=24.0)
    parser.add_argument("--utilization", type=float, default=0.90)
    parser.add_argument("--page-size", type=int, default=16)


def add_workload_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--requests", type=int, default=128)
    parser.add_argument("--min-prompt", type=int, default=128)
    parser.add_argument("--max-prompt", type=int, default=4096)
    parser.add_argument("--min-decode", type=int, default=64)
    parser.add_argument("--max-decode", type=int, default=512)
    parser.add_argument("--arrival-spread", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "teach":
        return cmd_teach(args)
    if args.command == "estimate":
        return cmd_estimate(args)
    if args.command == "simulate":
        return cmd_simulate(args)
    if args.command == "report":
        return cmd_report(args)
    if args.command == "models":
        return cmd_models(args)
    parser.error(f"unknown command {args.command}")
    return 2


def cmd_teach(args: argparse.Namespace) -> int:
    result = compare_cached_vs_full(
        tokens=args.tokens,
        heads=args.heads,
        head_dim=args.head_dim,
        seed=args.seed,
    )
    rows = [
        {"metric": key, "value": f"{value:.6f}" if isinstance(value, float) else value}
        for key, value in result.items()
    ]
    print("# KV cache teaching demo")
    print()
    print(
        "The cached path appends one new K/V row per token. The full path recomputes K/V "
        "for the entire visible prefix each step. The outputs should match up to floating-point noise."
    )
    print()
    print(format_table(rows, columns=["metric", "value"]))
    print()
    print(
        "Interpretation: KV caching removes repeated K/V projection work, but it does not remove "
        "the need for the current query token to attend over the visible prefix."
    )
    return 0


def cmd_estimate(args: argparse.Namespace) -> int:
    spec = get_model_spec(args.model)
    sequence_length = args.sequence_length or spec.default_context
    total = estimate_kv_bytes(
        spec,
        sequence_length=sequence_length,
        concurrency=args.concurrency,
        dtype=args.dtype,
    )
    rows = [
        {
            "model": spec.name,
            "layers": spec.layers,
            "attn_heads": spec.attention_heads,
            "kv_heads": spec.kv_heads,
            "head_dim": spec.head_dim,
            "dtype": args.dtype,
            "sequence_length": sequence_length,
            "concurrency": args.concurrency,
            "kv_per_token": human_bytes(kv_bytes_per_token(spec, dtype=args.dtype)),
            "total_kv": human_bytes(total),
        }
    ]
    print(format_table(rows))
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    spec = get_model_spec(args.model)
    capacity_tokens = max_tokens_for_memory(
        spec,
        memory_gib=args.memory_gib,
        dtype=args.dtype,
        utilization=args.utilization,
    )
    workload = make_workload(
        requests=args.requests,
        min_prompt=args.min_prompt,
        max_prompt=args.max_prompt,
        min_decode=args.min_decode,
        max_decode=args.max_decode,
        arrival_spread=args.arrival_spread,
        seed=args.seed,
    )
    summaries = run_comparison(workload, capacity_tokens=capacity_tokens, page_size=args.page_size)
    print("# KV cache allocation simulation")
    print()
    print(
        format_table(
            [
                {
                    "model": spec.name,
                    "dtype": args.dtype,
                    "memory_gib": f"{args.memory_gib:.2f}",
                    "utilization": percent(args.utilization),
                    "capacity_token_slots": capacity_tokens,
                    "requests": args.requests,
                    "page_size": args.page_size,
                }
            ]
        )
    )
    print()
    print(format_table(simulation_rows(summaries)))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    spec = get_model_spec(args.model)
    content = make_report(
        spec=spec,
        memory_gib=args.memory_gib,
        dtype=args.dtype,
        utilization=args.utilization,
        page_size=args.page_size,
        requests=args.requests,
        min_prompt=args.min_prompt,
        max_prompt=args.max_prompt,
        min_decode=args.min_decode,
        max_decode=args.max_decode,
        arrival_spread=args.arrival_spread,
        seed=args.seed,
    )
    out = write_report(args.out, content)
    print(f"wrote {out}")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    rows = []
    for name, spec in MODEL_PRESETS.items():
        row: dict[str, object] = {
            "name": name,
            "layers": spec.layers,
            "hidden": spec.hidden_size,
            "attn_heads": spec.attention_heads,
            "kv_heads": spec.kv_heads,
            "context": spec.default_context,
        }
        if args.verbose:
            row["description"] = spec.description
        rows.append(row)
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
