#!/usr/bin/env python3
"""Summarise vllm bench serve JSON results into one table with cost per million tokens.

Usage:
    python3 scripts/summarize_bench.py RESULT_DIR PRICE_PER_HOUR [--markdown]
    python3 scripts/summarize_bench.py benchmarks/results/t4-qwen3-8b-awq 0.526 --markdown

Cost per 1M output tokens = price per hour / (output tokens per second x 3600) x 1,000,000
"""
import glob
import json
import os
import sys


def load(result_dir):
    rows = []
    for path in glob.glob(os.path.join(result_dir, "*.json")):
        with open(path) as f:
            rows.append(json.load(f))
    return sorted(rows, key=lambda d: (rate(d), d["max_concurrency"]))


def rate(d):
    """Average request rate for open-loop runs, inf for fixed-concurrency runs."""
    r = d.get("request_rate", float("inf"))
    try:
        return float(r)
    except (TypeError, ValueError):
        return float("inf")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    result_dir, price = sys.argv[1], float(sys.argv[2])
    markdown = "--markdown" in sys.argv[3:]

    rows = load(result_dir)
    open_loop = any(rate(d) != float("inf") for d in rows)
    header = (["Rate (req/s)"] if open_loop else []) + ["Concurrency", "Completed", "Failed", "Req/s", "Output tok/s",
              "TTFT p50 (ms)", "TTFT p95 (ms)", "TPOT p50 (ms)", "TPOT p95 (ms)",
              "ITL p99 (ms)", "E2E p50 (s)", "$ per 1M output tokens"]
    lines = []
    for d in rows:
        tps = d["output_throughput"]
        cost = price / (tps * 3600) * 1e6
        lines.append(([rate(d)] if open_loop else []) + [
            d["max_concurrency"], d["completed"], d["failed"],
            f"{d['request_throughput']:.2f}", f"{tps:.1f}",
            f"{d['median_ttft_ms']:.0f}", f"{d['p95_ttft_ms']:.0f}",
            f"{d['median_tpot_ms']:.1f}", f"{d['p95_tpot_ms']:.1f}",
            f"{d['p99_itl_ms']:.0f}" if "p99_itl_ms" in d else "n/a",
            f"{d['median_e2el_ms'] / 1000:.1f}", f"${cost:.3f}",
        ])

    if markdown:
        print("| " + " | ".join(header) + " |")
        print("|" + "---|" * len(header))
        for row in lines:
            print("| " + " | ".join(str(x) for x in row) + " |")
    else:
        widths = [max(len(str(x)) for x in col) for col in zip(header, *lines)]
        for row in [header] + lines:
            print("  ".join(str(x).rjust(w) for x, w in zip(row, widths)))


if __name__ == "__main__":
    main()
