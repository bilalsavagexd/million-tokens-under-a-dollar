#!/usr/bin/env python3
"""Plot output throughput against concurrency from vllm bench serve JSON results.

Usage:
    python3 scripts/plot_bench.py RESULT_DIR OUTPUT_PNG "Chart title"
    python3 scripts/plot_bench.py benchmarks/results/t4-qwen3-8b-awq \
        docs/images/t4-awq-throughput.png "T4 + Qwen3-8B-AWQ: output throughput vs concurrency"
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    result_dir, output, title = sys.argv[1], sys.argv[2], sys.argv[3]

    rows = []
    for path in glob.glob(os.path.join(result_dir, "*.json")):
        with open(path) as f:
            d = json.load(f)
        rows.append((d["max_concurrency"], d["output_throughput"]))
    rows.sort()
    concurrency = [str(c) for c, _ in rows]
    throughput = [t for _, t in rows]

    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.plot(concurrency, throughput, marker="o", color="#2a78d6", linewidth=2)
    for x, y in zip(concurrency, throughput):
        ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=9, color="#333333")
    ax.set_title(title, fontsize=12, loc="left")
    ax.set_xlabel("Concurrent requests")
    ax.set_ylabel("Output tokens per second (all users)")
    ax.set_ylim(0, max(throughput) * 1.15)
    ax.grid(axis="y", color="#e5e5e5")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()

    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.savefig(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
