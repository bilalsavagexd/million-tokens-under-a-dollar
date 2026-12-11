#!/usr/bin/env python3
"""Compare two benchmark sweeps side by side: p95 TTFT and cost per 1M output tokens.

Usage:
    python3 scripts/plot_compare.py DIR_A LABEL_A DIR_B LABEL_B PRICE_PER_HOUR OUTPUT_PNG "Title"
    python3 scripts/plot_compare.py \
        benchmarks/results/t4-qwen3-8b-awq-prefix-off "Caching off" \
        benchmarks/results/t4-qwen3-8b-awq-prefix-on "Caching on" \
        0.526 docs/phase-2-tuning/images/prefix-caching-results.png "Prefix caching on a T4"

PRICE_PER_HOUR is one price for both, or "PRICE_A,PRICE_B" when the runs used different instances.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ("#9aa5b1", "#2a78d6")


def load(result_dir, price):
    rows = {}
    for path in glob.glob(os.path.join(result_dir, "*.json")):
        with open(path) as f:
            d = json.load(f)
        cost = price / (d["output_throughput"] * 3600) * 1e6
        rows[d["max_concurrency"]] = (d["p95_ttft_ms"] / 1000, cost)
    return rows


def plot(concurrency, series, labels, output, title):
    """series: list of two lists of (p95 TTFT in s, cost) tuples, aligned with concurrency."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    x = range(len(concurrency))
    width = 0.38
    panels = [("p95 time to first token (s)", 0, "{:.1f}s"),
              ("$ per 1M output tokens", 1, "${:.2f}")]
    for ax, (ylabel, idx, fmt) in zip(axes, panels):
        for k, (vals, label, color) in enumerate(zip(series, labels, COLORS)):
            offs = [i + (k - 0.5) * width for i in x]
            heights = [v[idx] for v in vals]
            bars = ax.bar(offs, heights, width, label=label, color=color)
            for b, h in zip(bars, heights):
                ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                            textcoords="offset points", xytext=(0, 3), ha="center", fontsize=8)
        ax.set_xticks(list(x))
        ax.set_xticklabels([str(c) for c in concurrency])
        ax.set_xlabel("Concurrent requests")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.savefig(output)
    print(f"wrote {output}")


def main():
    if len(sys.argv) < 8:
        sys.exit(__doc__)
    dir_a, label_a, dir_b, label_b, price, output, title = sys.argv[1:8]
    prices = [float(p) for p in price.split(",")]
    price_a, price_b = prices[0], prices[-1]
    a, b = load(dir_a, price_a), load(dir_b, price_b)
    concurrency = sorted(set(a) & set(b))
    plot(concurrency, [[a[c] for c in concurrency], [b[c] for c in concurrency]],
         [label_a, label_b], output, title)


if __name__ == "__main__":
    main()
