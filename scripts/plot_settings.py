#!/usr/bin/env python3
"""Compare several runs of the same sweep with one setting changed: grouped bars per concurrency.

Usage:
    python3 scripts/plot_settings.py OUTPUT_PNG "Title" LABEL=RESULT_DIR [LABEL=RESULT_DIR ...]
    python3 scripts/plot_settings.py docs/phase-2-tuning/images/mnbt-closed-loop.png \
        "Per-step token limit on an L4" \
        512=benchmarks/results/l4-mnbt-512 2048=benchmarks/results/l4-mnbt-2048 8192=benchmarks/results/l4-mnbt-8192

Panels: median time to first token, p99 inter-token latency (freezes), output throughput.
"""
import glob
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = ["#9ec5f0", "#2a78d6", "#0b3d7a", "#f2a541"]
PANELS = [("median_ttft_ms", "Median time to first token (s)", 1000, "{:.1f}"),
          ("p99_itl_ms", "p99 gap between tokens (ms)", 1, "{:.0f}"),
          ("output_throughput", "Output tokens per second", 1, "{:.0f}")]


def load(result_dir):
    rows = {}
    for path in glob.glob(os.path.join(result_dir, "*.json")):
        with open(path) as f:
            d = json.load(f)
        rows[d["max_concurrency"]] = d
    return rows


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    output, title = sys.argv[1], sys.argv[2]
    runs = [(arg.split("=", 1)[0], load(arg.split("=", 1)[1])) for arg in sys.argv[3:]]
    concurrency = sorted(set.intersection(*(set(r) for _, r in runs)))
    fig, axes = plt.subplots(1, len(PANELS), figsize=(14, 4.2), dpi=150)
    width = 0.8 / len(runs)
    for ax, (key, ylabel, div, fmt) in zip(axes, PANELS):
        for k, (label, rows) in enumerate(runs):
            xs = [i + (k - (len(runs) - 1) / 2) * width for i in range(len(concurrency))]
            hs = [rows[c][key] / div for c in concurrency]
            bars = ax.bar(xs, hs, width, label=label, color=COLORS[k % len(COLORS)])
            for b, h in zip(bars, hs):
                ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                            textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7)
        ax.set_xticks(range(len(concurrency)))
        ax.set_xticklabels([str(c) for c in concurrency])
        ax.set_xlabel("Concurrent requests")
        ax.set_title(ylabel, fontsize=10, loc="left")
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(title="Limit (tokens per step)", frameon=False, fontsize=8, title_fontsize=8)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.savefig(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
