#!/usr/bin/env python3
"""Compare several runs of the same sweep with one setting changed: grouped bars per concurrency.

Usage:
    python3 scripts/plot_settings.py OUTPUT_PNG "Title" LABEL=RESULT_DIR [LABEL=RESULT_DIR ...]
    python3 scripts/plot_settings.py docs/phase-2-tuning/images/mnbt-closed-loop.png \
        "Per-step token limit on an L4" \
        512=benchmarks/results/l4-mnbt-512 2048=benchmarks/results/l4-mnbt-2048 8192=benchmarks/results/l4-mnbt-8192

Fixed-concurrency runs: median time to first token, p99 gap between tokens, output throughput,
by concurrency. Open-loop runs (bench_rate.sh): median and p95 time to first token and p99 gap
between tokens, by request rate (throughput is set by the traffic there, so it isn't plotted).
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
OPEN_LOOP_PANELS = [("median_ttft_ms", "Median time to first token (ms)", 1, "{:.0f}"),
                    ("p95_ttft_ms", "p95 time to first token (ms)", 1, "{:.0f}"),
                    ("p99_itl_ms", "p99 gap between tokens (ms)", 1, "{:.0f}")]


def rate(d):
    try:
        return float(d.get("request_rate", float("inf")))
    except (TypeError, ValueError):
        return float("inf")


def load(result_dir):
    rows = {}
    for path in glob.glob(os.path.join(result_dir, "*.json")):
        with open(path) as f:
            d = json.load(f)
        r = rate(d)
        rows[r if r != float("inf") else d["max_concurrency"]] = d
    return rows


def main():
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    output, title = sys.argv[1], sys.argv[2]
    runs = [(arg.split("=", 1)[0], load(arg.split("=", 1)[1])) for arg in sys.argv[3:]]
    concurrency = sorted(set.intersection(*(set(r) for _, r in runs)))
    open_loop = any(rate(rows[c]) != float("inf") for _, rows in runs for c in concurrency)
    panels = OPEN_LOOP_PANELS if open_loop else PANELS
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 4.2), dpi=150)
    width = 0.8 / len(runs)
    for ax, (key, ylabel, div, fmt) in zip(axes, panels):
        for k, (label, rows) in enumerate(runs):
            xs = [i + (k - (len(runs) - 1) / 2) * width for i in range(len(concurrency))]
            hs = [rows[c][key] / div for c in concurrency]
            bars = ax.bar(xs, hs, width, label=label, color=COLORS[k % len(COLORS)])
            for b, h in zip(bars, hs):
                ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                            textcoords="offset points", xytext=(0, 2), ha="center", fontsize=7)
        ax.set_xticks(range(len(concurrency)))
        ax.set_xticklabels([str(c) for c in concurrency])
        ax.set_xlabel("Requests per second (random arrivals)" if open_loop else "Concurrent requests")
        ax.set_title(ylabel, fontsize=10, loc="left")
        ax.grid(axis="y", color="#e5e5e5")
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="Limit (tokens per step)", frameon=False, fontsize=8,
               title_fontsize=8, loc="upper right", ncol=len(runs))
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    fig.savefig(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
