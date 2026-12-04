#!/usr/bin/env python3
"""Draw the explanatory diagrams for docs/phase-2-tuning/p1-prefix-caching.md.

Usage:
    python3 scripts/diagrams/prefix_caching_diagrams.py docs/phase-2-tuning/images
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402

COMPUTED = "#2a78d6"   # GPU does the work
REUSED = "#2bb673"     # read from the cache
UNIQUE = "#f2a541"     # the part that differs per request
INK = "#222222"
QUIET = "#666666"


def box(ax, x, y, w, h, color, text, text_color="white", size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=color, edgecolor="white", linewidth=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=text_color, fontsize=size)


def without_vs_with(out_dir):
    """Three requests sharing a system prompt, with and without prefix caching."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), dpi=150)
    users = [("User A", "How do I reset my router?"),
             ("User B", "Where's my invoice?"),
             ("User C", "Can I change my plan?")]
    for col, (ax, cached) in enumerate(zip(axes, [False, True])):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 4)
        ax.axis("off")
        ax.set_title("Without prefix caching" if not cached else "With prefix caching",
                     loc="left", fontsize=12, color=INK)
        for i, (name, question) in enumerate(users):
            y = 2.7 - i * 1.15
            ax.text(0, y + 0.35, name, ha="left", va="center", fontsize=10, color=INK)
            if not cached or i == 0:
                label = "Read and save system prompt" if cached else "Read system prompt"
                box(ax, 1.4, y, 4.6, 0.7, COMPUTED, label, size=9)
            else:
                box(ax, 1.4, y, 4.6, 0.7, REUSED, "Reused (no work)", size=9)
            box(ax, 6.0, y, 4.0, 0.7, UNIQUE, question, text_color=INK, size=9)
    fig.legend(handles=[Patch(color=COMPUTED, label="GPU reads it (work)"),
                        Patch(color=REUSED, label="Reused from cache (no work)"),
                        Patch(color=UNIQUE, label="User's own question (always read)")],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.subplots_adjust(left=0.03, right=0.98, bottom=0.18, top=0.88, wspace=0.12)
    fig.savefig(os.path.join(out_dir, "prefix-caching-without-vs-with.png"))
    plt.close(fig)


def only_the_start(out_dir):
    """Why reuse stops at the first token that differs."""
    tokens_a = ["Hello,", "my", "name", "is", "Ali.", "Translate", "this:", "..."]
    tokens_b = ["Hello,", "my", "name", "is", "Sara.", "Translate", "this:", "..."]
    first_diff = 4
    fig, ax = plt.subplots(figsize=(11, 3.4), dpi=150)
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 3.4)
    ax.axis("off")
    ax.set_title("Reuse stops at the first token that differs, even if later words match",
                 loc="left", fontsize=12, color=INK)
    w = 1.15
    for row, (label, toks) in enumerate([("Prompt 1", tokens_a), ("Prompt 2", tokens_b)]):
        y = 2.0 - row * 1.0
        ax.text(0, y + 0.3, label, ha="left", va="center", fontsize=10, color=INK)
        for i, tok in enumerate(toks):
            x = 1.4 + i * w
            if row == 1 and i < first_diff:
                color, tc = REUSED, "white"
            elif i == first_diff:
                color, tc = UNIQUE, INK
            else:
                color, tc = COMPUTED, "white"
            box(ax, x, y, w - 0.05, 0.6, color, tok, text_color=tc, size=9)
    x_div = 1.4 + first_diff * w - 0.03
    ax.plot([x_div, x_div], [0.75, 2.8], color=INK, linestyle="--", linewidth=1)
    ax.text(x_div - 0.1, 0.55, "Prompt 2 reuses these", ha="right", fontsize=9, color=QUIET)
    ax.text(x_div + 0.1, 0.55, "Recomputed: each token's notes depend on everything before it",
            ha="left", fontsize=9, color=QUIET)
    fig.subplots_adjust(left=0.03, right=0.98, top=0.85, bottom=0.05)
    fig.savefig(os.path.join(out_dir, "prefix-caching-only-the-start.png"))
    plt.close(fig)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "."
    os.makedirs(out_dir, exist_ok=True)
    without_vs_with(out_dir)
    only_the_start(out_dir)
    print(f"wrote diagrams to {out_dir}")


if __name__ == "__main__":
    main()
