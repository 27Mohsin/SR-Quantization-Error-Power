#!/usr/bin/env python3
"""Figures for the reconstruction-cost and frame-drop analyses.

Figures produced
----------------
fig_reconstruction_cost.(pdf|png)
    A single-column pair. (a) cycles per output pixel for the operator that
    produces the full output tensor and for the two operators that make a
    single pass over it, on all five targets, so the headroom between them is
    read directly; (b) compiled cycles of each operator class on the oldest
    target against the newest, against each class's share of the budget, which
    shows the vendor's generational gain landing on the class that costs least.
    The per-output-pixel memory law is reported numerically in the manuscript
    and in results/output_pixel_memory_law.csv, so it needs no panel.

fig_frame_drop.(pdf|png)
    A single-column pair. (a) the marginal and conditional miss probability at
    each frame budget, which is the quantity that distinguishes scattered drops
    from bursts; (b) the measured survival of consecutive-miss runs against the
    geometric survival an independent process with the same marginal rate would
    give. The autocorrelation evidence behind them is reported numerically in
    the manuscript and in results/frame_drop_per_job.csv, so it needs no panel.

Style matches analysis/make_new_figures.py: the same CVD-safe categorical
palette, a marker or hatch on every series so identity never depends on colour
alone, and serif type at the manuscript's figure size. Both formats are written
because every other figure of this project ships in both.

Usage:
    python3 -I analysis/make_revision_figures.py <results_dir> <output_dir> <project_root>
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7A5195"
SAND = "#E69F00"
GREY = "#8c8c8c"
INK = "#1a1a1a"
GRID = "#d9d9d9"

MODEL_COLOUR = {"B1": BLUE, "B2": GREEN, "Baseline": VERM, "GlobalSkip": PURPLE}
MODEL_MARKER = {"B1": "o", "B2": "s", "Baseline": "^", "GlobalSkip": "D"}
BUDGET_COLOUR = {"30 fps": VERM, "24 fps": SAND, "15 fps": BLUE}
BUDGET_MARKER = {"30 fps": "o", "24 fps": "s", "15 fps": "D"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.edgecolor": "#5a5a5a",
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "axes.labelcolor": INK,
    "lines.linewidth": 1.3,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.015,
    "pdf.fonttype": 42,
})


def recessive(ax, axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def save(fig, outdir, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), dpi=400)
    plt.close(fig)
    print(f"wrote {stem}")


def panel_letter(ax, letter):
    ax.text(-0.19, 1.06, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="left")


# ------------------------------------------------------------------ figure 1
def fig_reconstruction_cost(results, outdir):
    rc = json.load(open(os.path.join(results, "reconstruction_cost_floor.json")))
    per_target = rc["per_target"]
    socs = [r["soc"] for r in per_target]
    x = np.arange(len(socs), dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.72))

    # (a) cycles per output pixel, log scale: three operators on one tensor.
    ax = axes[0]
    recessive(ax)
    series = [("Resize", "resize_cycles_per_output_pixel", VERM, "^"),
              ("Clip", "clip_relu_cycles_per_output_pixel", BLUE, "o"),
              ("Residual add", "exit_add_cycles_per_output_pixel", GREEN, "s")]
    for label, key, colour, marker in series:
        ax.plot(x, [r[key] for r in per_target], marker=marker, color=colour,
                markersize=3.2, markeredgewidth=0.0, label=label)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("SM", "") for s in socs])
    ax.set_xlabel("Snapdragon target")
    ax.set_ylabel("Cycles per output pixel")
    ax.set_yticks([0.1, 1.0, 10.0])
    ax.set_yticklabels(["0.1", "1", "10"])
    ax.set_ylim(0.045, 95)
    lo = min(r["resize_over_exit_add"] for r in per_target)
    hi = max(r["resize_over_exit_add"] for r in per_target)
    ax.annotate(f"{lo:.0f}--{hi:.0f}$\\times$", xy=(2.18, 2.1), ha="left",
                va="center", fontsize=6.5, color=INK)
    ax.annotate("", xy=(2.0, per_target[2]["resize_cycles_per_output_pixel"]),
                xytext=(2.0, per_target[2]["exit_add_cycles_per_output_pixel"]),
                arrowprops=dict(arrowstyle="<->", color=GREY, linewidth=0.7))
    ax.legend(frameon=False, loc="lower left", ncol=3, handlelength=0.7,
              borderpad=0.0, labelspacing=0.12, columnspacing=0.4,
              handletextpad=0.25, fontsize=5.5, bbox_to_anchor=(-0.04, 0.0))
    ax.set_title("One tensor, three costs", loc="left", fontsize=6.8)
    panel_letter(ax, "(a)")

    # (b) where the generational gain lands.
    ax = axes[1]
    recessive(ax)
    cls = rc["generational_cycle_by_class"]
    shares = np.array([r["share_of_cycles_oldest_target"] for r in cls]) * 100.0
    ratios = np.array([r["compiled_cycle_ratio_oldest_over_newest"] for r in cls])
    colours = [VERM, GREEN, BLUE, PURPLE]
    markers = ["^", "s", "o", "D"]
    ax.axhline(1.0, color=GREY, linewidth=0.7, linestyle=":")
    for i, r in enumerate(cls):
        ax.plot([shares[i]], [ratios[i]], marker=markers[i % 4],
                color=colours[i % 4], markersize=4.4, markeredgewidth=0.0,
                label=r["operator_class"])
    for i, r in enumerate(cls):
        dy = 1.07 if ratios[i] < 1.4 else 0.86
        ax.annotate(f"{ratios[i]:.2f}$\\times$", xy=(shares[i], ratios[i] * dy),
                    ha="center", va="bottom" if dy > 1 else "top", fontsize=6.0,
                    color=colours[i % 4])
    ax.set_xlabel("Share of cycle budget (%)")
    ax.set_ylabel("Compiled cycles,\noldest / newest")
    ax.set_ylim(0.45, 3.05)
    ax.set_xlim(-4, 72)
    ax.legend(frameon=False, loc="upper right", handlelength=0.9,
              borderpad=0.0, labelspacing=0.14, handletextpad=0.35,
              fontsize=5.6)
    ax.set_title("The gain misses the big class", loc="left", fontsize=6.8)
    panel_letter(ax, "(b)")

    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, outdir, "fig_reconstruction_cost")


# ------------------------------------------------------------------ figure 2
def fig_frame_drop(results, outdir):
    fd = json.load(open(os.path.join(results, "frame_drop_process.json")))
    clustering = fd["clustering"]
    burst = fd["burst_tail"]

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.72))

    # (a) marginal against conditional miss probability.
    ax = axes[0]
    recessive(ax)
    labels = [r["frame_budget"] for r in clustering]
    xs = np.arange(len(labels), dtype=float)
    width = 0.34
    ax.bar(xs - width / 2, [r["p_miss"] for r in clustering], width,
           color=BLUE, edgecolor="none", label="any frame")
    ax.bar(xs + width / 2, [r["p_miss_given_previous_miss"] for r in clustering],
           width, color=VERM, edgecolor="none", hatch="///",
           label="after a miss")
    for i, r in enumerate(clustering):
        ax.annotate(f"{r['clustering_ratio']:.1f}$\\times$",
                    xy=(xs[i], r["p_miss_given_previous_miss"] + 0.03),
                    ha="center", va="bottom", fontsize=5.8, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels([r["frame_budget"] for r in clustering])
    ax.set_ylabel("$P$(frame misses)")
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("Frame budget")
    ax.legend(frameon=False, loc="upper left", handlelength=0.9, borderpad=0.0,
              labelspacing=0.15, handletextpad=0.35, fontsize=5.8)
    ax.set_title("A miss makes the next likelier", loc="left", fontsize=6.8)
    panel_letter(ax, "(a)")

    # (b) survival of consecutive-miss runs against the independent geometric.
    ax = axes[1]
    recessive(ax)
    for r in clustering:
        label = r["frame_budget"]
        rows = [b for b in burst if b["frame_budget"] == label]
        n = [b["burst_length_at_least"] for b in rows]
        # A share of exactly zero has no position on a log axis; those points
        # are left out and the caption says so.
        keep = [(k, b["measured_fraction"]) for k, b in zip(n, rows)
                if b["measured_fraction"] > 0]
        ax.plot([k for k, _ in keep], [v for _, v in keep],
                marker=BUDGET_MARKER[label], color=BUDGET_COLOUR[label],
                markersize=2.8, markeredgewidth=0.0, label=label)
        keep = [(k, b["independent_fraction"]) for k, b in zip(n, rows)
                if b["independent_fraction"] >= 3e-4]
        ax.plot([k for k, _ in keep], [v for _, v in keep],
                linestyle=":", color=BUDGET_COLOUR[label], linewidth=1.0)
    ax.set_yscale("log")
    ax.set_xlabel("Consecutive misses $\\geq n$")
    ax.set_ylabel("Share of runs")
    ax.set_ylim(3e-4, 4.5)
    ax.set_xticks([1, 2, 3, 5, 10])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1.0])
    ax.set_yticklabels(["0.001", "0.01", "0.1", "1"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    handles = [Line2D([], [], marker=BUDGET_MARKER[r["frame_budget"]],
                      color=BUDGET_COLOUR[r["frame_budget"]], markersize=2.8,
                      label=r["frame_budget"]) for r in clustering]
    handles.append(Line2D([], [], linestyle=":", color=GREY, linewidth=1.0,
                          label="if independent"))
    ax.legend(handles=handles, frameon=False, loc="upper right",
              handlelength=0.9, borderpad=0.0, labelspacing=0.12,
              handletextpad=0.35, fontsize=5.6, bbox_to_anchor=(1.04, 1.07))
    ax.set_title("Misses arrive in runs", loc="left", fontsize=6.8)
    panel_letter(ax, "(b)")

    fig.tight_layout(pad=0.3, w_pad=1.2)
    save(fig, outdir, "fig_frame_drop")


def main(results, outdir, root):
    os.makedirs(outdir, exist_ok=True)
    fig_reconstruction_cost(results, outdir)
    fig_frame_drop(results, outdir)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
