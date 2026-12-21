#!/usr/bin/env python3
"""Figures for the survival criterion, the sign forecast and the eps threshold.

Figures produced
----------------
fig_survival_criterion.(pdf|png)
    A double-column triptych for the three results that turn this work's
    measurements into predictions. (a) the survival ratio of every pairwise
    contrast against its measured INT8 margin, with the r = 1 boundary drawn:
    a contrast inverts exactly when it falls to the right of it, which is a
    prediction with no fitted parameter and is why the panel carries no fitted
    line. (b) the critical FP32 margin as a function of the evaluation scale,
    one curve per floor gap, with the locked and archived scales marked, so
    the decade-per-decade growth is read off directly. (c) the compiled-cycle
    ratio of each controlled contrast across the five targets against the
    audited relative difference, with the unit line that separates the two
    signs: every cell sits in the quadrant its cycle ratio predicts.

fig_perceptual_threshold.(pdf|png)
    A single-column pair. (a) the change in LPIPS against eps on each adapted
    evaluation set, with the fitted line and its root: the root falls inside
    the measured range on Urban100 and below it on Set5, which is the whole
    of why the two sets show different directions. (b) the buffer depth the
    measured miss chain requires at each frame budget against the depth a
    drop rate would ask for, which is the engineering form of Section
    VIII-E's clustering result.

Style matches analysis/make_revision_figures.py: the same CVD-safe palette, a
marker or hatch on every series so identity never depends on colour alone, and
serif type at the manuscript's figure size. Both formats are written because
every other figure of this project ships in both.

Neither figure is included in the manuscript, which sits at the venue's hard
page ceiling; both are rendered so that either can replace a cut float if
space is recovered. The numbers they draw are quoted in the text and checked
by tools/check_numbers.py.

Usage:
    python3 -I analysis/make_survival_figures.py <results_dir> <output_dir>
"""

import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7A5195"
SAND = "#E69F00"
GREY = "#8c8c8c"
INK = "#1a1a1a"
GRID = "#d9d9d9"

SET_COLOUR = {"Set5": SAND, "Urban100": BLUE}
SET_MARKER = {"Set5": "s", "Urban100": "o"}
CONTRAST_COLOUR = {"B1 - B2": BLUE, "GlobalSkip - Baseline": VERM}
CONTRAST_MARKER = {"B1 - B2": "o", "GlobalSkip - Baseline": "D"}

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
            fontweight="bold", va="bottom", ha="left", color=INK)


def load(results, name):
    with open(os.path.join(results, name)) as fh:
        return json.load(fh)


def fig_survival_criterion(results, outdir):
    sv = load(results, "ranking_survival_criterion.json")
    svh = load(results, "ranking_survival_heldout.json")
    sf = load(results, "cycle_sign_forecast.json")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.05))

    # (a) the HELD-OUT test: floors fitted on one set and one seed, carried
    # to 36 cells they never saw. Misses cluster at r = 1, which is where the
    # criterion itself reports that it cannot resolve the contrast.
    ax = axes[0]
    recessive(ax, axis="both")
    with open(os.path.join(results, "ranking_survival_heldout.csv")) as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        r = float(row["survival_ratio"])
        margin = float(row["int8_margin_db"])
        hit = row["correct"] == "1"
        ax.scatter(r, margin, s=22, zorder=3,
                   marker="o" if hit else "X",
                   color=GREEN if hit else VERM,
                   edgecolor=INK, linewidth=0.35,
                   alpha=0.9 if hit else 1.0)
    ax.axvline(1.0, color=INK, linewidth=0.9, linestyle="--", zorder=2)
    ax.axhline(0.0, color=GREY, linewidth=0.6, zorder=1)
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel(r"survival ratio $r=\delta\epsilon/(\mathrm{MSE}_B-"
                  r"\mathrm{MSE}_A)$")
    ax.set_ylabel("measured INT8 margin (dB)")
    ax.scatter([], [], marker="o", s=22, color=GREEN, edgecolor=INK,
               linewidth=0.35,
               label=f"correct ({svh['n_correct']}/{svh['n_heldout_cells']})")
    ax.scatter([], [], marker="X", s=22, color=VERM, edgecolor=INK,
               linewidth=0.35, label=f"missed ({svh['n_errors']})")
    ax.legend(frameon=False, loc="lower left", handletextpad=0.3,
              fontsize=6, labelspacing=0.2)
    ax.text(0.97, 0.96,
            f"FP32 ordering alone: "
            f"{svh['n_fp32_preserved_correct']}/{svh['n_heldout_cells']}",
            transform=ax.transAxes, fontsize=6, ha="right", va="top",
            color=GREY)
    panel_letter(ax, "a")

    # (b) the critical FP32 margin against the evaluation scale
    ax = axes[1]
    recessive(ax, axis="both")
    grid = sv["critical_margin_grid"]
    gaps = sorted({g["eps_gap"] for g in grid})
    colours = [BLUE, GREEN, SAND, VERM]
    for gap, colour, marker in zip(gaps, colours, ["o", "s", "^", "D"]):
        pts = sorted((g["scale_psnr_db"], g["critical_margin_db"])
                     for g in grid if g["eps_gap"] == gap)
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color=colour, marker=marker, markersize=2.8,
                markeredgecolor=INK, markeredgewidth=0.3, zorder=3,
                label=rf"$\delta\epsilon$ = {gap:g}")
    ax.set_yscale("log")
    for scale, name in ((29.0, "locked"), (33.0, "archived")):
        ax.axvline(scale, color=GREY, linewidth=0.6, linestyle=":", zorder=1)
        ax.text(scale, ax.get_ylim()[0], f" {name}", fontsize=6,
                rotation=90, va="bottom", ha="left", color=GREY)
    ax.set_xlabel("evaluation scale (dB)")
    ax.set_ylabel("critical FP32 margin (dB)")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.3,
              labelspacing=0.25)
    panel_letter(ax, "b")

    # (c) compiled-cycle forecast against the audited difference
    ax = axes[2]
    recessive(ax, axis="both")
    for cell in sf["cells"]:
        ax.scatter(cell["forecast_pct"], cell["audited_pct"], s=26, zorder=3,
                   marker=CONTRAST_MARKER[cell["contrast"]],
                   color=CONTRAST_COLOUR[cell["contrast"]],
                   edgecolor=INK, linewidth=0.4,
                   alpha=1.0 if cell["audit_resolved"] else 0.45)
    ax.axhline(0.0, color=INK, linewidth=0.9, linestyle="--", zorder=2)
    ax.axvline(0.0, color=INK, linewidth=0.9, linestyle="--", zorder=2)
    ax.set_xlabel("compiled-cycle forecast (%)")
    ax.set_ylabel("audited difference (%)")
    for label in CONTRAST_COLOUR:
        ax.scatter([], [], marker=CONTRAST_MARKER[label], s=26,
                   color=CONTRAST_COLOUR[label], edgecolor=INK,
                   linewidth=0.4, label=label)
    ax.legend(frameon=False, loc="upper left", handletextpad=0.3)
    panel_letter(ax, "c")

    fig.tight_layout(pad=0.3, w_pad=1.6)
    save(fig, outdir, "fig_survival_criterion")


def fig_perceptual_threshold(results, outdir):
    pt = load(results, "perceptual_eps_threshold.json")
    fb = load(results, "frame_buffer_depth.json")
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85))

    # (a) dLPIPS against eps, with the fitted root
    ax = axes[0]
    recessive(ax, axis="both")
    for s in pt["sets"]:
        name = s["eval_set"]
        cells = [c for c in pt["cells"] if c["eval_set"] == name]
        xs = np.array([c["eps"] for c in cells]) * 1e6
        ys = np.array([c["lpips_delta"] for c in cells])
        ax.scatter(xs, ys, s=16, marker=SET_MARKER[name],
                   color=SET_COLOUR[name], edgecolor=INK, linewidth=0.3,
                   zorder=3, label=name)
        line_x = np.linspace(xs.min(), xs.max(), 32)
        ax.plot(line_x, s["slope_per_1e6"] * line_x + s["intercept"],
                color=SET_COLOUR[name], linewidth=0.9, zorder=2)
        root = s["threshold_eps"] * 1e6
        if xs.min() <= root <= xs.max():
            ax.scatter([root], [0.0], marker="|", s=70, color=INK, zorder=4)
    ax.axhline(0.0, color=GREY, linewidth=0.6, zorder=1)
    ax.set_xlabel(r"$\epsilon$ ($10^{-6}$)")
    ax.set_ylabel(r"$\Delta$LPIPS (INT8 $-$ FP32)")
    ax.legend(frameon=False, loc="upper left", handletextpad=0.3)
    panel_letter(ax, "a")

    # (b) buffer depth, measured chain against an independent process
    ax = axes[1]
    recessive(ax)
    budgets = sorted(fb["budgets"], key=lambda b: b["fps"])
    labels = [f"{b['fps']:.0f}" for b in budgets]
    pos = np.arange(len(budgets))
    indep = [b["buffer_frames_independent_0.01"] for b in budgets]
    chain = [b["buffer_frames_clustered_0.01"] for b in budgets]
    ax.bar(pos - 0.19, indep, width=0.36, color="white", edgecolor=INK,
           linewidth=0.6, hatch="////", zorder=3, label="drop rate")
    ax.bar(pos + 0.19, chain, width=0.36, color=VERM, edgecolor=INK,
           linewidth=0.6, zorder=3, label="measured chain")
    for x, lo, hi in zip(pos, indep, chain):
        if hi > lo:
            ax.text(x + 0.19, hi + 0.5, f"{hi / lo:.1f}$\\times$",
                    ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_xlabel("frame budget (fps)")
    ax.set_ylabel(r"buffer frames, $P[\mathrm{stall}]<10^{-2}$")
    ax.legend(frameon=False, loc="upper center", handletextpad=0.4)
    panel_letter(ax, "b")

    fig.tight_layout(pad=0.3, w_pad=1.3)
    save(fig, outdir, "fig_perceptual_threshold")


def main(results, outdir):
    os.makedirs(outdir, exist_ok=True)
    fig_survival_criterion(results, outdir)
    fig_perceptual_threshold(results, outdir)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
