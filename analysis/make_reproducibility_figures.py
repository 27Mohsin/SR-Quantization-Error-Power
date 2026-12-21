#!/usr/bin/env python3
"""Figures for the reproducibility, warm-up, perceptual-index and cycle-core analyses.

Figures produced
----------------
fig_reporting_rules.(pdf|png)
    A single-column pair over the twenty configuration-by-target cells of the
    repeated-job grid. (a) the reproducibility ladder of every quantity a
    deployment paper might print, as ICC(1) across ten independent jobs, with
    the accelerator and location quantities separated from the host and
    dispersion ones; (b) the jobs per arm the same evidence requires to resolve
    a given relative difference, for one quantity from each group, which is the
    number a reader needs before quoting a contrast.

fig_warmup.(pdf|png)
    A single-column pair over the 200 jobs. (a) each sample position's time
    relative to its own job's median, which shows the cold first sample and the
    short settling that follows; (b) the per-job lag-1 autocorrelation with and
    without the transient, which shows that the clustering of dropped frames is
    not produced by it.

fig_perceptual_index.(pdf|png)
    A single-column pair over the twelve Urban100 cells. (a) the per-image
    perceptual change of a held-out cell against the index built from the other
    eleven; (b) the hundred images ordered by the index, with the number of
    cells in which each improves, which shows the sign to be a property of the
    image.

fig_invariant_cycle_core.(pdf|png)
    A single-column pair. (a) the per-operator-type cycle spread across the
    four configurations of a target, which splits the types into an invariant
    group and an architectural one with nothing in between; (b) the invariant
    group's share of each configuration's compiled cycle budget on every
    target.

Style matches analysis/make_revision_figures.py: the same CVD-safe categorical
palette, a marker or hatch on every series so identity never depends on colour
alone, and serif type at the manuscript's figure size. Both formats are written
because every other figure of this project ships in both.

Usage:
    python3 -I analysis/make_reproducibility_figures.py <results_dir> <output_dir> <project_root>
"""

import csv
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
KIND_COLOUR = {"accelerator": BLUE, "latency location": GREEN,
               "latency dispersion": SAND, "host": VERM}
KIND_MARKER = {"accelerator": "o", "latency location": "s",
               "latency dispersion": "D", "host": "^"}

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


def read_csv(results, name):
    with open(os.path.join(results, name), newline="") as fh:
        return list(csv.DictReader(fh))


# ------------------------------------------------------------------ figure 1
def fig_reporting_rules(results, outdir):
    rows = read_csv(results, "reporting_rules.csv")
    rows = rows[::-1]                      # most reproducible at the top
    names = [r["quantity"] for r in rows]
    icc = np.array([float(r["icc1"]) for r in rows])
    kinds = [r["kind"] for r in rows]
    y = np.arange(len(rows), dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.45),
                             gridspec_kw={"width_ratios": [1.35, 1.0],
                                          "wspace": 0.55})

    ax = axes[0]
    for yi, (value, kind) in enumerate(zip(icc, kinds)):
        ax.plot([0.45, value], [yi, yi], color=GRID, linewidth=0.7, zorder=1)
        ax.plot([value], [yi], marker=KIND_MARKER[kind], markersize=3.4,
                color=KIND_COLOUR[kind], zorder=3, linestyle="none")
    ax.set_yticks(y)
    ax.set_yticklabels([n.replace(" latency", "").replace(" partition time", " part.")
                        for n in names])
    ax.set_xlim(0.45, 1.02)
    ax.set_xticks([0.5, 0.7, 0.9, 1.0])
    ax.set_xlabel(r"ICC(1) across 10 jobs")
    ax.set_ylim(-0.7, len(rows) - 0.3)
    recessive(ax, axis="x")
    ax.tick_params(axis="y", length=0)
    panel_letter(ax, "(a)")
    # direct labelling: each quantity's name carries its group's colour, so the
    # panel needs no legend box over the marks.
    for tick, kind in zip(ax.get_yticklabels(), kinds):
        tick.set_color(KIND_COLOUR[kind])

    ax = axes[1]
    show = ["accelerator partition time", "mean latency", "p99 latency",
            "peak memory"]
    cv = {r["quantity"]: float(r["between_job_cv_pct_median"]) for r in rows}
    kind_of = {r["quantity"]: r["kind"] for r in rows}
    d = np.linspace(0.5, 20.0, 120)
    for name in show:
        n = 2.0 * (2.80 * cv[name] / d) ** 2
        ax.plot(d, np.maximum(n, 1.0), color=KIND_COLOUR[kind_of[name]],
                linewidth=1.1,
                label=name.replace(" partition time", " part."))
    ax.axhline(10, color=GREY, linewidth=0.7, linestyle=":")
    ax.text(20.2, 8.2, "10 jobs run", ha="right", va="top", fontsize=5.8,
            color=GREY)
    ax.set_yscale("log")
    ax.set_xlabel("relative difference resolved (\\%)")
    ax.set_ylabel("jobs per arm, 80\\% power")
    ax.set_xlim(0, 20.5)
    ax.set_ylim(0.8, 3e3)
    recessive(ax)
    ax.legend(loc="upper right", frameon=False, handlelength=1.1,
              handletextpad=0.4, borderpad=0.1, labelspacing=0.22,
              fontsize=5.6)
    panel_letter(ax, "(b)")

    save(fig, outdir, "fig_reporting_rules")


# ------------------------------------------------------------------ figure 2
def fig_warmup(results, outdir, root):
    jobs = io.load_repeated_jobs(root)
    samples = np.array([j["samples_ms"] for j in jobs])
    reference = np.median(samples[:, 1:], axis=1)
    relative = 100.0 * (samples / reference[:, None] - 1.0)
    dep = read_csv(results, "warmup_dependence_control.csv")

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.72),
                             gridspec_kw={"wspace": 0.42})

    ax = axes[0]
    n_show = 24
    pos = np.arange(1, n_show + 1)
    med = np.median(relative[:, :n_show], axis=0)
    lo = np.percentile(relative[:, :n_show], 25, axis=0)
    hi = np.percentile(relative[:, :n_show], 75, axis=0)
    ax.fill_between(pos, lo, hi, color=BLUE, alpha=0.18, linewidth=0)
    ax.plot(pos, med, color=BLUE, marker="o", markersize=2.4, linewidth=1.1)
    ax.axhline(0.0, color=GREY, linewidth=0.7, linestyle="-")
    ax.axvline(io.WARMUP_DISCARD + 0.5, color=VERM, linewidth=0.7,
               linestyle="--")
    ax.text(io.WARMUP_DISCARD + 1.2, med.max() * 0.78,
            "discard", fontsize=5.8, color=VERM, ha="left", va="top")
    ax.set_xlabel("sample position in job")
    ax.set_ylabel("excess over job median (\\%)")
    ax.set_xlim(0.2, n_show + 0.8)
    recessive(ax)
    panel_letter(ax, "(a)")

    ax = axes[1]
    l_all = np.array([_lag1(r) for r in samples])
    l_trim = np.array([_lag1(r) for r in samples[:, io.WARMUP_DISCARD:]])
    for values, colour, marker, label, band in (
            (l_all, BLUE, "o", "all 100 samples", 1.96 / np.sqrt(100)),
            (l_trim, GREEN, "s", "samples 11--100", 1.96 / np.sqrt(90))):
        order = np.sort(values)
        ax.plot(order, np.linspace(0, 100, order.size), color=colour,
                linewidth=1.2, label=label)
        ax.plot([np.median(values)], [50.0], marker=marker, markersize=3.2,
                color=colour, linestyle="none")
    ax.axvline(0.0, color=GREY, linewidth=0.7)
    ax.axvspan(-1.96 / np.sqrt(100), 1.96 / np.sqrt(100), color=GREY,
               alpha=0.13, linewidth=0)
    ax.set_xlabel("lag-1 autocorrelation of a job")
    ax.set_ylabel("jobs at or below (\\%)")
    ax.set_xlim(-0.35, 0.95)
    ax.set_ylim(0, 100)
    recessive(ax)
    ax.legend(loc="upper left", frameon=False, handlelength=1.1,
              handletextpad=0.4, borderpad=0.1, labelspacing=0.22,
              fontsize=5.8)
    panel_letter(ax, "(b)")
    assert dep, "warmup_dependence_control.csv is empty"

    save(fig, outdir, "fig_warmup")


def _lag1(series):
    s = np.asarray(series, dtype=float)
    s = s - s.mean()
    denom = float(np.dot(s, s))
    return 0.0 if denom == 0.0 else float(np.dot(s[:-1], s[1:]) / denom)


# ------------------------------------------------------------------ figure 3
def fig_perceptual_index(results, outdir, root):
    lpips = io.load_lpips_per_image(root)
    ids = sorted(lpips[("Urban100", "B1", "42")])
    cells, delta = [], []
    for label in io.MODEL_ORDER:
        for seed in ("42", "123", "2026"):
            table = lpips.get(("Urban100", label, seed))
            if table is None:
                continue
            cells.append((label, seed))
            delta.append([table[i][1] - table[i][0] for i in ids])
    delta = np.asarray(delta, dtype=float)
    summary = json.load(open(os.path.join(results,
                                          "perceptual_image_index.json")))

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.72),
                             gridspec_kw={"wspace": 0.45})

    ax = axes[0]
    held = cells.index(("B1", "42"))
    index = np.delete(delta, held, axis=0).mean(axis=0)
    target = delta[held]
    ax.axhline(0.0, color=GREY, linewidth=0.7)
    ax.axvline(0.0, color=GREY, linewidth=0.7)
    ax.plot(1e3 * index, 1e3 * target, marker="o", markersize=2.2,
            linestyle="none", color=BLUE, alpha=0.75,
            markeredgecolor="none")
    slope, intercept = np.polyfit(index, target, 1)
    xs = np.linspace(index.min(), index.max(), 10)
    ax.plot(1e3 * xs, 1e3 * (slope * xs + intercept), color=VERM,
            linewidth=1.0, linestyle="--")
    loo = summary["leave_one_cell_out"]
    ax.set_xlabel(r"index from 11 cells ($10^{-3}$)")
    ax.set_ylabel(r"held-out cell ($10^{-3}$)")
    ax.text(0.03, 0.95, "median over 12 cells:\n"
            r"$\rho=%+.2f$, $R^2=%.2f$" % (loo["spearman_median"],
                                           loo["r2_median"]),
            transform=ax.transAxes, fontsize=5.8, va="top", ha="left")
    recessive(ax)
    panel_letter(ax, "(a)")

    ax = axes[1]
    index_all = delta.mean(axis=0)
    order = np.argsort(index_all)
    improving = (delta < 0).sum(axis=0)[order]
    x = np.arange(index_all.size, dtype=float)
    ax.axhline(0.0, color=GREY, linewidth=0.7)
    ax.plot(x, 1e3 * index_all[order], color=BLUE, linewidth=1.2,
            label="per-image index")
    ax.set_xlabel("images, ordered by index")
    ax.set_ylabel(r"mean $\Delta$LPIPS ($10^{-3}$)", color=BLUE)
    ax.tick_params(axis="y", colors=BLUE)
    ax.set_xlim(-1, index_all.size)
    recessive(ax)
    twin = ax.twinx()
    twin.plot(x, improving, color=SAND, linewidth=0.0, marker="o",
              markersize=1.6, linestyle="none", label="cells improving")
    twin.set_ylabel("cells improving (of 12)", fontsize=6.5, color=SAND)
    twin.tick_params(axis="y", colors=SAND)
    twin.set_ylim(-0.5, 12.5)
    twin.set_yticks([0, 6, 12])
    for side in ("top",):
        twin.spines[side].set_visible(False)
    panel_letter(ax, "(b)")

    save(fig, outdir, "fig_perceptual_index")


# ------------------------------------------------------------------ figure 4
def fig_invariant_cycle_core(results, outdir):
    types = read_csv(results, "invariant_cycle_core_types.csv")
    share = read_csv(results, "invariant_cycle_core_share.csv")

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.78),
                             gridspec_kw={"wspace": 0.52})

    ax = axes[0]
    types = sorted(types, key=lambda r: float(r["config_spread_median"]))
    y = np.arange(len(types), dtype=float)
    for yi, row in enumerate(types):
        colour = BLUE if row["verdict"] == "invariant" else VERM
        lo, hi = float(row["config_spread_min"]), float(row["config_spread_max"])
        ax.plot([lo, hi], [yi, yi], color=colour, linewidth=1.4,
                solid_capstyle="round")
        ax.plot([float(row["config_spread_median"])], [yi], marker="o",
                markersize=2.8, color=colour, linestyle="none")
    ax.set_yticks(y)
    ax.set_yticklabels([r["operator_type"].replace("_", " ").lower()
                        for r in types])
    ax.set_xscale("log")
    ax.set_xlabel(r"cycle spread over configurations ($\times$)")
    ax.set_xlim(0.95, 20)
    ax.set_xticks([1, 2, 5, 10, 20])
    ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.tick_params(axis="y", length=0)
    recessive(ax, axis="x")
    panel_letter(ax, "(a)")
    handles = [Line2D([], [], color=BLUE, linewidth=1.4, label="export core"),
               Line2D([], [], color=VERM, linewidth=1.4, label="architectural")]
    ax.legend(handles=handles, loc="lower right", frameon=False,
              handlelength=1.1, handletextpad=0.4, borderpad=0.1,
              labelspacing=0.2, fontsize=5.8)

    ax = axes[1]
    socs = [r["soc"] for r in share]
    x = np.arange(len(socs), dtype=float)
    for model in io.MODEL_ORDER:
        vals = [float(r[f"core_share_pct_{model}"]) for r in share]
        ax.plot(x, vals, marker=MODEL_MARKER[model], markersize=2.8,
                color=MODEL_COLOUR[model], linewidth=1.1, label=model)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("SM", "") for s in socs])
    ax.set_xlabel("target (oldest to newest)")
    ax.set_ylabel("export core, \\% of cycles")
    ax.set_ylim(45, 112)
    ax.set_yticks([50, 60, 70, 80, 90, 100])
    recessive(ax)
    ax.legend(loc="upper center", ncol=2, frameon=False, handlelength=1.1,
              handletextpad=0.4, borderpad=0.1, labelspacing=0.2,
              columnspacing=0.9, fontsize=5.6)
    panel_letter(ax, "(b)")

    save(fig, outdir, "fig_invariant_cycle_core")


def main(results, outdir, root):
    os.makedirs(outdir, exist_ok=True)
    fig_reporting_rules(results, outdir)
    fig_warmup(results, outdir, root)
    fig_perceptual_index(results, outdir, root)
    fig_invariant_cycle_core(results, outdir)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
