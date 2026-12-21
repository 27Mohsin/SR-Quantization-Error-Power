#!/usr/bin/env python3
"""Figures for the repeated-job profiling grid.

Figures produced
----------------
fig_repeated_jobs.(pdf|png)
    A single-column pair, both from results/repeated_job_profiling.json.
    (a) every pairwise latency contrast on every target as a Welch interval
    over ten independent jobs per arm, with the zero line drawn, so that the
    global-skip contrast crossing it between the second and third target --- an
    architectural change that is resolved faster on two targets and resolved
    slower on two others --- is read off directly rather than inferred from a
    table of percentages. (b) ICC(1) of every latency statistic a paper might
    quote, over the twenty configuration-target cells of ten jobs, with the
    location statistics and the dispersion statistics separated, which is the
    reporting rule the panel exists to carry.

fig_structural_proxy.(pdf|png)
    A single-column pair, from results/structural_eps_proxy.json. (a) the error
    floor against the compiled operator count for the four fresh graphs, with
    the fitted power law and the leave-one-out predictions, which is the free
    pre-screen; (b) the same law applied to the archived nested-skip sweep,
    where the parameter count is held fixed, against what that sweep measures,
    which is where the free proxy fails and the ten-image screen is needed.

Style matches analysis/make_revision_figures.py: the same CVD-safe categorical
palette, a marker or hatch on every series so identity never depends on colour
alone, and serif type at the manuscript's figure size. Both formats are written
because every other figure of this project ships in both.

Usage:
    python3 -I analysis/make_repeated_job_figures.py <results_dir> <output_dir> <project_root>
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter, NullLocator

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

PAIR_COLOUR = {"B1 - B2": BLUE, "GlobalSkip - Baseline": VERM}
PAIR_MARKER = {"B1 - B2": "o", "GlobalSkip - Baseline": "s"}
PAIR_LABEL = {"B1 - B2": "one block $-$ two block",
              "GlobalSkip - Baseline": "global skip $-$ baseline"}
KIND_COLOUR = {"location": BLUE, "dispersion": VERM}
KIND_HATCH = {"location": "", "dispersion": "////"}
STAT_LABEL = {"minimum": "min", "mean": "mean", "median": "median",
              "p95": "$\\mathrm{p}_{95}$", "p99": "$\\mathrm{p}_{99}$",
              "maximum": "max", "cv": "CV", "std": "SD", "iqr": "IQR",
              "p99_over_mean": "$\\mathrm{p}_{99}/\\bar{t}$"}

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
def fig_repeated_jobs(results, outdir):
    # Methods:
    # 1. Panel (a): for each of the two architectural contrasts and each of the
    #    five Snapdragon targets, the difference of the mean per-sample latency
    #    of ten independent profiling jobs per arm, with its Welch 95% interval;
    #    p values are Holm-adjusted over the ten tests and an unresolved
    #    contrast is drawn hollow. Negative favours the first configuration.
    # 2. Targets run left to right in release order, so the global-skip
    #    contrast crossing zero is a change of sign across device generations.
    # 3. Panel (b): ICC(1) of each latency statistic over the twenty
    #    configuration-target cells, each cell holding ten independent jobs;
    #    bars are hatched by whether the statistic describes location or
    #    dispersion and ordered by ICC.
    # 4. Both panels read results/repeated_job_profiling.json, which is
    #    computed by analysis/repeated_job_profiling.py from the 200 shipped
    #    repeated-job profiles and their 20,000 per-sample times.
    data = json.load(open(os.path.join(results, "repeated_job_profiling.json")))
    rows = data["contrasts"]
    stats_rows = data["statistic_table"]

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.05))

    ax = axes[0]
    socs = io.SOCS
    x = np.arange(len(socs), dtype=float)
    offset = {"B1 - B2": -0.13, "GlobalSkip - Baseline": +0.13}
    ax.axhline(0.0, color=INK, linewidth=0.7, zorder=2)
    for pair in PAIR_COLOUR:
        sel = {r["soc"]: r for r in rows if r["contrast"] == pair}
        xs = x + offset[pair]
        ys = np.array([sel[s]["difference_pct"] for s in socs])
        lo = np.array([100.0 * sel[s]["ci95_low_ms"] / sel[s]["mean_b_ms"]
                       for s in socs])
        hi = np.array([100.0 * sel[s]["ci95_high_ms"] / sel[s]["mean_b_ms"]
                       for s in socs])
        resolved = np.array([sel[s]["resolved"] for s in socs])
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="none",
                    ecolor=PAIR_COLOUR[pair], elinewidth=0.9, capsize=1.6,
                    capthick=0.9, zorder=3)
        for xi, yi, ri in zip(xs, ys, resolved):
            ax.plot(xi, yi, PAIR_MARKER[pair], markersize=3.4,
                    color=PAIR_COLOUR[pair],
                    markerfacecolor=PAIR_COLOUR[pair] if ri else "white",
                    markeredgewidth=0.8, zorder=4)
    recessive(ax)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("SM8", "") for s in socs], fontsize=6)
    ax.set_xlabel("Snapdragon SM8$\\cdot\\!\\cdot\\!\\cdot$, release order")
    ax.set_ylabel("latency difference (\\%)")
    ax.set_title("the sign depends\non the target")
    ax.margins(x=0.10)
    handles = [Line2D([], [], color=PAIR_COLOUR[p], marker=PAIR_MARKER[p],
                      markersize=3.4, linewidth=0.9, label=PAIR_LABEL[p])
               for p in PAIR_COLOUR]
    ax.legend(handles=handles, loc="lower right", frameon=False,
              handlelength=1.3, borderaxespad=0.1, labelspacing=0.2,
              fontsize=6, bbox_to_anchor=(1.04, -0.04))
    panel_letter(ax, "a")

    ax = axes[1]
    order = list(stats_rows)
    y = np.arange(len(order), dtype=float)[::-1]
    for yi, r in zip(y, order):
        ax.barh(yi, r["icc1"], height=0.68, color=KIND_COLOUR[r["kind"]],
                edgecolor=INK, linewidth=0.4, hatch=KIND_HATCH[r["kind"]],
                zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([STAT_LABEL[r["statistic"]] for r in order])
    recessive(ax, axis="x")
    ax.set_xlim(0.0, 1.62)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_xlabel("ICC(1), 20 cells of 10 jobs")
    ax.set_title("what reproduces\nbetween jobs")
    # Group the bars by what the statistic describes, with a bracket in the
    # whitespace right of the axis rather than a legend box on the bars.
    kinds = [r["kind"] for r in order]
    for kind in ("location", "dispersion"):
        ys = [yi for yi, k in zip(y, kinds) if k == kind]
        top, bot = max(ys) + 0.34, min(ys) - 0.34
        ax.plot([1.06, 1.12, 1.12, 1.06], [top, top, bot, bot], color=INK,
                linewidth=0.6, clip_on=False, zorder=5)
        ax.text(1.15, 0.5 * (top + bot), kind.replace("spersion", "s-\npersion"),
                fontsize=6, color=INK, ha="left", va="center", linespacing=0.95)
    ax.set_ylim(min(y) - 0.7, max(y) + 0.7)
    panel_letter(ax, "b")

    fig.subplots_adjust(wspace=0.60)
    save(fig, outdir, "fig_repeated_jobs")
    return fig


# ------------------------------------------------------------------ figure 2
def fig_structural_proxy(results, outdir):
    # Methods:
    # 1. Panel (a): the measured quantization error floor of each of the four
    #    fresh graphs against the number of operators its INT8 export compiles
    #    to, on log axes, with the power law fitted to those four points and
    #    each graph's leave-one-out prediction from the other three.
    # 2. Floors are the moment estimator on locked-protocol DIV2K set means;
    #    operator counts come from the shipped compiled-graph audits, which are
    #    available before any evaluation image is seen.
    # 3. Panel (b): the same fitted law extrapolated across the archived
    #    nested-skip sweep, whose parameter count is held at 143,744 and whose
    #    operator count rises by one Add per added skip, against the floor that
    #    sweep measures. The two curves separating is the proxy failing.
    # 4. Both panels read results/structural_eps_proxy.json, computed by
    #    analysis/structural_eps_proxy.py.
    data = json.load(open(os.path.join(results, "structural_eps_proxy.json")))
    feats = data["features"]
    law = data["headline_feature"]
    loo = {r["held_out"]: r for r in data["leave_one_out"]}
    arch = data["archived_rows"]

    fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.05))

    ax = axes[0]
    labels = io.MODEL_ORDER
    n = np.array([feats[m]["total_operators"] for m in labels], dtype=float)
    eps = np.array([loo[m]["measured_eps"] for m in labels]) * 1e6
    grid = np.logspace(np.log10(n.min() * 0.85), np.log10(n.max() * 1.18), 60)
    ax.plot(grid, 1e6 * np.exp(law["intercept"]) * grid ** law["exponent"],
            color=GREY, linewidth=1.0, zorder=2,
            label=f"$\\varepsilon \\propto N^{{{law['exponent']:.2f}}}$")
    short = {"B1": "B1", "B2": "B2", "Baseline": "base", "GlobalSkip": "skip"}
    nudge = {"B1": (3, -1), "B2": (3, -1), "Baseline": (-2, 4),
             "GlobalSkip": (3, -4)}
    for m, ni, ei in zip(labels, n, eps):
        ax.plot(ni, ei, marker={"B1": "o", "B2": "s", "Baseline": "^",
                                "GlobalSkip": "D"}[m], markersize=3.6,
                color={"B1": BLUE, "B2": GREEN, "Baseline": VERM,
                       "GlobalSkip": PURPLE}[m], linestyle="none", zorder=4)
        ax.plot(ni, 1e6 * loo[m]["predicted_eps"], marker="x", markersize=3.4,
                color=INK, markeredgewidth=0.8, linestyle="none", zorder=4)
        ax.annotate(short[m], xy=(ni, ei), xytext=nudge[m],
                    textcoords="offset points", fontsize=6, color=INK,
                    ha="left" if nudge[m][0] > 0 else "right", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    recessive(ax)
    for axis, ticks in ((ax.xaxis, [16, 24, 36, 52]), (ax.yaxis, [7, 10, 14, 18])):
        axis.set_major_locator(FixedLocator(ticks))
        axis.set_major_formatter(FixedFormatter([str(t) for t in ticks]))
        axis.set_minor_locator(NullLocator())
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("compiled operators $N$")
    ax.set_ylabel("$\\varepsilon$ ($\\times 10^{-6}$)")
    ax.set_title("free from the graph:\nthe scale")
    handles = [Line2D([], [], color=GREY, linewidth=1.0,
                      label=f"$N^{{{law['exponent']:.2f}}}$"),
               Line2D([], [], color=INK, marker="x", markersize=3.4,
                      linestyle="none", markeredgewidth=0.8,
                      label="leave-one-out")]
    ax.legend(handles=handles, loc="upper left", frameon=False,
              handlelength=1.2, borderaxespad=0.1, labelspacing=0.2,
              fontsize=6)
    panel_letter(ax, "a")

    ax = axes[1]
    skips = np.array([r["n_skips"] for r in arch], dtype=float)
    measured = np.array([r["measured_eps"] for r in arch]) * 1e6
    predicted = np.array([r["predicted_eps"] for r in arch]) * 1e6
    ax.plot(skips, measured, "-o", color=VERM, markersize=3.6, zorder=4,
            label="measured")
    ax.plot(skips, predicted, "--s", color=GREY, markersize=3.4, zorder=3,
            markerfacecolor="white", markeredgewidth=0.8,
            label="proxy")
    ax.set_yscale("log")
    recessive(ax)
    yt = [20, 50, 100, 200]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FixedFormatter([str(t) for t in yt]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(skips)
    ax.set_xticklabels([r["config"] for r in arch])
    ax.set_xlabel("added nested skips")
    ax.set_ylabel("$\\varepsilon$ ($\\times 10^{-6}$)")
    ax.set_title("blind to placement\nat fixed size")
    ax.margins(x=0.10)
    ax.legend(loc="upper left", frameon=False, handlelength=1.4,
              borderaxespad=0.1, labelspacing=0.2, fontsize=6)
    ax.annotate(
        f"{data['archived_falsification']['underprediction_factor']:.1f}$\\times$ apart",
        xy=(skips[-1], np.sqrt(measured[-1] * predicted[-1])), xytext=(-3, 0),
        textcoords="offset points", fontsize=6, color=INK,
        ha="right", va="center")
    panel_letter(ax, "b")

    fig.subplots_adjust(wspace=0.60)
    save(fig, outdir, "fig_structural_proxy")
    return fig


def main(results, outdir, root):
    os.makedirs(outdir, exist_ok=True)
    figs = {"fig_repeated_jobs": fig_repeated_jobs(results, outdir),
            "fig_structural_proxy": fig_structural_proxy(results, outdir)}
    return figs


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
