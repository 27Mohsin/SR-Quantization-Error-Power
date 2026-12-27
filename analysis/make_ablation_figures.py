#!/usr/bin/env python3
"""Figures for the controlled ablation and its dose-response tier.

Figures produced
----------------
fig_ablation_forest.(pdf|png)
    A double-column pair, one panel per factor. Every primary contrast is
    divided by its own decision margin, which puts axes measured in dB, in
    SSIM, in log error power and in milliseconds on one horizontal scale: a
    point inside the shaded band is an effect smaller than the margin at which
    it could change a deployment decision, whichever axis it came from. The
    interval is the 95% confidence interval on the same scale and the open
    caret is the achieved equivalence bound, so a null reads as a bound rather
    than as a failure to reject. The band is the result: almost every resolved
    quality effect of this ablation lies inside it.

fig_ablation_verdicts.(pdf|png)
    A single-column pair. (a) the verdict of every axis for both factors, which
    is where the cross-axis disagreement is visible at a glance: the same
    parameter-matched modification is a material gain on two targets and a
    material harm on a third. (b) the share of single-shot readings that report
    the opposite sign to the pooled estimate, enumerated over the three
    retrainings and the hundred job pairs of each cell -- what the ablation
    protocol itself would have got wrong.

fig_ablation_dose_response.(pdf|png)
    A double-column triptych for the archived sweeps. (a) the FP32 quality a
    capacity level buys against the part of it that survives the converter,
    with the line of full retention drawn: every point falls below it, and the
    gap is the erosion. (b) the parameter-matched nested-skip sweep, where the
    error floor rises geometrically in the number of skips while the parameter
    count does not move at all. (c) the completion rate of a full-frame profile
    against capacity, with the fitted logistic: the fitted completion probability
    is 50% at approximately 2.57 million parameters.

fig_ablation_power.(pdf|png)
    A single-column panel of the observed effect against the smallest effect
    the achieved sample could have detected at 80% power, with the line of
    equality. A point below the line is a cell whose verdict is a statement
    about the design and not about the architecture, and the figure names them.

Style matches analysis/make_survival_figures.py and the rest of this project:
the same CVD-safe palette, a marker or hatch on every series so identity never
depends on colour alone, serif type at the manuscript's figure size, and both
formats, because every other figure here ships in both.

None of the four is included in the manuscript, which sits at the venue's hard
page ceiling. All four are rendered so that any can be placed if space is
recovered, and every number they draw is in results/ablation_*.csv.

Usage:
    python3 -I analysis/make_ablation_figures.py <results_dir> <output_dir>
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
from matplotlib.patches import Patch

BLUE = "#0072B2"
VERM = "#D55E00"
GREEN = "#009E73"
PURPLE = "#7A5195"
SAND = "#E69F00"
GREY = "#8c8c8c"
INK = "#1a1a1a"
GRID = "#d9d9d9"
BAND = "#eceff3"

FACTOR_LABEL = {
    "global_skip": "global skip added (parameters matched)",
    "depth_b1_b2": "residual blocks 1 $\\rightarrow$ 2 (+83.5% parameters)",
}
FACTOR_COLOUR = {"global_skip": VERM, "depth_b1_b2": BLUE}
FACTOR_MARKER = {"global_skip": "D", "depth_b1_b2": "o"}

# Verdict -> (colour, hatch, short label) for the matrix panel.
VERDICT_STYLE = {
    "gain": (GREEN, "", "material gain"),
    "gain-immaterial": (GREEN, "////", "gain below margin"),
    "harm": (VERM, "", "material harm"),
    "harm-immaterial": (VERM, "////", "harm below margin"),
    "equivalent": (BLUE, "..", "equivalent"),
    "indeterminate": (GREY, "xx", "indeterminate"),
    "sign-unstable": (PURPLE, "", "sign-unstable"),
}

AXIS_SHORT = {
    "fp32_psnr_image": "FP32 PSNR",
    "int8_psnr_image": "INT8 PSNR",
    "fp32_ssim_image": "FP32 SSIM",
    "int8_ssim_image": "INT8 SSIM",
    "ptq_psnr_image": "PTQ loss, PSNR",
    "ptq_ssim_image": "PTQ loss, SSIM",
    "log_eps_cell": "error floor $\\varepsilon$",
    "latency_SM8450": "latency, SM8450",
    "latency_SM8550": "latency, SM8550",
    "latency_SM8650": "latency, SM8650",
    "latency_SM8750": "latency, SM8750",
    "latency_SM8850": "latency, SM8850",
}
AXIS_ORDER = list(AXIS_SHORT)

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


def panel_letter(ax, letter, dx=-0.19, dy=1.06):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=8,
            fontweight="bold", va="bottom", ha="left", color=INK)


def save(fig, outdir, stem):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), dpi=400)
    print(f"wrote {stem}")


def read_csv(results, name):
    with open(os.path.join(results, name), newline="") as fh:
        return list(csv.DictReader(fh))


def read_json(results, name):
    with open(os.path.join(results, name)) as fh:
        return json.load(fh)


def num(row, key):
    v = row.get(key, "")
    return float(v) if v not in ("", None) else float("nan")


# ---------------------------------------------------------------- figure 1
def fig_ablation_forest(results):
    eff = [r for r in read_csv(results, "ablation_effects.csv")
           if r["family"] == "primary"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), sharey=True)
    for ax, factor in zip(axes, ("global_skip", "depth_b1_b2")):
        rows = {r["axis"]: r for r in eff if r["factor"] == factor}
        ys = np.arange(len(AXIS_ORDER))[::-1]
        ax.axvspan(-1, 1, color=BAND, zorder=0)
        ax.axvline(0, color=GREY, linewidth=0.7, zorder=1)
        for y, axis in zip(ys, AXIS_ORDER):
            r = rows[axis]
            m = num(r, "margin")
            e, lo, hi = (num(r, "effect") / m, num(r, "ci95_low") / m,
                         num(r, "ci95_high") / m)
            # the ablation asks whether a modification helps, so each axis is
            # oriented so that a point to the right favours the modification
            flip = 1.0 if int(r["higher_is_better"]) else -1.0
            e, lo, hi = flip * e, flip * lo, flip * hi
            lo, hi = min(lo, hi), max(lo, hi)
            bound = num(r, "tost_bound") / m
            verd = r["verdict"].split(" ")[0]
            colour = VERDICT_STYLE.get(verd, (GREY, "", ""))[0]
            if r["verdict"].startswith("sign-unstable"):
                colour = PURPLE
            ax.plot([lo, hi], [y, y], color=colour, linewidth=1.2,
                    solid_capstyle="round", zorder=3)
            ax.plot([e], [y], marker=FACTOR_MARKER[factor], markersize=4.2,
                    color=colour, markeredgecolor="white",
                    markeredgewidth=0.4, zorder=4)
            side = 1.0 if e >= 0 else -1.0
            ax.plot([side * bound], [y], marker="|", markersize=5.0,
                    markeredgewidth=0.9, color=colour, alpha=0.85, zorder=3)
        ax.set_yticks(ys)
        ax.set_yticklabels([AXIS_SHORT[a] for a in AXIS_ORDER])
        ax.set_xscale("symlog", linthresh=1.0, linscale=1.1)
        ax.set_xlim(-60, 60)
        ax.set_xticks([-50, -10, -1, 0, 1, 10, 50])
        ax.set_xticklabels(["$-50$", "$-10$", "$-1$", "0", "1", "10", "50"])
        ax.set_xlabel("effect in units of its own decision margin\n"
                      "(right favours the modification)")
        ax.set_title(FACTOR_LABEL[factor], loc="left")
        recessive(ax, axis="x")
        ax.set_ylim(-0.6, len(AXIS_ORDER) - 0.4)
    panel_letter(axes[0], "a", dx=-0.40, dy=1.04)
    panel_letter(axes[1], "b", dx=-0.05, dy=1.04)
    handles = [
        Line2D([], [], color=GREEN, marker="s", linestyle="none",
               markersize=3.6, label="resolved gain"),
        Line2D([], [], color=VERM, marker="s", linestyle="none",
               markersize=3.6, label="resolved harm"),
        Line2D([], [], color=PURPLE, marker="s", linestyle="none",
               markersize=3.6, label="sign-unstable across targets"),
        Line2D([], [], color=BLUE, marker="s", linestyle="none",
               markersize=3.6, label="equivalent"),
        Line2D([], [], color=GREY, marker="s", linestyle="none",
               markersize=3.6, label="indeterminate"),
        Line2D([], [], color=INK, marker="|", linestyle="none",
               markersize=5, markeredgewidth=0.9,
               label="equivalence bound"),
    ]
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False,
               handletextpad=0.4, columnspacing=1.1, borderpad=0.1,
               bbox_to_anchor=(0.5, -0.005))
    return fig, "fig_ablation_forest"


# ---------------------------------------------------------------- figure 2
def fig_ablation_verdicts(results):
    eff = [r for r in read_csv(results, "ablation_effects.csv")
           if r["family"] == "primary"]
    single = read_csv(results, "ablation_single_shot_risk.csv")
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.9),
                             gridspec_kw={"height_ratios": [1.35, 1.0]})

    ax = axes[0]
    factors = ["global_skip", "depth_b1_b2"]
    for i, factor in enumerate(factors):
        rows = {r["axis"]: r for r in eff if r["factor"] == factor}
        for j, axis in enumerate(AXIS_ORDER):
            verd = rows[axis]["verdict"]
            key = ("sign-unstable" if verd.startswith("sign-unstable")
                   else verd.split(" ")[0])
            colour, hatch, _ = VERDICT_STYLE[key]
            ax.add_patch(plt.Rectangle((i - 0.5, j - 0.5), 1, 1,
                                       facecolor=colour, alpha=0.55,
                                       hatch=hatch, edgecolor="white",
                                       linewidth=0.8, zorder=2))
    ax.set_xlim(-0.5, len(factors) - 0.5)
    ax.set_ylim(-0.5, len(AXIS_ORDER) - 0.5)
    ax.set_xticks(range(len(factors)))
    ax.set_xticklabels(["global\nskip", "blocks\n1 $\\rightarrow$ 2"])
    ax.set_yticks(range(len(AXIS_ORDER)))
    ax.set_yticklabels([AXIS_SHORT[a] for a in AXIS_ORDER])
    ax.invert_yaxis()
    ax.set_title("the same modification, read on twelve axes", loc="left")
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0)
    handles = [Patch(facecolor=c, alpha=0.55, hatch=h, edgecolor="white",
                     label=lab)
               for c, h, lab in VERDICT_STYLE.values()]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.03, 1.02),
              frameon=False, handlelength=1.3, handleheight=1.0,
              labelspacing=0.4, borderpad=0.1)
    panel_letter(ax, "a", dx=-0.40, dy=1.02)

    ax = axes[1]
    order = [("fp32_psnr_single_seed", "FP32 PSNR, 1 seed"),
             ("int8_psnr_single_seed", "INT8 PSNR, 1 seed")] + \
            [(f"latency_{soc}_single_job", f"latency {soc}, 1 job")
             for soc in ("SM8450", "SM8550", "SM8650", "SM8750", "SM8850")]
    by = {(r["factor"], r["axis"]): float(r["sign_error_rate_pct"])
          for r in single}
    ys = np.arange(len(order))[::-1]
    h = 0.36
    for k, factor in enumerate(factors):
        vals = [by[(factor, a)] for a, _ in order]
        ax.barh(ys + (0.5 - k) * h, vals, height=h,
                color=FACTOR_COLOUR[factor], alpha=0.85,
                hatch="" if k == 0 else "////", edgecolor="white",
                linewidth=0.4, zorder=3,
                label=("global skip" if k == 0 else "blocks 1 $\\rightarrow$ 2"))
        # a zero bar would otherwise be indistinguishable from a missing one
        for y, v in zip(ys + (0.5 - k) * h, vals):
            if v == 0.0:
                ax.plot([0.0], [y], marker="|", markersize=3.6,
                        markeredgewidth=1.1, color=FACTOR_COLOUR[factor],
                        zorder=4)
    ax.axvline(50, color=GREY, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
    ax.text(50, ys[0] + 0.62, "a coin ", fontsize=6.5, va="bottom",
            ha="right", color=GREY)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for _, lab in order])
    ax.set_xlabel("readings reporting the opposite sign (%)")
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.6, len(order) - 0.15)
    ax.set_title("what one retraining, or one profiling run,\ngets wrong",
                 loc="left")
    recessive(ax, axis="x")
    ax.legend(loc="center right", frameon=False, handletextpad=0.4,
              borderpad=0.1, handlelength=1.3, handleheight=1.0)
    panel_letter(ax, "b", dx=-0.40, dy=1.02)
    fig.tight_layout()
    return fig, "fig_ablation_verdicts"


# ---------------------------------------------------------------- figure 3
def fig_ablation_dose_response(results):
    dr = read_csv(results, "ablation_dose_response.csv")
    meta = read_json(results, "ablation_dose_response.json")
    att = read_csv(results, "ablation_attrition.csv")
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.1))

    # (a) FP32 purchase against what survives the converter
    ax = axes[0]
    style = {"archived_width": (SAND, "s", "width, 16$\\rightarrow$128 ch"),
             "archived_depth": (BLUE, "o", "depth, 2$\\rightarrow$20 blocks")}
    top = 0.0
    for sweep, (colour, marker, label) in style.items():
        xs = [num(r, "fp32_gain_db") for r in dr if r["sweep"] == sweep][1:]
        ys = [num(r, "int8_gain_db") for r in dr if r["sweep"] == sweep][1:]
        ax.plot(xs, ys, marker=marker, markersize=3.4, color=colour,
                linewidth=1.0, markeredgecolor="white", markeredgewidth=0.35,
                label=label, zorder=3)
        top = max(top, max(xs))
    lim = top * 1.12
    ax.plot([0, lim], [0, lim], color=GREY, linewidth=0.8,
            linestyle=(0, (3, 2)), zorder=2)
    ax.text(lim * 0.60, lim * 0.66, "full retention", fontsize=6.5,
            va="bottom", ha="center", rotation=38, rotation_mode="anchor",
            color=GREY)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("FP32 PSNR bought (dB)")
    ax.set_ylabel("INT8 PSNR kept (dB)")
    ax.set_title("capacity buys FP32 quality the\nconverter does not deliver",
                 loc="left")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.4,
              borderpad=0.1)
    recessive(ax, axis="both")
    panel_letter(ax, "a")

    # (b) the parameter-matched nested-skip sweep
    ax = axes[1]
    sk = [r for r in dr if r["sweep"] == "archived_nested_skip"]
    n = [num(r, "level") for r in sk]
    eps = [num(r, "eps") * 1e6 for r in sk]
    ax.plot(n, eps, marker="^", markersize=3.6, color=VERM, linewidth=1.2,
            markeredgecolor="white", markeredgewidth=0.35, zorder=3)
    g = meta["sweeps"]["archived_nested_skip"]["eps_per_skip_multiplier"]
    grid = np.linspace(min(n), max(n), 50)
    ax.plot(grid, eps[0] * g ** grid, color=GREY, linewidth=0.8,
            linestyle=(0, (3, 2)), zorder=2,
            label=f"${g:.2f}^{{\\,n}}$ per skip")
    ax.set_yscale("log")
    ticks = [t for t in (1, 2, 5, 10, 20, 30, 50, 100, 200, 500)
             if min(eps) / 1.3 <= t <= max(eps) * 1.3]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xticks(n)
    ax.set_xlabel("nested skip connections added")
    ax.set_ylabel("error floor $\\varepsilon$ ($10^{-6}$)")
    ax.set_title("at 143,744 parameters throughout,\nthe floor still rises",
                 loc="left")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.4,
              borderpad=0.1)
    recessive(ax, axis="both")
    panel_letter(ax, "b")

    # (c) Full-frame completion across capacities
    ax = axes[2]
    p = np.array([num(r, "parameters") for r in att])
    rate = np.array([num(r, "completion_rate") for r in att])
    done = np.array([num(r, "full_frame_profiles_completed") for r in att])
    ax.plot(p / 1e6, 100 * rate, marker="o", markersize=3.6, color=PURPLE,
            linestyle="none", markeredgecolor="white", markeredgewidth=0.35,
            zorder=4)
    logit = meta["sweeps"]["archived_capacity_attrition"][
        "logistic_in_log10_parameters"]
    grid = np.logspace(np.log10(p.min() * 0.75), np.log10(p.max() * 1.1), 200)
    eta = logit["intercept"] + logit["slope"] * np.log10(grid)
    ax.plot(grid / 1e6, 100 / (1 + np.exp(-eta)), color=GREY, linewidth=0.9,
            linestyle=(0, (3, 2)), zorder=2)
    mid = meta["sweeps"]["archived_capacity_attrition"][
        "parameters_at_half_completion"]
    if mid:
        ax.axvline(mid / 1e6, color=VERM, linewidth=0.7, zorder=3)
        ax.text(mid / 1e6 * 1.08, 112, f"{mid / 1e6:.2f} M", fontsize=6.5,
                va="top", ha="left", color=VERM)
    for xi, yi, di in zip(p / 1e6, 100 * rate, done):
        ax.text(xi * 1.07, yi + 6, f"{int(di)}/5", fontsize=6.5, ha="left",
                va="bottom", color=INK)
    ax.set_xscale("log")
    xticks = [t for t in (1, 2, 5, 10, 20)
              if p.min() / 1.6e6 <= t <= p.max() * 1.3 / 1e6]
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t) for t in xticks])
    ax.minorticks_off()
    ax.set_xlabel("parameters (millions)")
    ax.set_ylabel("full-frame profiles\ncompleted (%)")
    ax.set_ylim(-8, 118)
    ax.set_title("Full-frame profiling completion\nby model capacity",
                 loc="left")
    recessive(ax, axis="both")
    panel_letter(ax, "c")
    fig.tight_layout()
    return fig, "fig_ablation_dose_response"


# ---------------------------------------------------------------- figure 4
def fig_ablation_power(results):
    pw = read_csv(results, "ablation_power.csv")
    keep = [r for r in pw if r["axis"] in AXIS_SHORT]
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    lim_lo, lim_hi = 1e-5, 3e2
    ax.fill_between([lim_lo, lim_hi], [lim_lo, lim_hi], [lim_hi, lim_hi],
                    color=BAND, zorder=0)
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], color=GREY, linewidth=0.8,
            linestyle=(0, (3, 2)), zorder=2)
    missed = {}
    for factor in ("global_skip", "depth_b1_b2"):
        rows = [r for r in keep if r["factor"] == factor]
        x = [abs(num(r, "observed_effect")) for r in rows]
        y = [num(r, "mde80") for r in rows]
        ax.plot(x, y, marker=FACTOR_MARKER[factor], markersize=4.0,
                linestyle="none", color=FACTOR_COLOUR[factor],
                markeredgecolor="white", markeredgewidth=0.4,
                label=FACTOR_LABEL[factor].split(" (")[0], zorder=4)
        for r, xi, yi in zip(rows, x, y):
            if r["detectable"] == "0":
                missed.setdefault(r["axis"], []).append((xi, yi))

    # an axis undetectable for both factors is named once, with a leader to
    # each of its points, so the two labels cannot collide
    for k, (axis, pts) in enumerate(
            sorted(missed.items(), key=lambda kv: -max(p[1] for p in kv[1]))):
        anchor = max(pts, key=lambda p: p[1])
        for pt in pts:
            ax.annotate(AXIS_SHORT[axis] if pt is anchor else "", pt,
                        textcoords="offset points", xytext=(16, 14 + 18 * k),
                        ha="left", va="bottom", fontsize=6.5, color=INK,
                        zorder=5,
                        arrowprops=dict(arrowstyle="-", linewidth=0.5,
                                        color=GREY, shrinkA=1, shrinkB=2))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel("observed effect, in the axis's own units")
    ax.set_ylabel("smallest effect the sample could\ndetect at 80% power")
    ax.text(1.6e-5, 1.6e2, "above the line: the verdict is a\n"
                           "statement about the design", fontsize=6.5,
            va="top", ha="left", color=GREY)
    ax.set_title("what this ablation could, and could not, see", loc="left")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.4,
              borderpad=0.1)
    recessive(ax, axis="both")
    fig.tight_layout()
    return fig, "fig_ablation_power"


BUILDERS = (fig_ablation_forest, fig_ablation_verdicts,
            fig_ablation_dose_response, fig_ablation_power)


def main(results, outdir):
    os.makedirs(outdir, exist_ok=True)
    for builder in BUILDERS:
        fig, stem = builder(results)
        save(fig, outdir, stem)
        plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} <results_dir> <output_dir>")
    main(sys.argv[1], sys.argv[2])
