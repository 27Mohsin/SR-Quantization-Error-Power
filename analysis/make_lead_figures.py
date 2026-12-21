#!/usr/bin/env python3
"""The two composite figures that open and close the deployment argument.

Figures produced
----------------
fig_deployment_inversion.(pdf|png)
    The paper's lead figure, in four panels across one row.
    (a) every pairwise latency contrast of the two controlled modifications on
    all five targets, as a per cent difference with its Welch interval, so the
    parameter-matched global skip is seen to be resolved with opposite signs on
    different silicon; (b) the mean latency of the four configurations across
    the five generations, which is where that reversal comes from; (c) the
    share of single-run readings of each cell that report the opposite sign to
    the ten-job estimate, enumerated over the shipped grid; (d) the compiled
    cycle ratio against the audited difference, the forecast that costs no
    device time.

fig_deployment_budget.(pdf|png)
    The deployment budget in four panels across one row, replacing the separate
    operator-share and reconstruction-cost figures of earlier drafts.
    (a) operator-class share of profiled operator time per configuration;
    (b) cycles per output pixel for the operator that writes the output tensor
    and the two that make one pass over it; (c) four deployment costs as power
    laws in parameter count; (d) the generational compiled-cycle gain by
    operator class against each class's share of the cycle budget.

fig_inversion_floor.(pdf|png)
    The FP32-to-INT8 inversion and its explanation, in four panels across one
    row, replacing the separate ranking and error-floor floats of earlier
    drafts. (a) the rank of the four configurations in each precision;
    (b) every pairwise contrast in both precisions, with the sign changes
    marked; (c) per-image quantization loss against per-image FP32 PSNR, with
    the one-parameter floor law drawn through each configuration; (d) the same
    floor recovered independently from three evaluation sets whose PSNR scales
    differ by 5.4 dB.

Style matches analysis/make_new_figures.py: the same CVD-safe categorical
palette, a marker or hatch on every series so identity never depends on colour
alone, and serif type at the manuscript's figure size.

Usage:
    python3 -I analysis/make_lead_figures.py <results_dir> <output_dir> <project_root>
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
SOCS = ["SM8450", "SM8550", "SM8650", "SM8750", "SM8850"]
SHORT = [s.replace("SM", "") for s in SOCS]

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


def load_csv(results, name):
    with open(os.path.join(results, name)) as fh:
        return list(csv.DictReader(fh))


def load_json(results, name):
    with open(os.path.join(results, name)) as fh:
        return json.load(fh)


# --------------------------------------------------------------- lead figure
def fig_inversion(results, outdir):
    rj = load_csv(results, "repeated_job_contrasts.csv")
    sr = load_csv(results, "single_run_profiling_cost.csv")
    cf = load_csv(results, "cycle_sign_forecast.csv")

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.18))

    # (a) the contrasts, as a per cent difference with the Welch interval -----
    ax = axes[0]
    contrasts = ["GlobalSkip - Baseline", "B1 - B2"]
    labels = {"GlobalSkip - Baseline": "global skip $-$ baseline",
              "B1 - B2": "B1 $-$ B2"}
    colours = {"GlobalSkip - Baseline": PURPLE, "B1 - B2": BLUE}
    markers = {"GlobalSkip - Baseline": "D", "B1 - B2": "o"}
    x = np.arange(5)
    for ci, c in enumerate(contrasts):
        rows = {r["soc"]: r for r in rj if r["contrast"] == c}
        pct = np.array([float(rows[s]["difference_pct"]) for s in SOCS])
        # the interval is reported in ms; carry it onto the per cent axis
        half = np.array([
            abs(float(rows[s]["ci95_high_ms"]) - float(rows[s]["ci95_low_ms"])) / 2.0
            / max(abs(float(rows[s]["difference_ms"])), 1e-9)
            * abs(pct[i]) for i, s in enumerate(SOCS)])
        res = np.array([int(rows[s]["resolved"]) for s in SOCS], dtype=bool)
        off = (ci - 0.5) * 0.2
        ax.errorbar(x + off, pct, yerr=half, fmt="none", ecolor=colours[c],
                    elinewidth=0.9, capsize=1.8, capthick=0.8, zorder=2)
        ax.plot(x[res] + off, pct[res], markers[c], color=colours[c],
                markersize=4.0, linestyle="-", linewidth=1.0,
                label=labels[c], zorder=3)
        ax.plot(x[~res] + off, pct[~res], markers[c], color="white",
                markeredgecolor=colours[c], markeredgewidth=0.9,
                markersize=4.0, zorder=3)
        ax.plot(x + off, pct, "-", color=colours[c], linewidth=0.9,
                alpha=0.55, zorder=1)
    ax.axhline(0, color=INK, linewidth=0.8, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT)
    ax.set_xlabel("Snapdragon target, oldest to newest")
    ax.set_ylabel("latency difference (%), negative is faster")
    ax.set_title("(a) one change, both signs", loc="left")
    ax.annotate("slower after the change", xy=(0.98, 0.93),
                xycoords="axes fraction", fontsize=5.8, color=GREY, ha="right")
    leg = ax.legend(loc="lower right", frameon=False, handlelength=1.4,
                    borderaxespad=0.4)
    for t in leg.get_texts():
        t.set_fontsize(6.0)
    recessive(ax)

    # (b) where the reversal comes from: absolute latency per generation ------
    ax = axes[1]
    means = {}
    for r in rj:
        a, b = r["contrast"].split(" - ")
        means.setdefault(a, {})[r["soc"]] = float(r["mean_a_ms"])
        means.setdefault(b, {})[r["soc"]] = float(r["mean_b_ms"])
    for m in ["B1", "B2", "Baseline", "GlobalSkip"]:
        y = [means[m][s] for s in SOCS]
        ax.plot(x, y, MODEL_MARKER[m] + "-", color=MODEL_COLOUR[m],
                markersize=3.4, linewidth=1.1, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT)
    ax.set_xlabel("Snapdragon target")
    ax.set_ylabel("mean latency (ms)")
    ax.set_title("(b) the orderings that cross", loc="left")
    leg = ax.legend(loc="upper right", frameon=False, ncol=2,
                    handlelength=1.3, columnspacing=0.8,
                    borderaxespad=0.2, bbox_to_anchor=(1.02, 1.04))
    for t in leg.get_texts():
        t.set_fontsize(6.0)
    recessive(ax)

    # (c) what one profiling run costs ---------------------------------------
    ax = axes[2]
    w = 0.38
    for ci, c in enumerate(contrasts):
        rows = {r["soc"]: r for r in sr if r["contrast"] == c}
        rate = [100 * float(rows[s]["single_run_wrong_sign_rate"]) for s in SOCS]
        res = [int(rows[s]["resolved_by_ten_jobs"]) for s in SOCS]
        ax.bar(x + (ci - 0.5) * w, rate, width=w, color=colours[c],
               edgecolor=colours[c], linewidth=0.6,
               hatch="" if ci == 0 else "///",
               alpha=0.9, label=labels[c], zorder=2)
    unresolved = [i for i, s_ in enumerate(SOCS)
                  if not int({r["soc"]: r for r in sr
                              if r["contrast"] == contrasts[0]}[s_]["resolved_by_ten_jobs"])]
    for i in unresolved:
        ax.annotate("near-tie", xy=(x[i], 55), ha="center", fontsize=5.6,
                    color=GREY)
    ax.axhline(50, color=VERM, linewidth=0.8, linestyle=":", zorder=3)
    ax.annotate("a coin flip", xy=(0.03, 0.90), xycoords="axes fraction",
                fontsize=5.6, color=VERM)
    ax.set_xticks(x)
    ax.set_xticklabels(SHORT)
    ax.set_xlabel("Snapdragon target")
    ax.set_ylabel("single runs with wrong sign (%)")
    ax.set_ylim(0, 60)
    ax.set_title("(c) the cost of one run", loc="left")
    recessive(ax)

    # (d) the forecast that costs no device time -----------------------------
    ax = axes[3]
    ax.axhspan(0, 9, xmin=0.0, xmax=0.5, color=GREY, alpha=0.0)
    ax.add_patch(plt.Rectangle((-10, -20), 10, 20, facecolor=GREEN,
                               alpha=0.09, edgecolor="none", zorder=0))
    ax.add_patch(plt.Rectangle((0, 0), 10, 20, facecolor=GREEN,
                               alpha=0.09, edgecolor="none", zorder=0))
    for c in contrasts:
        rows = [r for r in cf if r["contrast"] == c]
        fo = np.array([float(r["forecast_pct"]) for r in rows])
        au = np.array([float(r["audited_pct"]) for r in rows])
        ax.plot(fo, au, markers[c], color=colours[c], markersize=4.2,
                linestyle="none", label=labels[c], zorder=3)
    lim = np.array([-18.5, 7.5])
    ax.plot(lim, lim, ":", color=GREY, linewidth=0.9, zorder=1)
    ax.axvline(0, color=INK, linewidth=0.8, zorder=2)
    ax.axhline(0, color=INK, linewidth=0.8, zorder=2)
    ax.annotate("sign agrees on\n10 of 10 cells", xy=(-17.5, 5.2),
                fontsize=5.8, color=GREEN, ha="left", va="top")
    ax.annotate("magnitude does not", xy=(6.8, -11.0), fontsize=5.8,
                color=GREY, ha="right")
    ax.set_xlabel("forecast from compiled cycles (%)")
    ax.set_ylabel("audited difference (%)")
    ax.set_xlim(-18.5, 7.5)
    ax.set_ylim(-18.5, 7.5)
    ax.set_title("(d) the sign comes free", loc="left")
    leg = ax.legend(loc="upper left", frameon=False, handlelength=1.0,
                    borderaxespad=0.4, bbox_to_anchor=(0.0, 0.80))
    for t in leg.get_texts():
        t.set_fontsize(6.0)
    recessive(ax, axis="both")

    fig.tight_layout(pad=0.3, w_pad=1.25)
    save(fig, outdir, "fig_deployment_inversion")


# ------------------------------------------------------------- budget figure
def fig_budget(results, outdir):
    oc = load_json(results, "operator_cost_decomposition.json")
    rc = load_csv(results, "reconstruction_cost_floor.csv")
    rcj = load_json(results, "reconstruction_cost_floor.json")
    ml = load_csv(results, "deployment_memory_and_load.csv")
    ex = load_csv(results, "deployment_cost_exponents.csv")

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.18))

    # (a) operator-class share of profiled operator time ---------------------
    ax = axes[0]
    models = ["B1", "B2", "Baseline", "GlobalSkip"]
    classes = [("resize", "bilinear resize", VERM, ""),
               ("elementwise", "element-wise", SAND, "..."),
               ("layout", "layout", GREEN, "///"),
               ("convolution", "convolution", BLUE, "xxx")]
    per = oc["per_model_class_shares"]
    bottom = np.zeros(len(models))
    xs = np.arange(len(models))
    for key, lab, col, hatch in classes:
        vals = np.array([per[m][key] for m in models])
        ax.bar(xs, vals, bottom=bottom, width=0.62, color=col, hatch=hatch,
               edgecolor="white", linewidth=0.5, label=lab, zorder=2)
        bottom += vals
    ax.set_xticks(xs)
    ax.set_xticklabels(["B1", "B2", "Base", "Skip"])
    ax.set_ylabel("share of profiled operator time (%)")
    ax.set_title("(a) where the time goes", loc="left")
    ax.set_ylim(0, 100)
    leg = ax.legend(loc="lower left", frameon=False, ncol=2, handlelength=1.1,
                    columnspacing=0.7, bbox_to_anchor=(-0.02, -0.02))
    for t in leg.get_texts():
        t.set_fontsize(5.6)
    recessive(ax)

    # (b) cycles per output pixel for the three operators that write it ------
    ax = axes[1]
    socs = [r["soc"] for r in rc]
    xs = np.arange(len(socs))
    w = 0.26
    series = [("resize_cycles_per_output_pixel", "bilinear resize", VERM, ""),
              ("clip_relu_cycles_per_output_pixel", "output clip", GREEN, "///"),
              ("exit_add_cycles_per_output_pixel", "exit add", BLUE, "xxx")]
    for i, (key, lab, col, hatch) in enumerate(series):
        vals = [float(r[key]) for r in rc]
        ax.bar(xs + (i - 1) * w, vals, width=w, color=col, hatch=hatch,
               edgecolor="white", linewidth=0.4, label=lab, zorder=2)
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([s.replace("SM", "") for s in socs])
    ax.set_xlabel("Snapdragon target")
    ax.set_ylabel("cycles per output pixel")
    lo, hi = rcj["resize_over_exit_add_range"]
    ax.set_title("(b) %.0f$-$%.0f$\\times$ one tensor pass" % (lo, hi), loc="left")
    leg = ax.legend(loc="upper right", frameon=False, handlelength=1.1,
                    borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_fontsize(5.8)
    recessive(ax)

    # (c) four deployment costs as power laws in parameter count -------------
    ax = axes[2]
    rows = {r["model"]: r for r in ml}
    p = np.array([float(rows[m]["params"]) for m in models])
    base = float(rows["B1"]["params"])
    costs = [("latency_sm8650_ms", "latency", BLUE, "o"),
             ("inference_peak_mib", "inference peak mem.", GREEN, "s"),
             ("first_load_peak_mib", "first-load peak mem.", PURPLE, "D"),
             ("first_load_s", "first-load time", VERM, "^")]
    expo = {r["cost"]: float(r["exponent_in_parameter_count"]) for r in ex}
    key_for = {"latency_sm8650_ms": "latency_sm8650_ms",
               "inference_peak_mib": "inference_peak_memory",
               "first_load_peak_mib": "first_load_peak_memory",
               "first_load_s": "first_load_time"}
    order = np.argsort(p)
    for key, lab, col, mk in costs:
        v = np.array([float(rows[m][key]) for m in models])
        v = v / float(rows["B1"][key])
        ax.plot(p[order] / base, v[order], mk, color=col, markersize=3.6,
                linestyle="none", zorder=3)
        g = np.linspace(1.0, p.max() / base, 60)
        a = expo[key_for[key]]
        ax.plot(g, g ** a, "-", color=col, linewidth=1.0,
                label=r"%s, $N^{%.2f}$" % (lab, a), zorder=2)
    g = np.linspace(1.0, p.max() / base, 60)
    ax.plot(g, g, ":", color=GREY, linewidth=0.9, label="proportional", zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import NullLocator, FixedLocator, FixedFormatter
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_locator(FixedLocator([1, 2, 4, 6.85]))
    ax.xaxis.set_major_formatter(FixedFormatter(["1", "2", "4", "6.9"]))
    ax.yaxis.set_major_locator(FixedLocator([1, 1.25, 1.5, 2.0]))
    ax.yaxis.set_major_formatter(FixedFormatter(["1.0", "1.25", "1.5", "2.0"]))
    ax.set_ylim(0.95, 2.6)
    ax.set_xlabel("parameter count, relative to B1")
    ax.set_ylabel("cost, relative to B1")
    ax.set_title("(c) four costs, four exponents", loc="left")
    leg = ax.legend(loc="upper left", frameon=False, handlelength=1.2,
                    borderaxespad=0.2, labelspacing=0.25)
    for t in leg.get_texts():
        t.set_fontsize(5.5)
    recessive(ax, axis="both")

    # (d) the generational gain, by operator class ---------------------------
    ax = axes[3]
    cls = rcj["generational_cycle_by_class"]
    palette = {"Bilinear resize": VERM, "Element-wise": SAND,
               "Convolution": BLUE, "Layout": GREEN}
    mark = {"Bilinear resize": "D", "Element-wise": "o",
            "Convolution": "s", "Layout": "^"}
    for c in cls:
        name = c["operator_class"]
        share = 100 * c["share_of_cycles_oldest_target"]
        gain = c["compiled_cycle_ratio_oldest_over_newest"]
        ax.plot(share, gain, mark.get(name, "o"),
                color=palette.get(name, GREY), markersize=5.0, zorder=3)
        ax.annotate(name, xy=(share, gain), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=5.6,
                    color=palette.get(name, GREY))
    ax.axhline(1.0, color=INK, linewidth=0.8, zorder=2)
    ax.annotate("no gain", xy=(0.62, 0.995), xycoords=("axes fraction", "data"),
                fontsize=5.6, color=GREY, va="top")
    ax.set_xlabel("share of cycle budget, oldest target (%)")
    ax.set_ylabel("compiled cycles, oldest / newest")
    ax.set_title("(d) the gain missed the big class", loc="left")
    ax.set_xlim(-4, 72)
    ax.set_ylim(0.55, 2.85)
    recessive(ax, axis="both")

    fig.tight_layout(pad=0.3, w_pad=1.25)
    save(fig, outdir, "fig_deployment_budget")


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    results, outdir, root = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(outdir, exist_ok=True)
    fig_inversion(results, outdir)
    fig_budget(results, outdir)
    fig_inversion_floor(results, outdir, root)




# ------------------------------------------- merged inversion-and-floor strip
def fig_inversion_floor(results, outdir, root):
    """The inversion and its explanation, as one four-panel row.

    Replaces the separate fig_ranking_inversion and fig_ptq_noise_floor floats
    of earlier drafts; the two panels those figures carried beyond this one
    (the perceptual view of the inversion and the archived nested-skip sweep on
    the scale-free axis) move to the supplementary material.
    """
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import common_io as io  # noqa: E402

    ri = load_json(results, "ranking_inversion.json")
    nf = load_json(results, "ptq_noise_floor.json")
    data = io.load_div2k_per_image(root)

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.15),
                             gridspec_kw={"width_ratios": [0.92, 1.26, 1.0, 1.0]})

    # (a) the ranking, FP32 against INT8 -------------------------------------
    ax = axes[0]
    ranks = ri["rank_agreement"]["rank_fp32_then_int8"]
    for m in io.MODEL_ORDER:
        r_fp, r_i8 = ranks[m]
        ax.plot([0, 1], [r_fp, r_i8], color=MODEL_COLOUR[m], lw=1.5,
                marker=MODEL_MARKER[m], ms=4.0, zorder=3)
        ax.annotate(m, xy=(1, r_i8), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=6.3, color=MODEL_COLOUR[m])
    ax.set_xlim(-0.08, 1.55)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["FP32", "INT8"])
    ax.set_yticks([1, 2, 3, 4])
    ax.set_ylabel("rank by mean PSNR")
    ax.invert_yaxis()
    tau = ri["rank_agreement"]["kendall_tau"]
    ax.set_title("(a) ranking: Kendall $\\tau=%.2f$" % tau, loc="left")
    recessive(ax)

    # (b) every contrast in both precisions ----------------------------------
    ax = axes[1]
    pairs = list(ri["pairwise_contrasts"].keys())
    y = np.arange(len(pairs))[::-1]
    for yi, p in zip(y, pairs):
        c = ri["pairwise_contrasts"][p]
        a, b = c["fp32"]["mean_difference_db"], c["int8"]["mean_difference_db"]
        flipped = np.sign(a) != np.sign(b)
        ax.plot([a, b], [yi, yi], color=VERM if flipped else GREY,
                lw=1.1, zorder=2, alpha=0.9)
        ax.plot(a, yi, "o", ms=3.4, color=BLUE, zorder=3)
        ax.plot(b, yi, "s", ms=3.4, color=VERM if flipped else GREEN, zorder=3)
    ax.axvline(0, color="#5a5a5a", lw=0.8, ls=":", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([p.replace("GlobalSkip", "Skip").replace("Baseline", "Base")
                        for p in pairs], fontsize=6.2)
    ax.set_xlabel("mean paired PSNR difference, 100 images (dB)")
    s = ri["summary"]
    ax.set_title("(b) %d of 6 sign changes" % s["sign_changes"], loc="left")
    handles = [Line2D([], [], color=BLUE, marker="o", ms=3.2, ls="none", label="FP32"),
               Line2D([], [], color=GREEN, marker="s", ms=3.2, ls="none", label="INT8"),
               Line2D([], [], color=VERM, marker="s", ms=3.2, ls="-", lw=1.1,
                      label="sign change")]
    leg = ax.legend(handles=handles, frameon=False, loc="upper left",
                    handlelength=1.3, labelspacing=0.18, borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_fontsize(5.8)
    recessive(ax)

    # (c) the law itself ------------------------------------------------------
    ax = axes[2]
    grid = np.linspace(21.5, 38.5, 200)
    for m in io.MODEL_ORDER:
        d = data[m]
        ax.plot(d["fp32_psnr"], d["psnr_drop"], MODEL_MARKER[m], ms=1.8,
                mfc="none", mew=0.55, color=MODEL_COLOUR[m], alpha=0.85,
                linestyle="none", zorder=3)
        eps = nf["locked_div2k_per_image_fit"][m]["eps"]
        ax.plot(grid, 10 * np.log10(1 + eps * 10 ** (grid / 10)),
                color=MODEL_COLOUR[m], lw=1.1, zorder=4)
    ax.set_xlabel("FP32 PSNR of the image (dB)")
    ax.set_ylabel("FP32$\\rightarrow$INT8 loss (dB)")
    r2 = [nf["locked_div2k_per_image_fit"][m]["r2"] for m in io.MODEL_ORDER]
    ax.set_title("(c) one floor per graph, $R^2$ %.2f$-$%.2f"
                 % (min(r2), max(r2)), loc="left")
    handles = [Line2D([], [], color=MODEL_COLOUR[m], marker=MODEL_MARKER[m],
                      ms=2.6, mfc="none", lw=1.1, label=m) for m in io.MODEL_ORDER]
    leg = ax.legend(handles=handles, frameon=False, loc="upper right",
                    handlelength=1.3, labelspacing=0.18, borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_fontsize(5.8)
    recessive(ax)

    # (d) the same floor from three PSNR scales -------------------------------
    ax = axes[3]
    sets = ["DIV2K", "Set5", "Urban100"]
    width = 0.26
    pos = np.arange(len(io.MODEL_ORDER))
    hatches = ["", "///", "..."]
    inv = nf["cross_dataset_invariance"]
    for k, ds in enumerate(sets):
        vals = [inv[m][ds]["eps"] * 1e6 for m in io.MODEL_ORDER]
        ax.bar(pos + (k - 1) * width, vals, width * 0.92, color=SAND,
               edgecolor="white", linewidth=0.7, hatch=hatches[k], zorder=3)
    ax.set_xticks(pos)
    ax.set_xticklabels(["B1", "B2", "Base", "Skip"])
    ax.set_ylabel("error floor $\\varepsilon$ ($\\times 10^{-6}$)")
    rng = [inv[m]["drop_ratio_set5_over_urban100"] for m in io.MODEL_ORDER]
    eps_rng = [inv[m]["eps_ratio_set5_over_urban100"] for m in io.MODEL_ORDER]
    ax.set_title("(d) dB loss %.1f$-$%.1f$\\times$, $\\varepsilon$ %.2f$-$%.2f$\\times$"
                 % (min(rng), max(rng), min(eps_rng), max(eps_rng)), loc="left")
    hb = [plt.Rectangle((0, 0), 1, 1, facecolor=SAND, edgecolor="white",
                        hatch=hatches[k], label=ds) for k, ds in enumerate(sets)]
    leg = ax.legend(handles=hb, frameon=False, loc="upper left",
                    handlelength=1.2, labelspacing=0.18, borderaxespad=0.2)
    for t in leg.get_texts():
        t.set_fontsize(5.8)
    ax.set_ylim(0, max(inv[m]["DIV2K"]["eps"] for m in io.MODEL_ORDER) * 1e6 * 1.42)
    recessive(ax)

    fig.tight_layout(pad=0.3, w_pad=1.25)
    save(fig, outdir, "fig_inversion_floor")

if __name__ == "__main__":
    main()
