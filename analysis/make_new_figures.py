#!/usr/bin/env python3
"""Figures for the analyses added to the TCSVT manuscript.

Figures produced
----------------
fig_ptq_noise_floor.(pdf|png)
    (a) per-image post-training-quantization loss against FP32 PSNR for the
    four fresh configurations, with the one-parameter error-floor law drawn
    through each; (b) the fitted error floor recovered independently from
    three evaluation sets whose PSNR scales differ by 5.4 dB, beside the dB
    loss measured on the same sets; (c) the archived nested-skip sweep on the
    scale-free axis.

fig_ranking_inversion.(pdf|png)
    (a) rank of the four configurations in FP32 and in INT8 under the locked
    protocol; (b) every pairwise contrast in FP32 and in INT8, with the sign
    changes marked.

fig_deployment_budget.(pdf|png)
    (a) operator-class share of profiled operator time per configuration;
    (b) four deployment costs as power laws in parameter count; (c) pairwise
    latency ratio across five Snapdragon generations.

fig_perceptual_ptq.(pdf|png)
    (a) perceptual quantization loss on adapted Set5 with the three seeds
    shown individually; (b) the spread of FP32 and INT8 perceptual quality
    across the four configurations, against the seed-level noise.

Style matches analysis/make_figures.py: the same CVD-safe categorical palette,
a marker or hatch on every series so identity never depends on colour alone,
and serif type at the manuscript's figure size.

Usage:
    python3 -I analysis/make_new_figures.py <results_dir> <output_dir> <project_root>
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


# ------------------------------------------------------------------ figure 1
def fig_noise_floor(results, outdir, root):
    nf = json.load(open(os.path.join(results, "ptq_noise_floor.json")))
    data = io.load_div2k_per_image(root)
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.85))

    # (a) the law itself
    ax = axes[0]
    grid = np.linspace(21.5, 38.5, 200)
    for m in io.MODEL_ORDER:
        d = data[m]
        ax.plot(d["fp32_psnr"], d["psnr_drop"], MODEL_MARKER[m], ms=1.9,
                mfc="none", mew=0.55, color=MODEL_COLOUR[m], alpha=0.85,
                linestyle="none", zorder=3)
        eps = nf["locked_div2k_per_image_fit"][m]["eps"]
        ax.plot(grid, 10 * np.log10(1 + eps * 10 ** (grid / 10)),
                color=MODEL_COLOUR[m], lw=1.1, zorder=4)
    ax.set_xlabel("FP32 PSNR of the image (dB)")
    ax.set_ylabel(r"FP32$\rightarrow$INT8 loss (dB)")
    ax.set_title("(a) One error floor per graph", loc="left")
    r2 = [nf["locked_div2k_per_image_fit"][m]["r2"] for m in io.MODEL_ORDER]
    ax.annotate(f"$R^2$ {min(r2):.2f}$-${max(r2):.2f}", xy=(0.03, 0.94),
                xycoords="axes fraction", va="top", fontsize=6)
    handles = [Line2D([], [], color=MODEL_COLOUR[m], marker=MODEL_MARKER[m],
                      ms=2.6, mfc="none", lw=1.1, label=m) for m in io.MODEL_ORDER]
    ax.legend(handles=handles, frameon=False, loc="upper left",
              bbox_to_anchor=(0.0, 0.88), handlelength=1.4, labelspacing=0.18,
              borderaxespad=0.1, handletextpad=0.4, fontsize=5.9)
    recessive(ax)

    # (b) invariance: eps and dB loss from three evaluation sets
    ax = axes[1]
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
    ax.set_xticklabels(io.MODEL_ORDER, rotation=16, ha="right")
    ax.set_ylabel(r"error floor $\varepsilon$ ($\times 10^{-6}$)")
    ax.set_title("(b) Same floor, three PSNR scales", loc="left", pad=11)
    rng = [inv[m]["drop_ratio_set5_over_urban100"] for m in io.MODEL_ORDER]
    eps_rng = [inv[m]["eps_ratio_set5_over_urban100"] for m in io.MODEL_ORDER]
    ax.annotate(f"Set5 over Urban100:  dB loss {min(rng):.1f}$-${max(rng):.1f}$\\times$,"
                f"  $\\varepsilon$ {min(eps_rng):.2f}$-${max(eps_rng):.2f}$\\times$",
                xy=(0.0, 1.0), xycoords="axes fraction", va="bottom", fontsize=5.9)
    hb = [plt.Rectangle((0, 0), 1, 1, facecolor=SAND, edgecolor="white",
                        hatch=hatches[k], label=ds) for k, ds in enumerate(sets)]
    ax.legend(handles=hb, frameon=False, loc="upper left", handlelength=1.2,
              labelspacing=0.18, borderaxespad=0.1, fontsize=5.9)
    ax.set_ylim(0, max(inv[m]["DIV2K"]["eps"] for m in io.MODEL_ORDER) * 1e6 * 1.45)
    recessive(ax)

    # (c) archived nested skips, scale-free
    ax = axes[2]
    sk = nf["archived_nested_skip_scale_free"]
    cfgs = io.ARCHIVED_SKIP["configs"]
    x = np.arange(len(cfgs))
    archived = [sk[c]["archived_drop_db"] for c in cfgs]
    implied = [sk[c]["implied_drop_at_locked_scale_db"] for c in cfgs]
    ax.bar(x - 0.19, archived, 0.36, color=GREY, edgecolor="white",
           linewidth=0.7, label="as measured, 33 dB scale", zorder=3)
    ax.bar(x + 0.19, implied, 0.36, color=GREEN, edgecolor="white",
           linewidth=0.7, hatch="///", label="same $\\varepsilon$, 29 dB scale", zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(cfgs)
    ax.set_xlabel("Nested skip configuration")
    ax.set_ylabel(r"FP32$\rightarrow$INT8 loss (dB)")
    ax.set_title("(c) The scale, not the finding", loc="left")
    ax.legend(frameon=False, loc="upper left", handlelength=1.2,
              labelspacing=0.18, borderaxespad=0.1, fontsize=5.9)
    s = sk["_summary"]
    ax.annotate(f"C3/C0: {s['drop_ratio_C3_over_C0']:.1f}$\\times$ in dB,\n"
                f"{s['eps_ratio_C3_over_C0']:.1f}$\\times$ in error power",
                xy=(0.04, 0.62), xycoords="axes fraction", ha="left",
                va="top", fontsize=5.9)
    recessive(ax)

    fig.tight_layout(pad=0.3, w_pad=1.3)
    save(fig, outdir, "fig_ptq_noise_floor")


# ------------------------------------------------------------------ figure 2
def fig_ranking(results, outdir):
    ri = json.load(open(os.path.join(results, "ranking_inversion.json")))
    pp = json.load(open(os.path.join(results, "perceptual_ptq.json")))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.95),
                             gridspec_kw={"width_ratios": [1.0, 1.25, 0.8]})

    # (a) rank slope chart
    ax = axes[0]
    ranks = ri["rank_agreement"]["rank_fp32_then_int8"]
    for m in io.MODEL_ORDER:
        r_fp, r_i8 = ranks[m]
        ax.plot([0, 1], [r_fp, r_i8], color=MODEL_COLOUR[m], lw=1.5,
                marker=MODEL_MARKER[m], ms=4.2, zorder=3)
        ax.annotate(m, xy=(1, r_i8), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=6.3, color=MODEL_COLOUR[m])
    ax.set_xlim(-0.08, 1.42)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["FP32", "INT8"])
    ax.set_yticks([1, 2, 3, 4])
    ax.set_ylabel("Rank by mean PSNR")
    ax.invert_yaxis()
    tau = ri["rank_agreement"]["kendall_tau"]
    ax.set_title(f"(a) Ranking, locked protocol: Kendall $\\tau={tau:.2f}$", loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    # (b) every contrast, FP32 and INT8
    ax = axes[1]
    pairs = list(ri["pairwise_contrasts"].keys())
    y = np.arange(len(pairs))[::-1]
    for yi, p in zip(y, pairs):
        c = ri["pairwise_contrasts"][p]
        a, b = c["fp32"]["mean_difference_db"], c["int8"]["mean_difference_db"]
        flipped = np.sign(a) != np.sign(b)
        ax.plot([a, b], [yi, yi], color=VERM if flipped else GREY,
                lw=1.1, zorder=2, alpha=0.9)
        ax.plot(a, yi, "o", ms=3.6, color=BLUE, zorder=3)
        ax.plot(b, yi, "s", ms=3.6, color=VERM if flipped else GREEN, zorder=3)
    ax.axvline(0, color="#5a5a5a", lw=0.8, ls=":", zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([p.replace("GlobalSkip", "Skip").replace("Baseline", "Base")
                        for p in pairs], fontsize=6.2)
    ax.set_xlabel("Mean paired PSNR difference over 100 images (dB)")
    s = ri["summary"]
    ax.set_title(f"(b) {s['significant_in_fp32']}/6 resolved in FP32, "
                 f"{s['significant_in_int8']}/6 in INT8, "
                 f"{s['sign_changes']} sign changes", loc="left")
    handles = [Line2D([], [], color=BLUE, marker="o", ms=3.4, ls="none", label="FP32"),
               Line2D([], [], color=GREEN, marker="s", ms=3.4, ls="none", label="INT8"),
               Line2D([], [], color=VERM, marker="s", ms=3.4, ls="-", lw=1.1,
                      label="sign change")]
    ax.legend(handles=handles, frameon=False, loc="upper left", handlelength=1.4,
              labelspacing=0.2, borderaxespad=0.2, fontsize=6)
    ax.set_ylim(-0.7, len(pairs) - 0.1)
    recessive(ax, axis="x")

    # (c) the same inversion seen perceptually, at seed level
    ax = axes[2]
    d = pp["per_dataset"]["Set5"]
    pos = np.arange(len(io.MODEL_ORDER))
    means = [d["mean_dlpips"][m] for m in io.MODEL_ORDER]
    ax.bar(pos, means, 0.62, color=[MODEL_COLOUR[m] for m in io.MODEL_ORDER],
           edgecolor="white", linewidth=0.7, zorder=3)
    for i, m in enumerate(io.MODEL_ORDER):
        ax.plot([i] * 3, d["per_seed_dlpips"][m], "o", ms=2.2, mfc="white",
                mec=INK, mew=0.6, zorder=4)
    ax.set_xticks(pos)
    ax.set_xticklabels(["B1", "B2", "Base", "Skip"], fontsize=6.2)
    ax.set_ylabel(r"$\Delta$LPIPS from INT8")
    ax.set_title("(c) Set5, three seeds", loc="left")
    recessive(ax)

    fig.tight_layout(pad=0.3, w_pad=1.5)
    save(fig, outdir, "fig_ranking_inversion")


# ------------------------------------------------------------------ figure 3
def fig_deployment(results, outdir):
    dc = json.load(open(os.path.join(results, "deployment_cost_scaling.json")))
    oc = json.load(open(os.path.join(results, "operator_cost_decomposition.json")))
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 1.9))

    # (a) operator-class share
    ax = axes[0]
    classes = ["convolution", "resize", "elementwise", "layout"]
    labels = ["convolution", "bilinear resize", "element-wise", "layout"]
    colours = [BLUE, VERM, GREEN, SAND]
    hatches = ["", "///", "", "..."]
    pos = np.arange(len(io.MODEL_ORDER))
    bottom = np.zeros(len(io.MODEL_ORDER))
    for cls, lab, col, hat in zip(classes, labels, colours, hatches):
        vals = np.array([oc["per_model_class_shares"][m][cls] for m in io.MODEL_ORDER])
        ax.bar(pos, vals, 0.62, bottom=bottom, color=col, edgecolor="white",
               linewidth=0.7, hatch=hat, label=lab, zorder=3)
        bottom += vals
    ax.set_xticks(pos)
    ax.set_xticklabels(io.MODEL_ORDER, rotation=16, ha="right")
    ax.set_ylabel("Share of profiled operator time (%)")
    ax.set_title("(a) Where the operator time goes", loc="left")
    ax.legend(frameon=False, loc="upper center", ncol=2, handlelength=1.1,
              columnspacing=0.8, labelspacing=0.14, borderaxespad=0.1, fontsize=5.7)
    ax.set_ylim(0, 142)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    recessive(ax)

    # (b) deployment costs as power laws in parameter count
    ax = axes[1]
    mem = dc["memory_and_load"]["per_model"]
    pl = dc["memory_and_load"]["power_laws"]
    models = ["B1", "B2", "Baseline"]
    params = np.array([io.PARAMS[m] for m in models], dtype=float)
    series = [
        ("latency", "latency_sm8650_ms", BLUE, "o", "latency_sm8650_ms"),
        ("inference peak", "inference_peak_mib", VERM, "s", "inference_peak_memory"),
        ("first-load peak", "first_load_peak_mib", GREEN, "^", "first_load_peak_memory"),
        ("first-load time", "first_load_s", PURPLE, "D", "first_load_time"),
    ]
    for name, key, col, mk, plkey in series:
        vals = np.array([mem[m][key] for m in models], dtype=float)
        norm = vals / vals[0]
        ax.plot(params / params[0], norm, marker=mk, ms=3.4, color=col,
                label=f"{name} ($\\propto N^{{{pl[plkey]['exponent_in_parameter_count']:.2f}}}$)",
                zorder=3)
    ax.plot([1, params[-1] / params[0]], [1, params[-1] / params[0]],
            color="#5a5a5a", lw=0.8, ls=":", zorder=2, label="proportional")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ratio_max = params[-1] / params[0]
    ax.set_xticks([1, 2, ratio_max])
    ax.set_xticklabels(["1", "2", f"{ratio_max:.1f}"])
    ax.set_xticks([], minor=True)
    ax.set_yticks([1, 2, 4, 7])
    ax.set_yticklabels(["1", "2", "4", "7"])
    ax.set_yticks([], minor=True)
    ax.set_xlabel("Parameter count, relative to B1")
    ax.set_ylabel("Cost, relative to B1")
    ax.set_title("(b) Four costs, four exponents", loc="left")
    ax.legend(frameon=False, loc="upper left", handlelength=1.3,
              labelspacing=0.16, borderaxespad=0.1, fontsize=5.7)
    recessive(ax)

    # (c) pair latency ratio across generations
    ax = axes[2]
    drift = dc["device_generation_transfer"]["pair_ratio_drift"]
    x = np.arange(len(io.SOCS))
    styles = {"B1/Baseline": (BLUE, "o"), "B2/Baseline": (GREEN, "s"),
              "GlobalSkip/Baseline": (PURPLE, "D"), "B1/B2": (SAND, "^")}
    for key, (col, mk) in styles.items():
        vals = [drift[key]["ratio_by_soc"][s] for s in io.SOCS]
        ax.plot(x, vals, marker=mk, ms=3.4, color=col, zorder=3,
                label=f"{key.replace('GlobalSkip', 'Skip').replace('Baseline', 'Base')} "
                      f"({drift[key]['drift_pct_oldest_to_newest']:+.0f}%)")
    ax.axhline(1.0, color=VERM, lw=0.8, ls="--", zorder=2)
    ax.annotate("equal latency", xy=(0.03, 1.0), xycoords=("axes fraction", "data"),
                xytext=(0, 3), textcoords="offset points", fontsize=5.8, color=VERM)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("SM8", "") for s in io.SOCS])
    ax.set_xlabel("Snapdragon target, oldest to newest")
    ax.set_ylabel("Latency ratio")
    ax.set_title("(c) The advantage erodes", loc="left")
    ax.legend(frameon=False, loc="lower right", handlelength=1.3,
              labelspacing=0.16, borderaxespad=0.15, fontsize=5.7)
    recessive(ax)

    fig.tight_layout(pad=0.3, w_pad=1.5)
    save(fig, outdir, "fig_deployment_budget")


# ------------------------------------------------------------------ figure 4
def fig_perceptual(results, outdir):
    pp = json.load(open(os.path.join(results, "perceptual_ptq.json")))
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.8))

    # (a) Set5 perceptual quantization loss with the three seeds shown
    ax = axes[0]
    d = pp["per_dataset"]["Set5"]
    pos = np.arange(len(io.MODEL_ORDER))
    means = [d["mean_dlpips"][m] for m in io.MODEL_ORDER]
    ax.bar(pos, means, 0.6, color=[MODEL_COLOUR[m] for m in io.MODEL_ORDER],
           edgecolor="white", linewidth=0.7, zorder=3)
    for i, m in enumerate(io.MODEL_ORDER):
        ax.plot([i] * 3, d["per_seed_dlpips"][m], "o", ms=2.2, mfc="white",
                mec=INK, mew=0.6, zorder=4)
    ax.set_xticks(pos)
    ax.set_xticklabels(["B1", "B2", "Base", "Skip"], fontsize=6.2)
    ax.set_ylabel(r"$\Delta$LPIPS from INT8")
    ax.set_title("(a) Set5, three seeds", loc="left")
    recessive(ax)

    # (b) spread of FP32 and INT8 perceptual quality against seed noise
    ax = axes[1]
    sets = ["Set5", "Urban100"]
    x = np.arange(len(sets))
    fp = [pp["per_dataset"][s]["fp32_spread"] for s in sets]
    i8 = [pp["per_dataset"][s]["int8_spread"] for s in sets]
    ax.bar(x - 0.19, fp, 0.36, color=BLUE, edgecolor="white", linewidth=0.7,
           label="FP32", zorder=3)
    ax.bar(x + 0.19, i8, 0.36, color=VERM, edgecolor="white", linewidth=0.7,
           hatch="///", label="INT8", zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(sets, fontsize=6.2)
    ax.set_ylabel("LPIPS spread over the\nfour configurations")
    ax.set_title("(b) What each precision resolves", loc="left")
    ax.legend(frameon=False, loc="upper right", handlelength=1.2,
              labelspacing=0.16, borderaxespad=0.15, fontsize=5.9)
    ax.set_ylim(min(fp + i8) * 0.55, max(fp + i8) * 3.2)
    amp = pp["per_dataset"]["Set5"]["spread_amplification"]
    ax.annotate(f"${amp:.0f}\\times$", xy=(0.19, i8[0]), xytext=(0, 4),
                textcoords="offset points", ha="center", fontsize=6, color=VERM)
    recessive(ax)

    fig.tight_layout(pad=0.3, w_pad=1.1)
    save(fig, outdir, "fig_perceptual_ptq")


def main():
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    results, outdir, root = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(outdir, exist_ok=True)
    fig_noise_floor(results, outdir, root)
    fig_ranking(results, outdir)
    fig_deployment(results, outdir)
    fig_perceptual(results, outdir)


if __name__ == "__main__":
    main()
