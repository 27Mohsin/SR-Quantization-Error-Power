#!/usr/bin/env python3
"""Figures for the prediction ledger and for what each screen costs.

Figures produced
----------------
fig_prediction_ledger.(pdf|png)
    A single-column pair for the aggregate the paper's Table IV states.
    (a) every family of held-out discrete predictions as a share correct,
    with its count written on the bar, so the five families and their sum are
    read at once; the two that are not exact are the two the text names.
    (b) the continuous side of the same ledger: the error of the error-floor
    predictor on the twenty-four held-out cells against the error of the
    predictor the field currently uses on exactly those cells, split by
    evaluation set as well as pooled, which is where the accuracy factor in
    the abstract comes from.

fig_screen_cost.(pdf|png)
    A single-column pair for the exchange rate. (a) the quality axis: each
    route placed by the evaluation images it costs per candidate against the
    mean Kendall tau it achieves on the six held-out cells, with the chance
    line drawn, so the free and ten-image routes sit above a hundred-image
    FP32 evaluation rather than below it. (b) the latency axis: the service
    hours each route costs for one contrast on one target, with what each
    route can establish written beside it.

Style matches analysis/make_survival_figures.py: the same CVD-safe palette, a
marker or hatch on every series so identity never depends on colour alone,
and serif type at the manuscript's figure size. Both formats are written
because every other figure of this project ships in both.

Usage:
    python3 -I analysis/make_ledger_figures.py <results_dir> <output_dir>
"""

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
SAND = "#E69F00"
GREY = "#8c8c8c"
INK = "#1a1a1a"
GRID = "#d9d9d9"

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

# Short labels for the five discrete prediction families, in ledger order.
SHORT = {
    # Matched as a PREFIX of the ledger's own wording (see short_label below),
    # so extending a row's description in prediction_ledger.py cannot silently
    # drop its bar from this panel -- which is exactly what happened once.
    "whether an FP32 margin keeps its sign under quantization":
        "margin survival\n(criterion, nothing fitted)",
    "the deployed ordering of four candidates on a held-out evaluation set "
    "and metric": "quality ordering\n(ten-image screen)",
    "the latency ordering of the four configurations on a target":
        "latency ordering\n(cycle rule, held-out config)",
    "the sign of a deployed latency contrast, and the generation on which it "
    "crosses": "latency sign\n(cycle ratio, no device)",
    "whether quantization improves or degrades perceptual quality in a "
    "held-out cell": "perceptual direction\n(threshold in $\\varepsilon$)",
}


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


def short_label(prediction):
    """The panel label for a ledger row, matched on the row's opening words.

    The ledger's `prediction` strings carry a trailing clause naming the units
    held out, and that clause has been edited before. Matching on a prefix
    keeps the figure in step with the text it illustrates.
    """
    for key, label in SHORT.items():
        if prediction == key or prediction.startswith(key):
            return label
    return None


def fig_prediction_ledger(results, outdir):
    led = load(results, "prediction_ledger.json")
    fmv = load(results, "floor_model_validation.json")

    discrete = [r for r in led["rows"]
                if r["kind"] == "discrete" and short_label(r["prediction"])]
    labels = [short_label(r["prediction"]) for r in discrete]
    # The caption and Section S-VII both say five discrete families summing to
    # 58 of 69; the image-level row is deliberately not among them. Fail loudly
    # rather than draw a panel that disagrees with its own caption.
    n_exp = len(SHORT)
    if len(discrete) != n_exp:
        drawn = {short_label(r["prediction"]) for r in discrete}
        missing = sorted(set(SHORT.values()) - drawn)
        raise SystemExit(
            f"fig_prediction_ledger: {len(discrete)} discrete families matched, "
            f"expected {n_exp}; unmatched: {missing}. A ledger row was reworded "
            f"without updating SHORT.")
    total_hit, total_n = int(sum(float(r["achieved"]) for r in discrete)), \
        int(sum(float(r["n_held_out"]) for r in discrete))
    if (total_hit, total_n) != (58, 69):
        raise SystemExit(f"fig_prediction_ledger: discrete rows sum to "
                         f"{total_hit} of {total_n}, not 58 of 69")
    hit = np.array([float(r["achieved"]) for r in discrete])
    tot = np.array([float(r["n_held_out"]) for r in discrete])
    share = hit / tot

    fig, axes = plt.subplots(2, 1, figsize=(3.42, 3.95))

    ax = axes[0]
    recessive(ax, axis="x")
    pos = np.arange(len(discrete))[::-1]
    colours = [GREEN if h == t else SAND for h, t in zip(hit, tot)]
    ax.barh(pos, share, height=0.62, color=colours, edgecolor=INK,
            linewidth=0.5, zorder=3)
    for y, s, h, t in zip(pos, share, hit, tot):
        ax.text(min(s + 0.015, 1.0) + 0.012, y, f"{int(h)} of {int(t)}",
                va="center", ha="left", fontsize=6.3, color=INK)
    ax.axvline(1.0, color=GREY, linewidth=0.7, linestyle=(0, (3, 2)),
               zorder=2)
    ax.set_yticks(pos)
    ax.set_yticklabels(labels, fontsize=6.1)
    ax.set_xlim(0, 1.30)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("share of held-out cells predicted correctly")
    cl = led["summary"]["tallies"]["cell_level"]
    ax.set_title(f"{cl['n_correct']} of {cl['n_held_out_units']} held-out "
                 f"signs, directions and orderings", fontsize=7, pad=3)
    panel_letter(ax, "a")

    ax = axes[1]
    recessive(ax)
    ho = fmv["held_out_prediction"]
    sets = ["Set5", "Urban100"]
    floor = [ho["per_dataset"][s]["mean_abs_error_floor_db"] for s in sets]
    naive = [ho["per_dataset"][s]["mean_abs_error_db_loss_transfer_db"]
             for s in sets]
    floor.append(ho["floor_predictor"]["mean_abs_error_db"])
    naive.append(ho["db_loss_transfer_predictor"]["mean_abs_error_db"])
    names = ["adapted\nSet5", "adapted\nUrban100", "all 24\ncells"]
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, floor, w, color=BLUE, edgecolor=INK, linewidth=0.5,
           label=r"one error floor per graph, Eq. (1)", zorder=3)
    ax.bar(x + w / 2, naive, w, color=VERM, edgecolor=INK, linewidth=0.5,
           hatch="///", label="the reported dB loss, carried unchanged",
           zorder=3)
    for xi, f, n in zip(x, floor, naive):
        ax.text(xi - w / 2, f + 0.0007, f"{f:.4f}", ha="center", va="bottom",
                fontsize=5.9, color=INK)
        ax.text(xi + w / 2, n + 0.0007, f"{n:.4f}", ha="center", va="bottom",
                fontsize=5.9, color=INK)
    ax.annotate(f"{ho['accuracy_gain_factor']:.1f}$\\times$ overall",
                xy=(x[-1], max(floor[-1], naive[-1]) + 0.0038),
                ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 0.0355)
    ax.set_ylabel("INT8 PSNR recovered\n(dB mean abs. error)")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.005),
              ncol=1, handlelength=1.5, handletextpad=0.45, borderpad=0.1,
              labelspacing=0.25)
    panel_letter(ax, "b")

    fig.tight_layout(pad=0.3, h_pad=1.9)
    save(fig, outdir, "fig_prediction_ledger")


def fig_screen_cost(results, outdir):
    cb = load(results, "screen_cost_benefit.json")
    routes = cb["routes"]

    fig, axes = plt.subplots(2, 1, figsize=(3.42, 3.75))

    # ---- (a) the quality axis: images per candidate against fidelity ----
    ax = axes[0]
    recessive(ax)
    quality = [r for r in routes if r["axis"] == "quality ordering"
               and r["route"] != "free structural pre-screen on the "
                                 "compiled operator count"]
    style = {
        "full FP32 evaluation of the held-out set":
            (VERM, "s", "full FP32 evaluation,\n100 images per candidate"),
        "ten-image error-power screen, moment estimator":
            (BLUE, "o", "ten-image $\\varepsilon$ screen,\nmoment estimator"),
    }
    for r in quality:
        colour, marker, label = style[r["route"]]
        ax.scatter(r["images_per_candidate"], r["fidelity_value"], s=46,
                   color=colour, marker=marker, edgecolor=INK, linewidth=0.5,
                   zorder=4, label=label)
    # The free pre-screen costs no image, so it is drawn as a rule rather
    # than as a point on an axis that starts at one image.
    ax.axhline(0.0, color=GREY, linewidth=0.7, linestyle=(0, (3, 2)),
               zorder=2)
    ax.text(10.6, 0.04, "chance", fontsize=6, color=GREY, va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(6, 170)
    ax.set_xticks([10, 100])
    ax.set_xticklabels(["10", "100"])
    ax.set_ylim(-1.15, 1.22)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("evaluation images per candidate")
    ax.set_ylabel("mean Kendall $\\tau$,\nsix held-out cells")
    ax.legend(frameon=False, loc="lower left", handletextpad=0.4,
              borderpad=0.1, labelspacing=0.35)
    panel_letter(ax, "a")

    # ---- (b) the latency axis: service hours per contrast and target ----
    ax = axes[1]
    recessive(ax, axis="x")
    lat = [r for r in routes if r["axis"] == "latency sign"]
    order = ["compiled-cycle ratio, no overlap scalar",
             "one profiling run per arm",
             "repeated-job audit, 10 jobs per arm per target"]
    lat = sorted(lat, key=lambda r: order.index(r["route"]))
    short = {
        "compiled-cycle ratio, no overlap scalar":
            "compiled-cycle ratio",
        "one profiling run per arm": "one run per arm",
        "repeated-job audit, 10 jobs per arm per target":
            "ten jobs per arm",
    }
    note = {
        "compiled-cycle ratio, no overlap scalar":
            f"{int(lat[0]['exact_cells'])} of {lat[0]['n_cells']} audited "
            "signs",
        "one profiling run per arm": "nothing below 5.6%",
        "repeated-job audit, 10 jobs per arm per target": "1.77%",
    }
    pos = np.arange(len(lat))[::-1]
    hours = [r["service_hours"] for r in lat]
    colours = [GREEN, SAND, VERM]
    ax.barh(pos, hours, height=0.58, color=colours, edgecolor=INK,
            linewidth=0.5, zorder=3)
    for y, h, r in zip(pos, hours, lat):
        txt = ("no device time" if h == 0 else f"{h:.1f} h")
        ax.text(h + 0.25, y, f"{txt} — {note[r['route']]}", va="center",
                ha="left", fontsize=6.2, color=INK)
    ax.set_yticks(pos)
    ax.set_yticklabels([short[r["route"]] for r in lat], fontsize=6.4)
    ax.set_xlim(0, 20.5)
    ax.set_xlabel("profiling-service hours, one contrast on one target")
    grid = cb["summary"]["shipped_grid"]
    ax.set_title(f"the audit behind these signs cost "
                 f"{grid['service_hours']:.0f} service-hours",
                 fontsize=7, pad=3)
    panel_letter(ax, "b")

    fig.tight_layout(pad=0.3, h_pad=1.25)
    save(fig, outdir, "fig_screen_cost")


def main(results, outdir):
    os.makedirs(outdir, exist_ok=True)
    fig_prediction_ledger(results, outdir)
    fig_screen_cost(results, outdir)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
