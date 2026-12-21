#!/usr/bin/env python3
"""The figure the conclusion rests on: five claims, and the core that bounds them.

Figures produced
----------------
fig_core_claims.(pdf|png)
    A single-column pair.

    (a) each of the five core claims as the factor by which this paper's
    instrument beats the practice it replaces, every row in its own unit and
    the unit written on the row, on a log axis with unity drawn. A row to the
    right of unity is a claim that the new instrument is better on the cells
    both were read on; the factor is not a figure of merit across rows and the
    panel does not invite one, which is why the unit is printed beside every
    bar rather than in a shared axis label.

    (b) the second of the conclusion's two surprises, which has no figure of
    its own elsewhere: the invariant cycle core as a share of each
    configuration's compiled cycle budget on all five targets, with the
    Amdahl ceiling that share implies on the right-hand axis. The two compact
    graphs sit near nine tenths invariant, so driving every movable cycle to
    zero would buy a tenth of their compiled work; the two large graphs leave
    more room and still not much.

Style matches analysis/make_survival_figures.py: the same CVD-safe palette, a
marker or hatch on every series so identity never depends on colour alone,
and serif type at the manuscript's figure size. Both formats are written
because every other figure of this project ships in both.

The figure is not included in the manuscript, which sits at the project's hard
page ceiling; it is rendered for the supplement and so that it can replace a
cut float if space is recovered. Every number it draws is read from results/
and checked by tools/check_numbers.py.

Usage:
    python3 -I analysis/make_core_claims_figure.py <results_dir> <output_dir>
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
PURPLE = "#7A5195"
SAND = "#E69F00"
GREY = "#8c8c8c"
INK = "#1a1a1a"
GRID = "#d9d9d9"

MODEL_COLOUR = {"B1": BLUE, "B2": GREEN,
                "GlobalSkip": VERM, "Baseline": PURPLE}
MODEL_MARKER = {"B1": "o", "B2": "s", "GlobalSkip": "D", "Baseline": "^"}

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


def load(results_dir, name):
    with open(os.path.join(results_dir, name)) as fh:
        return json.load(fh)


def displacement_rows(results_dir):
    """The five claims, each as (label, factor, unit) over its own practice."""
    rep = load(results_dir, "eps_reproducibility.json")["variance_three_way"]
    fmv = load(results_dir, "floor_model_validation.json")
    inv = load(results_dir, "metric_invariance.json")
    sur = load(results_dir, "ranking_survival_criterion.json")
    svh = load(results_dir, "ranking_survival_heldout.json")
    led = load(results_dir, "prediction_ledger.json")
    cb = load(results_dir, "screen_cost_benefit.json")
    job = load(results_dir, "repeated_job_profiling.json")
    eqv = load(results_dir, "latency_equivalence.json")

    eps_graph = rep["log_eps"]["graph_share"]
    db_graph = rep["log_drop_db"]["graph_share"]
    held = fmv["held_out_prediction"]
    fp32_signs = next(r["alternative_value"] for r in led["rows"]
                      if r["prediction"].startswith("whether an FP32 margin"))

    return [
        {
            "claim": "1  the axis itself",
            "factor": eps_graph / db_graph,
            "unit": (f"share of variance on the graph, "
                     f"{100 * eps_graph:.1f}% vs {100 * db_graph:.1f}%"),
            "colour": BLUE,
            "hatch": "",
        },
        {
            "claim": "2  INT8 quality, unseen cells",
            "factor": (held["db_loss_transfer_predictor"]["mean_abs_error_db"]
                       / held["floor_predictor"]["mean_abs_error_db"]),
            "unit": (f"dB error on {held['n_held_out_cells']} held-out cells, "
                     f"{held['floor_predictor']['mean_abs_error_db']:.4f} vs "
                     f"{held['db_loss_transfer_predictor']['mean_abs_error_db']:.4f}"),
            "colour": GREEN,
            "hatch": "//",
        },
        {
            "claim": "3  the surviving margin",
            "factor": svh["n_correct"] / float(svh["n_fp32_preserved_correct"]),
            "unit": (f"held-out signs of {svh['n_heldout_cells']}, "
                     f"{svh['n_correct']} vs "
                     f"{svh['n_fp32_preserved_correct']}"),
            "colour": VERM,
            "hatch": "",
        },
        {
            "claim": "4  the quality screen",
            "factor": cb["summary"]["image_cost_ratio"],
            "unit": (f"evaluation images per candidate, "
                     f"10 vs 100, at {inv['n_eps_screen_tau_equals_one']} of "
                     f"{inv['n_screen_cells']} cells exact"),
            "colour": PURPLE,
            "hatch": "\\\\",
        },
        {
            "claim": "5  the deployment audit",
            "factor": (eqv["single_run_resolvable_pct_median_cell"]
                       / job["job_budget"][
                           "smallest_resolvable_pct_at_ten_jobs_median_cell"]),
            "unit": (f"% difference resolved at the median cell, "
                     f"{job['job_budget']['smallest_resolvable_pct_at_ten_jobs_median_cell']:.2f}"
                     f" vs {eqv['single_run_resolvable_pct_median_cell']:.2f}"),
            "colour": SAND,
            "hatch": "",
        },
    ]


def panel_displacement(ax, rows):
    # One row per claim, the bar running from unity to the factor, so its
    # length is the displacement itself and not the displacement plus one.
    y = np.arange(len(rows))[::-1] * 1.0
    for yi, r in zip(y, rows):
        ax.barh(yi + 0.13, r["factor"] - 1.0, height=0.40, left=1.0,
                color=r["colour"], alpha=0.85, edgecolor=INK,
                linewidth=0.5, hatch=r["hatch"], zorder=3)
        ax.text(r["factor"] * 1.09, yi + 0.13, f"{r['factor']:.2f}×",
                va="center", ha="left", fontsize=6.3, color=INK, zorder=4)
        ax.text(1.02, yi - 0.30, r["unit"], va="center", ha="left",
                fontsize=5.1, color="#4a4a4a", zorder=4)
    ax.axvline(1.0, color=GREY, linewidth=0.8, linestyle="--", zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(0.97, 42)
    ax.set_ylim(-0.75, len(rows) - 0.25)
    ax.set_yticks(y + 0.13)
    ax.set_yticklabels([r["claim"] for r in rows], fontsize=6.3)
    ax.set_xlabel("factor over the practice it replaces, each in its own unit")
    ax.set_title("(a) what each claim displaces", loc="left")
    recessive(ax, axis="x")


def panel_core(ax, results_dir):
    core = load(results_dir, "invariant_cycle_core.json")
    ceil = load(results_dir, "architecture_search_ceiling.json")
    shares = core["core_share_pct"]["per_target_per_model"]
    targets = sorted(shares.keys())
    models = ["B1", "B2", "GlobalSkip", "Baseline"]
    x = np.arange(len(targets))

    for m in models:
        ys = [shares[t][m] for t in targets]
        ax.plot(x, ys, marker=MODEL_MARKER[m], markersize=3.4,
                color=MODEL_COLOUR[m], label=m, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace("SM", "") for t in targets])
    ax.set_xlabel("Snapdragon target, oldest to newest")
    ax.set_ylabel("invariant core, % of compiled cycles")
    ax.set_ylim(45, 102)
    ax.set_title("(b) the export's fixed cost, and its search ceiling",
                 loc="left")
    recessive(ax, axis="y")
    ax.legend(frameon=False, ncol=2, loc="center left",
              handlelength=1.4, columnspacing=1.0, bbox_to_anchor=(0.01, 0.40))

    # Right-hand axis: the Amdahl ceiling 1/(1 - core share) the share implies.
    right = ax.twinx()
    right.set_ylim(ax.get_ylim())
    ticks = [50, 60, 70, 80, 90]
    right.set_yticks(ticks)
    # Driving every movable cycle to zero leaves the core, so the best
    # speedup in compiled work a topology in this family could reach is the
    # reciprocal of the core's share -- the Amdahl reading of that share.
    right.set_yticklabels([f"{100.0 / t:.2f}×" for t in ticks])
    right.set_ylabel("ceiling a topology could buy", fontsize=6.3)
    right.tick_params(labelsize=6.0)
    right.spines["top"].set_visible(False)

    ax.text(0.02, 0.985,
            f"ceiling {ceil['ceiling_tightest']:.2f}× on "
            f"{ceil['ceiling_tightest_configuration']}, "
            f"{ceil['ceiling_loosest']:.2f}× on "
            f"{ceil['ceiling_loosest_configuration']}",
            transform=ax.transAxes, fontsize=5.6, color="#4a4a4a",
            va="top", ha="left")


def main(results_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = displacement_rows(results_dir)

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 5.0))
    panel_displacement(axes[0], rows)
    panel_core(axes[1], results_dir)
    fig.tight_layout(h_pad=1.5)

    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"fig_core_claims.{ext}")
        fig.savefig(path, dpi=400)
        print(f"  wrote {os.path.basename(path)}")
    plt.close(fig)

    print("\n  (a) five claims, each as the factor over the practice it "
          "replaces, in its own unit")
    for r in rows:
        print(f"      {r['claim']:<30s} {r['factor']:6.2f}x   {r['unit']}")
    print("  (b) the invariant core and the search ceiling it implies, "
          "per configuration and target")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
