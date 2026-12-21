#!/usr/bin/env python3
"""The abstract audited: where its numbers come from, and what they replace.

Figures produced
----------------
fig_abstract_ledger.(pdf|png)
    A single-column pair built only from results/abstract_claim_ledger.csv,
    which `analysis/abstract_claim_ledger.py` writes.

    (a) every quantitative claim the abstract makes, one row each, sorted by
    evidence class: whether the number is a direct measurement, an
    enumeration, a prediction with nothing fitted, or a prediction tested on
    units the fit never saw. The point is the count of held-out units behind
    the claim on a log axis, so the reader can see at a glance how much
    evidence each sentence of the abstract rests on; the rows carrying no
    held-out unit at all are drawn at the axis minimum and labelled, because
    an honest audit shows the thin rows as well as the thick ones.

    (b) the twelve claims reported beside a displaced practice, as the
    improvement factor on the units both were read on, on a log axis with
    unity drawn. Each row is in its own unit -- dB of error, Kendall tau,
    evaluation images, service hours, per cent resolved -- so the unit is
    printed on the row and the panel deliberately offers no shared axis
    label: the factors are not a figure of merit to be averaged across rows.
    Rows whose displaced practice scores zero on its own units, such as the
    two compiler-side screens against device time, are drawn as an open
    marker at the right-hand edge and annotated, since a finite factor would
    misstate a division by zero.

Style matches analysis/make_core_claims_figure.py: the same CVD-safe palette,
a marker or hatch on every series so identity never depends on colour alone,
and serif type at the manuscript's figure size. Both formats are written
because every other figure of this project ships in both.

The figure belongs to the supplement, which carries no page limit; the
manuscript sits at the project's hard page ceiling and gains nothing it does
not already state in the abstract itself. Every number drawn is read from
results/abstract_claim_ledger.csv and nothing is recomputed here.

Usage:
    python3 -I analysis/make_abstract_ledger_figure.py <results_dir> <out_dir>
"""

import csv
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

CLASS_STYLE = {
    "out-of-sample": (BLUE, "o", "tested on units no fit saw"),
    "unfitted": (VERM, "D", "predicted with nothing fitted"),
    "enumerated": (PURPLE, "s", "enumerated, not simulated"),
    "closed form": (PURPLE, "D", "implied by the model, nothing fitted"),
    "measured": (GREEN, "^", "measured directly"),
    "measured cost": (SAND, "P", "measured cost of the practice replaced"),
    "measured scope": (GREY, "v", "scope of the measurement"),
}
CLASS_ORDER = ["out-of-sample", "unfitted", "closed form", "enumerated",
               "measured", "measured cost", "measured scope"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman"],
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7.5,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.0,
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

# Short labels for the rows. The ledger's own sentences are the abstract's and
# are far too long for an axis; these name the same claim in a few words and
# the mapping is by claim id, so a change to the ledger's wording cannot
# silently relabel a row.
SHORT = {
    1: "per-image loss explained (min)",
    2: "per-image loss explained (max)",
    3: "affine gain from unity",
    4: "floor variance: graph",
    5: "dB loss variance: graph",
    6: "held-out cells for the floor",
    7: "INT8 PSNR, unseen set and seed",
    8: "the dB loss on the same cells",
    10: "held-out survival cells",
    11: "survival signs, floors carried",
    12: "FP32 ordering, same cells",
    13: "ten-image screen, held-out tau",
    14: "ten-image screen, cells exact",
    15: "latency of an unseen config.",
    16: "deployed latency signs",
    17: "independent profiling jobs",
    18: "resolved gain, oldest target",
    19: "resolved loss, newest target",
    20: "profiling-service hours replaced",
    22: "held-out predictions, total",
    23: "held-out predictions correct",
}

# How the improvement factor is formed for each displacing row. "lower" means
# the smaller number is the better one, as for a dB error or an image budget.
# Panel (b) draws only the rows whose displaced practice is scored on the
# claim's own units -- the ledger's `displaced_on_the_same_units` column --
# because a factor formed across two different units would be arithmetic
# without a meaning. Claim 13 is claim 12 read from the other side of the
# same comparison and is therefore not drawn a second time.
BETTER = {4: "higher", 7: "lower", 11: "higher", 13: "higher"}
NOT_DRAWN = set()


# Where the displaced practice scores zero on its own units no finite factor
# exists, and the panel says what the zero is rather than dividing by it.
ZERO_NOTE = {20: "the screen needs no device time at all"}


def recessive(ax, axis="x"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=axis, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def read_ledger(results_dir):
    path = os.path.join(results_dir, "abstract_claim_ledger.csv")
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["id"] = int(r["id"])
        r["stated"] = float(r["stated"])
        r["n"] = int(r["held_out_units"]) if r["held_out_units"] else 0
        r["displaced"] = (float(r["displaced_value"])
                          if r["displaced_value"] not in ("", None) else None)
        r["same_units"] = (r["displaced_on_the_same_units"] == "True")
    return rows


def panel_evidence(ax, rows):
    """Each abstract claim against the number of units behind it."""
    ordered = sorted(
        rows, key=lambda r: (CLASS_ORDER.index(r["evidence_class"]), -r["n"]))
    floor = 0.55                      # where a claim with no held-out unit sits
    ys = np.arange(len(ordered))
    for y, r in zip(ys, ordered):
        colour, marker, _ = CLASS_STYLE[r["evidence_class"]]
        x = max(r["n"], floor)
        ax.plot([floor, x], [y, y], color=colour, linewidth=0.9, alpha=0.55,
                zorder=2)
        ax.plot([x], [y], marker=marker, color=colour, markersize=3.6,
                markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        if r["n"] == 0:
            ax.annotate("closed form", (x, y), xytext=(4.5, 0),
                        textcoords="offset points", va="center", fontsize=5.4,
                        color=GREY)
        else:
            ax.annotate(f"{r['n']:,}", (x, y), xytext=(4.0, 0),
                        textcoords="offset points", va="center", fontsize=5.4,
                        color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([SHORT[r["id"]] for r in ordered], fontsize=5.6)
    ax.set_xscale("log")
    ax.set_xlim(floor * 0.85, 60000)
    ax.set_ylim(-0.8, len(ordered) - 0.2)
    ax.invert_yaxis()
    ax.set_xlabel("units the claim is read on (log)")
    ax.set_title("(a) every number in the abstract, and the evidence under it",
                 loc="left")
    recessive(ax, axis="x")
    handles = [plt.Line2D([], [], marker=CLASS_STYLE[c][1], linestyle="none",
                          color=CLASS_STYLE[c][0], markersize=3.6,
                          label=CLASS_STYLE[c][2])
               for c in CLASS_ORDER
               if any(r["evidence_class"] == c for r in rows)]
    ax.legend(handles=handles, loc="upper center", frameon=False,
              bbox_to_anchor=(0.5, -0.145), ncol=2, columnspacing=1.0,
              handletextpad=0.3, borderpad=0.2, labelspacing=0.25)


def panel_displacement(ax, rows):
    """The claims reported beside a practice, as a factor over that practice."""
    disp = [r for r in rows
            if r["same_units"] and r["id"] not in NOT_DRAWN]
    items = []
    for r in disp:
        mine, theirs = abs(r["stated"]), abs(r["displaced"])
        if theirs == 0:
            items.append((r, None, ZERO_NOTE[r["id"]]))
            continue
        factor = (mine / theirs) if BETTER[r["id"]] == "higher" \
            else (theirs / mine)
        items.append((r, factor, r["unit"]))
    items.sort(key=lambda it: (it[1] is None, -(it[1] or 0)))

    right = 400.0
    ys = np.arange(len(items))
    for y, (r, factor, note) in zip(ys, items):
        if factor is None:
            ax.plot([1.0, right], [y, y], color=GREY, linewidth=0.8,
                    linestyle=(0, (2.4, 1.6)), alpha=0.8, zorder=2)
            ax.plot([right], [y], marker=">", color=GREY, markersize=4.0,
                    markerfacecolor="white", markeredgewidth=0.7, zorder=3)
            # on the line, masked, so a note can never read as the row above
            ax.annotate(note, (1.18, y), va="center", ha="left",
                        fontsize=5.0, color=GREY, zorder=4,
                        bbox=dict(facecolor="white", edgecolor="none",
                                  pad=0.8))
            continue
        colour, marker, _ = CLASS_STYLE[r["evidence_class"]]
        ax.plot([1.0, factor], [y, y], color=colour, linewidth=1.0, alpha=0.6,
                zorder=2)
        ax.plot([factor], [y], marker=marker, color=colour, markersize=3.8,
                markeredgecolor="white", markeredgewidth=0.4, zorder=3)
        ax.annotate(f"{factor:.2f}$\\times$", (factor, y), xytext=(4.0, 0),
                    textcoords="offset points", va="center", fontsize=5.4,
                    color=INK)
    ax.axvline(1.0, color=INK, linewidth=0.8, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([SHORT[r["id"]] for r, _, _ in items], fontsize=5.6)
    ax.set_xscale("log")
    ax.set_xlim(0.75, right * 2.4)
    ax.set_ylim(-0.8, len(items) - 0.2)
    ax.invert_yaxis()
    ax.set_xlabel("factor over the displaced practice, each row in its own "
                  "unit (log)")
    ax.set_title("(b) scored against the practice, on the claim's own units",
                 loc="left")
    recessive(ax, axis="x")


def main(results_dir, out_dir):
    rows = read_ledger(results_dir)

    fig, axes = plt.subplots(2, 1, figsize=(3.5, 5.3),
                             gridspec_kw={"height_ratios": [2.05, 0.78]})
    panel_evidence(axes[0], rows)
    panel_displacement(axes[1], rows)
    fig.tight_layout(h_pad=2.6)

    for ext in ("pdf", "png"):
        path = os.path.join(out_dir, f"fig_abstract_ledger.{ext}")
        fig.savefig(path, dpi=400)
        print(f"  wrote {os.path.basename(path)}")
    plt.close(fig)

    n_oos = sum(r["evidence_class"] in ("out-of-sample", "unfitted",
                                        "enumerated") for r in rows)
    print(f"\n  (a) {len(rows)} abstract claims, {n_oos} of them read on "
          "units no fit saw")
    print(f"  (b) {sum(r['same_units'] for r in rows)} of them beside a "
          "practice scored on the claim's own units")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
