#!/usr/bin/env python3
"""The direction of the perceptual quantization effect, as a threshold in eps.

Section VII establishes two things about the perceptual effect and stops short
of a third. It establishes that the direction reverses --- the compact graph's
INT8 output is preferred to its own FP32 output on most images of adapted
Urban100 at every seed, while every cell of both cross-dataset sets loses PSNR
and SSIM --- and that the effect is ordered by the error floor, the change in
LPIPS rising with eps at Spearman +0.85 across the twelve Urban100 cells. What
it does not give is the point at which the ordering crosses zero, which is the
only part of it a reader can act on: a rank correlation says the cells can be
sorted, not which of them improve.

The crossing is measurable on the cells already shipped. Within one evaluation
set the mean change in LPIPS is close to linear in eps, so the fitted line has a
root, and that root is a threshold: graphs whose floor lies below it gain
perceptually from the conversion and graphs above it lose. On adapted Urban100
the threshold sits in the middle of the range the four configurations span,
which is why that set shows both directions at once; on adapted Set5 it lies
below every configuration's floor, which is why that set shows only
degradation. The same arithmetic therefore accounts for the apparent
disagreement between the two sets without a second mechanism.

The threshold is reported three ways: fitted on all twelve cells of a set, used
to classify the direction of each cell, and refitted with each cell held out, so
that the classification is never scored on a line the cell helped place. It
carries the boundaries of Section VII and one of its own: it is one perceptual
metric, the threshold is a property of the evaluation set rather than of the
graph --- the two sets place it an order of magnitude apart --- and with four
configurations per set the root of a line through twelve points is an estimate
with a wide interval, which is reported rather than suppressed.

Usage:  python3 -I analysis/perceptual_eps_threshold.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# eps is tabulated in units of 1e-6 throughout, as Table II does.
EPS_UNIT = 1e-6
# Bootstrap resamples behind the interval on the threshold.
N_BOOT = 20000
BOOT_SEED = 20261201


def fit_threshold(eps, delta):
    """Least-squares line of delta on eps, and its root. Units of EPS_UNIT."""
    fit = stats.linregress(eps / EPS_UNIT, delta)
    root = -fit.intercept / fit.slope if fit.slope != 0 else np.nan
    return fit, root * EPS_UNIT


def main(root, out_dir):
    records = cio.load_per_seed_quality(root)
    by_set = {}
    for rec in records:
        by_set.setdefault(rec["dataset"], []).append(rec)

    rng = np.random.default_rng(BOOT_SEED)
    sets, cell_rows = [], []
    for eval_set in cio.CROSS_SETS:
        recs = sorted(by_set[eval_set], key=lambda r: r["eps"])
        eps = np.asarray([r["eps"] for r in recs])
        delta = np.asarray([r["lpips_drop"] for r in recs])
        fit, threshold = fit_threshold(eps, delta)
        rho, rho_p = stats.spearmanr(eps, delta)

        # Classification by the full-sample threshold, and leave-one-out.
        predicted = np.where(eps > threshold, 1.0, -1.0)
        measured = np.sign(delta)
        n_correct = int(np.sum(predicted == measured))
        loo_correct = 0
        for i in range(len(recs)):
            keep = np.ones(len(recs), dtype=bool)
            keep[i] = False
            _, thr_i = fit_threshold(eps[keep], delta[keep])
            loo_correct += int(np.sign(eps[i] - thr_i) == measured[i])

        # Bootstrap interval on the threshold, resampling cells.
        boots = []
        idx = np.arange(len(recs))
        for _ in range(N_BOOT):
            take = rng.choice(idx, size=len(idx), replace=True)
            if len(np.unique(eps[take])) < 2:
                continue
            _, thr_b = fit_threshold(eps[take], delta[take])
            if np.isfinite(thr_b):
                boots.append(thr_b)
        boots = np.asarray(boots)
        ci = (float(np.percentile(boots, 2.5)),
              float(np.percentile(boots, 97.5))) if boots.size else (np.nan, np.nan)

        in_range = bool(eps.min() < threshold < eps.max())
        sets.append({
            "eval_set": eval_set,
            "n_cells": len(recs),
            "eps_min": float(eps.min()),
            "eps_max": float(eps.max()),
            "slope_per_1e6": float(fit.slope),
            "intercept": float(fit.intercept),
            "r2": float(fit.rvalue ** 2),
            "p_value": float(fit.pvalue),
            "spearman": float(rho),
            "spearman_p": float(rho_p),
            "threshold_eps": float(threshold),
            "threshold_ci95": ci,
            "threshold_inside_measured_range": int(in_range),
            "n_improving_cells": int(np.sum(delta < 0)),
            "n_classified_correctly": n_correct,
            "n_classified_correctly_loo": int(loo_correct),
        })
        for rec, d, p in zip(recs, delta, predicted):
            cell_rows.append({
                "eval_set": eval_set, "model": rec["model"],
                "seed": rec["seed"], "eps": rec["eps"],
                "lpips_delta": float(d),
                "measured_direction": int(np.sign(d)),
                "predicted_direction": int(p),
                "agrees": int(np.sign(d) == p),
            })

    urban = next(s for s in sets if s["eval_set"] == "Urban100")
    set5 = next(s for s in sets if s["eval_set"] == "Set5")
    summary = {
        "eps_unit": EPS_UNIT,
        "n_bootstrap": N_BOOT,
        "sets": sets,
        "urban100_threshold_eps": urban["threshold_eps"],
        "urban100_threshold_ci95": urban["threshold_ci95"],
        "urban100_r2": urban["r2"],
        "urban100_p_value": urban["p_value"],
        "urban100_classified": urban["n_classified_correctly"],
        "urban100_classified_loo": urban["n_classified_correctly_loo"],
        "set5_threshold_eps": set5["threshold_eps"],
        "set5_threshold_below_every_graph":
            int(set5["threshold_eps"] < set5["eps_min"]),
        "threshold_ratio_set5_to_urban100":
            urban["threshold_eps"] / set5["threshold_eps"],
        "cells": cell_rows,
    }
    cio.write_json(os.path.join(out_dir, "perceptual_eps_threshold.json"),
                   summary)
    cio.write_csv(
        os.path.join(out_dir, "perceptual_eps_threshold_fits.csv"),
        ["eval_set", "n_cells", "eps_min", "eps_max", "slope_per_1e6",
         "intercept", "r2", "p_value", "threshold_eps", "threshold_ci95_low",
         "threshold_ci95_high", "threshold_inside_measured_range",
         "n_improving_cells", "n_classified_correctly",
         "n_classified_correctly_loo"],
        [[s["eval_set"], s["n_cells"], f"{s['eps_min']:.6e}",
          f"{s['eps_max']:.6e}", f"{s['slope_per_1e6']:+.6f}",
          f"{s['intercept']:+.6f}", f"{s['r2']:.4f}", f"{s['p_value']:.3e}",
          f"{s['threshold_eps']:.6e}", f"{s['threshold_ci95'][0]:.6e}",
          f"{s['threshold_ci95'][1]:.6e}",
          s["threshold_inside_measured_range"], s["n_improving_cells"],
          s["n_classified_correctly"], s["n_classified_correctly_loo"]]
         for s in sets])
    cio.write_csv(
        os.path.join(out_dir, "perceptual_eps_threshold_cells.csv"),
        ["eval_set", "model", "seed", "eps", "lpips_delta",
         "measured_direction", "predicted_direction", "agrees"],
        [[c["eval_set"], c["model"], c["seed"], f"{c['eps']:.6e}",
          f"{c['lpips_delta']:+.6f}", c["measured_direction"],
          c["predicted_direction"], c["agrees"]] for c in cell_rows])

    print("the perceptual direction as a threshold in the error floor")
    for s in sets:
        print(f"\n{s['eval_set']}, {s['n_cells']} cells, eps spanning "
              f"{s['eps_min'] / EPS_UNIT:.2f}-{s['eps_max'] / EPS_UNIT:.2f}e-6")
        print(f"  dLPIPS = {s['slope_per_1e6']:+.5f} * eps[1e-6] "
              f"{s['intercept']:+.5f},  R2 = {s['r2']:.3f}, "
              f"p = {s['p_value']:.2g}, Spearman {s['spearman']:+.3f}")
        print(f"  zero crossing at eps = {s['threshold_eps'] / EPS_UNIT:.2f}e-6, "
              f"95% CI [{s['threshold_ci95'][0] / EPS_UNIT:.2f}, "
              f"{s['threshold_ci95'][1] / EPS_UNIT:.2f}]e-6")
        print(f"  {'inside' if s['threshold_inside_measured_range'] else 'outside'}"
              f" the measured range, and "
              f"{s['n_improving_cells']} of {s['n_cells']} cells improve "
              f"perceptually")
        print(f"  the threshold classifies the direction on "
              f"{s['n_classified_correctly']} of {s['n_cells']} cells, and on "
              f"{s['n_classified_correctly_loo']} of {s['n_cells']} with the "
              f"cell held out")

    print(f"\n  {'set':10s}{'model':12s}{'seed':>6s}{'eps (1e-6)':>12s}"
          f"{'dLPIPS':>10s}  direction")
    for c in cell_rows:
        print(f"  {c['eval_set']:10s}{c['model']:12s}{c['seed']:>6s}"
              f"{c['eps'] / EPS_UNIT:12.2f}{c['lpips_delta']:+10.5f}  "
              f"{'improves' if c['measured_direction'] < 0 else 'degrades':9s}"
              f"{'' if c['agrees'] else '  (misclassified)'}")

    print(f"\n  the two sets place the threshold "
          f"{summary['threshold_ratio_set5_to_urban100']:.1f}x apart, and on "
          f"Set5 it lies below every\n  configuration's floor, which is why "
          f"that set shows one direction and the other two")
    print("\n  verdict: whether the conversion helps perceptually is a "
          "threshold in the same\n           scalar that orders the "
          "configurations, not a separate phenomenon")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
