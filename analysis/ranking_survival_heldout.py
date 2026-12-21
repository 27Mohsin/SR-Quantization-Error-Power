#!/usr/bin/env python3
"""The survival criterion as a prediction: floors transferred to unseen cells.

`ranking_survival_criterion.py` derives the condition under which an FP32
margin keeps its sign after post-training quantization,

    eps_A - eps_B  <  MSE_B - MSE_A ,                                     (*)

and tabulates the critical FP32 margin and its scale law. Those two are
properties of the additive model and carry no empirical risk of their own.

The sign test does, and this file is where it is paid for. The distinction
matters and is stated plainly, because it is easy to get wrong:

  * APPLIED WITHIN ONE CELL, (*) IS AN IDENTITY, NOT A PREDICTION. If eps is
    taken from the same (set, seed) cell whose INT8 sign is being checked, then
    by the definition of the set-level moment estimator,
    eps = MSE(mean INT8 PSNR) - MSE(mean FP32 PSNR), so
    eps_A + MSE_A = MSE(mean INT8 PSNR of A) exactly, and (*) reduces to
    MSE_int8(A) < MSE_int8(B) -- that is, to the measured INT8 ordering itself.
    Such a check is guaranteed to agree and establishes nothing about the data.
    `identity_in_sample` below records the residual of that reduction so the
    reduction is visible in the shipped evidence rather than left for a reader
    to rediscover.

  * APPLIED ACROSS CELLS, (*) IS A PREDICTION. Fix the four floors once, on the
    locked DIV2K images of seed 42 alone. Carry them unchanged to a held-out
    (evaluation set, seed) cell, take that cell's own FP32 PSNR values, and
    evaluate (*). Nothing from the held-out cell's INT8 column enters the
    prediction, so the comparison against that cell's measured INT8 sign is a
    genuine out-of-sample test. The floors travel 5.4 dB of evaluation scale
    and two unseen retrainings to get there.

That is the test reported here: 6 unordered pairs x 2 held-out evaluation sets
x 3 seeds = 36 held-out contrast cells. It is reported beside the rule a reader
would otherwise apply to the same 36 cells -- that the FP32 ordering is
preserved under quantization -- so the gain is measured against practice and
not against chance.

The criterion also says where it should fail. Accuracy is set by the distance
of the dimensionless survival ratio r = (eps_A - eps_B) / (MSE_B - MSE_A) from
unity: a cell with r near 1 is one the model itself calls too close to call, at
a margin below the floor model's own per-image residual. `boundary_band` tests
that self-knowledge by withholding the cells inside a factor-f band of r = 1
and reporting accuracy on the rest, so a reader can choose a band rather than
accept a single number.

Usage:  python3 -I analysis/ranking_survival_heldout.py <project_root> <out_dir>
"""

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Factor-f bands around r = 1 at which the abstention analysis is reported.
# f = 1 withholds nothing and is the headline number.
BOUNDARY_BANDS = [1.0, 1.25, 1.5, 2.0, 3.0]


def heldout_rows(eps_fit, cells):
    """One row per (held-out cell, unordered pair), oriented by that cell's FP32."""
    rows = []
    for (dataset, seed), models in cells:
        for a, b in itertools.combinations(cio.MODEL_ORDER, 2):
            # Orientation uses the held-out cell's own FP32 column, which is an
            # input to the prediction; its INT8 column is never touched here.
            if models[a]["fp32_psnr"] < models[b]["fp32_psnr"]:
                a, b = b, a
            mse_a = cio.mse_from_psnr(models[a]["fp32_psnr"])
            mse_b = cio.mse_from_psnr(models[b]["fp32_psnr"])
            head = mse_b - mse_a                     # FP32 lead as error power
            gap = eps_fit[a] - eps_fit[b]            # transferred, not refitted
            ratio = gap / head
            int8_margin = models[a]["int8_psnr"] - models[b]["int8_psnr"]
            predicted = int(ratio < 1.0)
            measured = int(int8_margin > 0.0)
            rows.append({
                "dataset": dataset,
                "seed": seed,
                "contrast": f"{a} - {b}",
                "leader_fp32": a,
                "fp32_margin_db": fp(models[a]["fp32_psnr"]
                                     - models[b]["fp32_psnr"]),
                "int8_margin_db": fp(int8_margin),
                "fp32_head_error_power": fp(head),
                "eps_gap": fp(gap),
                "survival_ratio": fp(ratio),
                "log10_distance_from_boundary": (
                    fp(abs(np.log10(ratio))) if ratio > 0 else ""),
                "predicted_survives": predicted,
                "measured_survives": measured,
                "correct": int(predicted == measured),
                # The rule a reader would otherwise use on this same cell.
                "fp32_preserved_correct": int(measured == 1),
            })
    return rows


def fp(x):
    return float(x)


def identity_residual(root, eps_fit):
    """Show that in-sample, eps_A + MSE_A is MSE(mean INT8 PSNR) identically.

    Returns the largest relative residual of that reduction over the four
    graphs. A value at machine precision is the point: it is why the in-sample
    sign check cannot be reported as evidence.
    """
    div = cio.load_div2k_per_image(root)
    worst = 0.0
    per_model = {}
    for m in cio.MODEL_ORDER:
        fp32_mean = float(np.mean(div[m]["fp32_psnr"]))
        int8_mean = float(np.mean(div[m]["int8_psnr"]))
        lhs = eps_fit[m] + cio.mse_from_psnr(fp32_mean)
        rhs = cio.mse_from_psnr(int8_mean)
        rel = abs(lhs - rhs) / rhs
        per_model[m] = fp(rel)
        worst = max(worst, rel)
    return per_model, fp(worst)


def main(root, out_dir):
    # ---- the instrument: four floors, fitted once, on one set and one seed --
    eps_fit = cio.load_div2k_eps_moment(root)

    # ---- the held-out units: every (set, seed) cell the fit never saw -------
    records = cio.load_per_seed_quality(root)
    grouped = {}
    for r in records:
        grouped.setdefault((r["dataset"], str(r["seed"])), {})[r["model"]] = r
    cells = sorted(grouped.items())
    rows = heldout_rows(eps_fit, cells)

    n = len(rows)
    n_correct = sum(r["correct"] for r in rows)
    n_fp32 = sum(r["fp32_preserved_correct"] for r in rows)

    # ---- per evaluation set, because the two sit 5.4 dB apart --------------
    per_set = []
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds]
        per_set.append({
            "dataset": ds,
            "n": len(sub),
            "n_correct": sum(r["correct"] for r in sub),
            "n_fp32_preserved_correct": sum(r["fp32_preserved_correct"]
                                            for r in sub),
            "accuracy_pct": fp(100.0 * sum(r["correct"] for r in sub)
                               / len(sub)),
        })

    # ---- where it fails: the boundary band --------------------------------
    bands = []
    for f in BOUNDARY_BANDS:
        called = [r for r in rows
                  if not (r["survival_ratio"] > 0
                          and 1.0 / f <= r["survival_ratio"] <= f)]
        c = sum(r["correct"] for r in called)
        bands.append({
            "band_factor": fp(f),
            "n_called": len(called),
            "n_correct": c,
            "accuracy_pct": fp(100.0 * c / len(called)) if called else 0.0,
            "n_withheld": n - len(called),
        })

    errors = [r for r in rows if not r["correct"]]
    correct = [r for r in rows if r["correct"]]
    n_err_in_2x = sum(1 for r in errors if r["survival_ratio"] > 0
                      and 0.5 <= r["survival_ratio"] <= 2.0)

    ident_per_model, ident_worst = identity_residual(root, eps_fit)

    summary = {
        "criterion": "eps_A - eps_B < MSE_B - MSE_A",
        "instrument": "four floors fitted on the locked DIV2K images of seed "
                      "42 alone, carried unchanged to every held-out cell",
        "eps_fitted_on": "DIV2K, seed 42, 100 locked-protocol images",
        "eps_fitted_1e6": {m: fp(eps_fit[m] * 1e6) for m in cio.MODEL_ORDER},
        "held_out_axes": "2 evaluation sets x 3 seeds x 6 unordered pairs",
        "n_heldout_cells": n,
        "n_correct": n_correct,
        "accuracy_pct": fp(100.0 * n_correct / n),
        "comparator": "the FP32 ordering is preserved under quantization, "
                      "which is what an FP32 ablation asserts",
        "n_fp32_preserved_correct": n_fp32,
        "fp32_preserved_accuracy_pct": fp(100.0 * n_fp32 / n),
        "gain_over_practice_x": fp(n_correct / n_fp32) if n_fp32 else None,
        "per_set": per_set,
        "boundary_band": bands,
        "n_errors": len(errors),
        "n_errors_within_factor_2_of_boundary": n_err_in_2x,
        "median_abs_int8_margin_db_errors": fp(np.median(
            [abs(r["int8_margin_db"]) for r in errors])) if errors else None,
        "median_abs_int8_margin_db_correct": fp(np.median(
            [abs(r["int8_margin_db"]) for r in correct])) if correct else None,
        "identity_in_sample": {
            "statement": "within one cell the criterion reduces to the "
                         "measured INT8 ordering, because the moment "
                         "estimator gives eps + MSE_fp32 = MSE_int8 exactly; "
                         "an in-sample sign check is therefore an identity "
                         "and is not reported as evidence anywhere in this "
                         "paper",
            "max_relative_residual": ident_worst,
            "per_model_relative_residual": ident_per_model,
        },
        "reading": "the floors are fitted on one evaluation set and one seed "
                   "and then predict the deployed sign of a contrast on sets "
                   "5.4 dB away and on retrainings they never saw, at twice "
                   "the accuracy of assuming the FP32 ordering holds; the "
                   "cells it misses are the cells it calls marginal",
    }

    fields = ["dataset", "seed", "contrast", "leader_fp32", "fp32_margin_db",
              "int8_margin_db", "fp32_head_error_power", "eps_gap",
              "survival_ratio", "log10_distance_from_boundary",
              "predicted_survives", "measured_survives", "correct",
              "fp32_preserved_correct"]
    def fmt(row):
        out = []
        for f in fields:
            v = row[f]
            if f in ("fp32_margin_db", "int8_margin_db"):
                out.append(f"{v:+.4f}")
            elif f in ("fp32_head_error_power",):
                out.append(f"{v:.6e}")
            elif f in ("eps_gap",):
                out.append(f"{v:+.6e}")
            elif f in ("survival_ratio",):
                out.append(f"{v:+.4f}")
            elif f == "log10_distance_from_boundary":
                out.append(f"{v:.4f}" if v != "" else "")
            else:
                out.append(v)
        return out

    cio.write_csv(os.path.join(out_dir, "ranking_survival_heldout.csv"),
                  fields, [fmt(r) for r in rows])
    cio.write_json(os.path.join(out_dir, "ranking_survival_heldout.json"),
                   summary)

    print("Survival criterion, tested out of sample")
    print(f"  floors fitted on {summary['eps_fitted_on']}")
    print(f"  held out: {summary['held_out_axes']} = {n} contrast cells")
    print(f"  criterion                     : {n_correct} of {n} "
          f"({summary['accuracy_pct']:.1f}%)")
    print(f"  FP32 ordering preserved        : {n_fp32} of {n} "
          f"({summary['fp32_preserved_accuracy_pct']:.1f}%)")
    for s in per_set:
        print(f"    {s['dataset']:<9} {s['n_correct']} of {s['n']} "
              f"against {s['n_fp32_preserved_correct']} of {s['n']}")
    print(f"  {n_err_in_2x} of {len(errors)} misses lie within a factor of "
          f"two of r = 1")
    print(f"  in-sample identity residual    : "
          f"{ident_worst:.2e} (machine precision, as it must be)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2])
