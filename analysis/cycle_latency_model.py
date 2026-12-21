#!/usr/bin/env python3
"""A latency screen that costs no device time per candidate.

The structural proxy for the error floor asks whether a quantity can be read
off the compiled graph instead of measured. The deployment side has the same
question and a better answer, because the profiler's accounting identity makes
it precise: accelerator operator time is the compiled cycle count divided by a
single nominal clock per target, and the measured mean latency is that operator
time divided by an execution-overlap factor. Written out,

    latency(config, target) = cycles(config) / (clock(target) x k(target)),

the only unknown is one scalar k per target. Two things make the identity
useful rather than circular.

  1. The compiled cycle count of a configuration is nearly a property of the
     configuration alone: across the five targets it varies by a small factor,
     far less than the latency does. One compile and profile anywhere gives it.

  2. k is a property of the target. Calibrated on three configurations of a
     target and applied to the fourth, the rule predicts the held-out
     configuration's mean latency to a few per cent. Calibrated on a target and
     carried to another target it does worse by several times, so k has to be
     measured once per target and cannot be assumed.

The recipe is therefore: profile a few candidates on each target once to fix k,
then rank every further candidate from its compiled cycle count at no device
cost. The leave-one-out error bounds what that ranking is worth, and the
cross-target error says what it is not worth. The same evidence that gives the
rule also bounds it: the error is of the order of the smallest contrasts this
paper resolves, so the free screen ranks candidates that differ by more than a
few per cent in latency and must not be used to settle a near-tie, which is the
same boundary the free structural proxy for the error floor has.

Usage:  python3 -I analysis/cycle_latency_model.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_profiler_jobs(root)
    cells = cio.jobs_by_cell(jobs)
    cell = {}
    for key, group in cells.items():
        cell[key] = {
            "cycles": float(np.mean([j["operator_cycles"] for j in group])),
            "latency_ms": float(np.mean([j["samples_ms"].mean() for j in group])),
            "n_jobs": len(group),
        }

    # ---- 1. is the cycle count a property of the configuration? ----
    cyc_rows = []
    for m in cio.MODEL_ORDER:
        vals = np.array([cell[(m, s)]["cycles"] for s in cio.SOCS])
        lats = np.array([cell[(m, s)]["latency_ms"] for s in cio.SOCS])
        cyc_rows.append([m, f"{vals.mean():.0f}", f"{vals.max() / vals.min():.4f}",
                         f"{100 * vals.std(ddof=1) / vals.mean():.2f}",
                         f"{lats.max() / lats.min():.4f}"])
    cio.write_csv(os.path.join(out_dir, "cycle_latency_cycle_portability.csv"),
                  ["model", "mean_cycles", "cycles_max_over_min", "cycles_cv_pct",
                   "latency_max_over_min"], cyc_rows)

    def overlap(soc, models):
        """k(target) from the given configurations of that target."""
        vals = []
        for m in models:
            c = cell[(m, soc)]
            op_ms = c["cycles"] / (cio.NOMINAL_CLOCK_GHZ[soc] * 1e6)
            vals.append(op_ms / c["latency_ms"])
        return float(np.mean(vals))

    k_full = {s: overlap(s, cio.MODEL_ORDER) for s in cio.SOCS}

    # ---- 2. leave-one-configuration-out, within a target ----
    loo_rows, loo_err = [], []
    for soc in cio.SOCS:
        for m in cio.MODEL_ORDER:
            others = [x for x in cio.MODEL_ORDER if x != m]
            k = overlap(soc, others)
            pred = cell[(m, soc)]["cycles"] / (cio.NOMINAL_CLOCK_GHZ[soc] * 1e6) / k
            meas = cell[(m, soc)]["latency_ms"]
            err = 100.0 * abs(pred - meas) / meas
            loo_err.append(err)
            loo_rows.append([m, soc, f"{k:.4f}", f"{pred:.3f}", f"{meas:.3f}",
                             f"{err:.2f}"])
    cio.write_csv(os.path.join(out_dir, "cycle_latency_within_target_loo.csv"),
                  ["held_out_model", "soc", "k_from_other_three",
                   "predicted_ms", "measured_ms", "abs_error_pct"], loo_rows)

    # does it get the latency ordering of the four configurations right?
    tau_within = []
    for soc in cio.SOCS:
        pred = [cell[(m, soc)]["cycles"] for m in cio.MODEL_ORDER]
        meas = [cell[(m, soc)]["latency_ms"] for m in cio.MODEL_ORDER]
        tau_within.append(stats.kendalltau(pred, meas).statistic)

    # ---- 3. cross-target transfer ----
    cross_rows, cross_err, cross_tau = [], [], []
    for src in cio.SOCS:
        for dst in cio.SOCS:
            if src == dst:
                continue
            errs = []
            for m in cio.MODEL_ORDER:
                pred = (cell[(m, src)]["cycles"]
                        / (cio.NOMINAL_CLOCK_GHZ[dst] * 1e6) / k_full[dst])
                meas = cell[(m, dst)]["latency_ms"]
                errs.append(100.0 * abs(pred - meas) / meas)
            cross_err.extend(errs)
            tau = stats.kendalltau(
                [cell[(m, src)]["cycles"] for m in cio.MODEL_ORDER],
                [cell[(m, dst)]["latency_ms"] for m in cio.MODEL_ORDER]).statistic
            cross_tau.append(tau)
            cross_rows.append([src, dst, f"{float(np.mean(errs)):.2f}",
                               f"{float(np.max(errs)):.2f}", f"{tau:+.3f}"])
    cio.write_csv(os.path.join(out_dir, "cycle_latency_cross_target.csv"),
                  ["cycles_from", "predicted_target", "mean_abs_error_pct",
                   "max_abs_error_pct", "kendall_tau_of_ordering"], cross_rows)

    # k against release order: is it predictable from the generation?
    order = [cio.SOC_GENERATION[s] for s in cio.SOCS]
    k_vals = [k_full[s] for s in cio.SOCS]
    k_trend = stats.spearmanr(order, k_vals)

    # a transfer rule for a target with no profile at all: k from the others
    naive_err = []
    for soc in cio.SOCS:
        k = float(np.mean([k_full[s] for s in cio.SOCS if s != soc]))
        for m in cio.MODEL_ORDER:
            pred = cell[(m, soc)]["cycles"] / (cio.NOMINAL_CLOCK_GHZ[soc] * 1e6) / k
            meas = cell[(m, soc)]["latency_ms"]
            naive_err.append(100.0 * abs(pred - meas) / meas)

    summary = {
        "protocol": {
            "n_jobs": len(jobs),
            "n_cells": len(cell),
            "model": "latency = cycles / (clock x k), clock recovered per "
                     "target in results/cycle_cost_model.json",
            "source": "multiseed_evidence/aihub_multiseed_v1/.../profiler_raw_*.json",
        },
        "cycle_portability": {
            r[0]: {"mean_cycles": float(r[1]),
                   "cycles_max_over_min": float(r[2]),
                   "cycles_cv_pct": float(r[3]),
                   "latency_max_over_min": float(r[4])} for r in cyc_rows
        },
        "overlap_factor": {s: round(k_full[s], 4) for s in cio.SOCS},
        "overlap_against_release_order": {
            "spearman_rho": round(float(k_trend.statistic), 3),
            "p": float(k_trend.pvalue),
        },
        "within_target_loo": {
            "mean_abs_error_pct": round(float(np.mean(loo_err)), 2),
            "median_abs_error_pct": round(float(np.median(loo_err)), 2),
            "max_abs_error_pct": round(float(np.max(loo_err)), 2),
            "n_held_out_cells": len(loo_err),
            "kendall_tau_of_ordering_per_target": [round(float(t), 3)
                                                   for t in tau_within],
            "mean_kendall_tau": round(float(np.mean(tau_within)), 3),
        },
        "cross_target": {
            "mean_abs_error_pct": round(float(np.mean(cross_err)), 2),
            "median_abs_error_pct": round(float(np.median(cross_err)), 2),
            "max_abs_error_pct": round(float(np.max(cross_err)), 2),
            "n_predictions": len(cross_err),
            "mean_kendall_tau": round(float(np.mean(cross_tau)), 3),
            "penalty_over_within_target": round(
                float(np.mean(cross_err) / np.mean(loo_err)), 1),
        },
        "unprofiled_target": {
            "mean_abs_error_pct": round(float(np.mean(naive_err)), 2),
            "max_abs_error_pct": round(float(np.max(naive_err)), 2),
            "reading": "k from the other four targets, i.e. a target on which "
                       "nothing was profiled at all",
        },
        "boundary": "the within-target error is of the order of the smallest "
                    "latency contrasts this paper resolves, so the free screen "
                    "ranks candidates that differ by more than a few per cent "
                    "and must not settle a near-tie",
    }
    cio.write_json(os.path.join(out_dir, "cycle_latency_model.json"), summary)

    # ---- console account ----
    print("a latency screen that costs no device time per candidate")
    print(f"  {len(jobs)} profiles, {len(cell)} cells\n")
    print("1. the compiled cycle count is nearly a property of the configuration")
    for r in cyc_rows:
        print(f"  {r[0]:11s} cycles vary {r[2]}x across the five targets where "
              f"latency varies {r[4]}x")
    print("\n  overlap factor k per target: " + " ".join(
        f"{s}={k_full[s]:.3f}" for s in cio.SOCS))
    o = summary["overlap_against_release_order"]
    print(f"  k against release order: Spearman {o['spearman_rho']:+.3f} "
          f"(p={o['p']:.3g})")
    w = summary["within_target_loo"]
    print("\n2. leave-one-configuration-out within a target")
    print(f"  mean abs error {w['mean_abs_error_pct']:.2f}%, median "
          f"{w['median_abs_error_pct']:.2f}%, worst {w['max_abs_error_pct']:.2f}% "
          f"over {w['n_held_out_cells']} held-out cells")
    print(f"  ordering of the four configurations: mean Kendall tau "
          f"{w['mean_kendall_tau']:+.3f}")
    c = summary["cross_target"]
    print("\n3. cross-target transfer")
    print(f"  mean abs error {c['mean_abs_error_pct']:.2f}%, worst "
          f"{c['max_abs_error_pct']:.2f}% over {c['n_predictions']} predictions: "
          f"{c['penalty_over_within_target']:.1f}x the within-target error")
    print(f"  ordering still carried at mean Kendall tau {c['mean_kendall_tau']:+.3f}")
    u = summary["unprofiled_target"]
    print(f"  on a target with no profile at all: mean "
          f"{u['mean_abs_error_pct']:.1f}%, worst {u['max_abs_error_pct']:.1f}%")
    print("\n  verdict: one scalar per target buys the latency of every further "
          "candidate from the\n           compiler, and that scalar does not "
          "transfer between targets")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
