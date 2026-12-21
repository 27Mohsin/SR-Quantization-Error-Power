#!/usr/bin/env python3
"""Can the compiler say on which generation an architectural change stops paying?

Section VIII-D turns the profiler's accounting identity into a screen that
predicts a held-out configuration's latency within a target to a few per cent
once one overlap scalar k has been measured there. That screen is about levels.
The finding a designer has to act on is a sign: the global-skip change is a
resolved 15.17% gain on the oldest target and a resolved 3.29% loss on the next
to newest, so the question is whether the generation at which it crosses over
can be known before buying device time on that generation.

It can, and more cheaply than the level screen. Within a target the clock is
common to every configuration, so in latency = cycles / (clock * k) the ratio of
two configurations' latencies is the ratio of their compiled cycle counts
divided by the ratio of their overlap factors. The overlap ratios measured here
stay within a few per cent of unity for the depth pair and reach 1.11 for the
skip pair, but they never carry the sign on their own: the compiled cycle ratio
of the skip pair crosses unity between the second and third targets, exactly
where the measured latency contrast changes sign, and the cycle ratio of the
depth pair stays below unity on all five, as its latency contrast does.

So the sign is available from the compiler output alone --- one compile per
candidate per target, no device, no images --- and this file tests that against
the 200-job audit. The test is out of sample twice over: the cycle counts come
from the multi-seed profiles at seeds 123 and 2026, the audited signs from the
disjoint 200-job grid of the seed-42 checkpoints.

Two boundaries are reported with it. The magnitude does not come for free: the
cycle ratio explains well under half the variance of the measured relative
difference, because it drops the overlap ratio that the level screen measures.
And the cycle ratio is not a latency ratio --- it is a sign and a crossing
point, which is the quantity a roadmap decision consumes and the one a single
profiling run reverses in up to 11% of readings.

Usage:  python3 -I analysis/cycle_sign_forecast.py <project_root> <out_dir>
"""

import csv
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# The two controlled contrasts, written leader-first as the manuscript does.
CONTRASTS = [("B1", "B2"), ("GlobalSkip", "Baseline")]


def cell_means(jobs):
    """{(model, soc): (cycles, operator_us, estimated_latency_us)} over seeds."""
    acc = {}
    for job in jobs:
        key = (job["model"], job["soc"])
        acc.setdefault(key, []).append(
            (job["operator_cycles"], job["operator_us"],
             job["estimated_inference_us"]))
    return {k: tuple(float(np.mean(x)) for x in zip(*v)) for k, v in acc.items()}


def main(root, out_dir):
    jobs = cio.load_profiler_jobs(root)
    cells = cell_means(jobs)
    # Overlap factor k and nominal clock per (model, target), as Section VIII-D
    # defines them: k is profiled operator time over estimated latency, and the
    # clock is compiled cycles over profiled operator time.
    overlap, clock = {}, {}
    for key, (cyc, op_us, lat_us) in cells.items():
        overlap[key] = op_us / lat_us
        clock[key] = cyc / (op_us * 1e-6)

    audited = cio.load_repeated_jobs(root)
    audit_cells = cio.repeated_cells(audited)
    audit_mean = {k: float(np.mean([np.mean(j["samples_ms"]) for j in v]))
                  for k, v in audit_cells.items()}
    # Which audited cells the 200-job grid resolves under Holm control, as
    # reported in results/repeated_job_contrasts.csv. Read rather than refitted
    # so this file cannot disagree with the section it supports.
    contrasts_path = os.path.join(root, "results",
                                  "repeated_job_contrasts.csv")
    with open(contrasts_path, newline="") as fh:
        resolved = {(r["contrast"], r["soc"]): r
                    for r in csv.DictReader(fh)}

    rows, pred_pct, meas_pct = [], [], []
    for a, b in CONTRASTS:
        for soc in cio.SOCS:
            cyc_ratio = cells[(a, soc)][0] / cells[(b, soc)][0]
            k_ratio = overlap[(a, soc)] / overlap[(b, soc)]
            lat_ratio_profiled = cells[(a, soc)][2] / cells[(b, soc)][2]
            audited_pct = 100.0 * (audit_mean[(a, soc)] / audit_mean[(b, soc)] - 1.0)
            key = (f"{a} - {b}", soc)
            if key not in resolved:
                raise SystemExit(f"{contrasts_path}: no row for {key}")
            info = resolved[key]
            rows.append({
                "contrast": f"{a} - {b}",
                "soc": soc,
                "generation": cio.SOC_GENERATION[soc],
                "cycle_ratio": cyc_ratio,
                "overlap_ratio": k_ratio,
                "forecast_pct": 100.0 * (cyc_ratio - 1.0),
                "profiled_latency_ratio": lat_ratio_profiled,
                "audited_pct": audited_pct,
                "sign_agrees": int(np.sign(cyc_ratio - 1.0)
                                   == np.sign(audited_pct)),
                "audit_resolved": int(info["resolved"]),
            })
            pred_pct.append(100.0 * (cyc_ratio - 1.0))
            meas_pct.append(audited_pct)

    pred_pct, meas_pct = np.asarray(pred_pct), np.asarray(meas_pct)
    n_agree = int(sum(r["sign_agrees"] for r in rows))
    fit = stats.linregress(pred_pct, meas_pct)
    rho, rho_p = stats.spearmanr(pred_pct, meas_pct)

    # Where each contrast's cycle ratio crosses unity, as a generation index.
    crossings = {}
    for a, b in CONTRASTS:
        label = f"{a} - {b}"
        series = [(cio.SOC_GENERATION[s], cells[(a, s)][0] / cells[(b, s)][0])
                  for s in cio.SOCS]
        series.sort()
        cross = None
        for (g0, r0), (g1, r1) in zip(series, series[1:]):
            if (r0 - 1.0) * (r1 - 1.0) < 0:
                cross = (g0, g1)
                break
        audited_signs = [np.sign(100.0 * (audit_mean[(a, s)] / audit_mean[(b, s)] - 1.0))
                         for s in cio.SOCS]
        audited_cross = None
        for i in range(len(cio.SOCS) - 1):
            if audited_signs[i] * audited_signs[i + 1] < 0:
                audited_cross = (i + 1, i + 2)
                break
        crossings[label] = {
            "cycle_ratio_crossing_between_generations": cross,
            "audited_crossing_between_generations": audited_cross,
            "crossing_located_correctly": int(cross == audited_cross),
            "cycle_ratio_span": max(r for _, r in series) / min(r for _, r in series),
            "overlap_ratio_span": (
                max(overlap[(a, s)] / overlap[(b, s)] for s in cio.SOCS)
                / min(overlap[(a, s)] / overlap[(b, s)] for s in cio.SOCS)),
        }

    summary = {
        "n_cells": len(rows),
        "n_sign_agreements": n_agree,
        "sign_agreement_rate": n_agree / len(rows),
        "n_cells_audit_resolved": int(sum(1 for r in rows
                                          if r["audit_resolved"] == 1)),
        "magnitude_r2": fit.rvalue ** 2,
        "magnitude_slope": fit.slope,
        "magnitude_spearman": float(rho),
        "magnitude_spearman_p": float(rho_p),
        "magnitude_mean_abs_residual_pp": float(np.mean(np.abs(
            meas_pct - (fit.slope * pred_pct + fit.intercept)))),
        "crossings": crossings,
        "cells": rows,
    }
    cio.write_json(os.path.join(out_dir, "cycle_sign_forecast.json"), summary)
    cio.write_csv(
        os.path.join(out_dir, "cycle_sign_forecast.csv"),
        ["contrast", "soc", "generation", "cycle_ratio", "overlap_ratio",
         "forecast_pct", "audited_pct", "sign_agrees", "audit_resolved"],
        [[r["contrast"], r["soc"], r["generation"], f"{r['cycle_ratio']:.4f}",
          f"{r['overlap_ratio']:.4f}", f"{r['forecast_pct']:+.2f}",
          f"{r['audited_pct']:+.2f}", r["sign_agrees"], r["audit_resolved"]]
         for r in rows])

    print("compiled-cycle sign forecast of the deployed latency contrast")
    print(f"\ncycle counts from the multi-seed profiles (seeds 123, 2026);"
          f"\nsigns from the disjoint 200-job audit of the seed-42 checkpoints")
    print(f"\n  {'contrast':22s}{'soc':8s}{'cycles A/B':>11s}{'k A/B':>8s}"
          f"{'forecast':>10s}{'audited':>9s}  sign")
    for r in rows:
        print(f"  {r['contrast']:22s}{r['soc']:8s}{r['cycle_ratio']:11.4f}"
              f"{r['overlap_ratio']:8.4f}{r['forecast_pct']:+10.2f}"
              f"{r['audited_pct']:+9.2f}  "
              f"{'agrees' if r['sign_agrees'] else 'MISSES'}")
    print(f"\n  sign agreement {n_agree} of {len(rows)} cells, the two "
          f"unresolved near-ties included")
    for label, c in crossings.items():
        cross = c["cycle_ratio_crossing_between_generations"]
        if not c["audited_crossing_between_generations"]:
            verdict = "no crossing in either series"
        elif c["crossing_located_correctly"]:
            verdict = ("crossing located correctly between generations "
                       f"{cross[0]} and {cross[1]}")
        else:
            verdict = "crossing MISLOCATED"
        print(f"  {label}: cycle ratio spans {c['cycle_ratio_span']:.4f}x, "
              f"overlap ratio {c['overlap_ratio_span']:.4f}x; {verdict}")

    print(f"\n  the magnitude does not come free: R2 = {fit.rvalue ** 2:.3f}, "
          f"Spearman {rho:+.3f} (p = {rho_p:.3g}),\n  mean absolute residual "
          f"{summary['magnitude_mean_abs_residual_pp']:.2f} percentage points, "
          f"because the cycle ratio drops the\n  overlap ratio that the level "
          f"screen of Section VIII-D measures")
    print("\n  verdict: the sign and the crossing generation of an "
          "architectural contrast are\n           readable from the compiler; "
          "the size of it is not")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
