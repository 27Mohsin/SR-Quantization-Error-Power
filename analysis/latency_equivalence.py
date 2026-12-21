#!/usr/bin/env python3
"""What a latency contrast says when it fails to reject, and what one run cannot say.

Section VIII-D reports two of its ten target-by-contrast cells as unresolved
under Holm control. "Unresolved" is a statement about the test and not about the
hardware, and the same ten jobs per arm that failed to reject also bound how
large the difference can be. This file inverts every cell into two one-sided
tests, exactly as Section VII does for the seed-level quality contrasts, so that
each of the ten reads as an interval rather than as a verdict. The two
near-ties then say something a reader can use: on the newest target the two
architectural changes this work studies are equivalent to within a bound of a
couple of per cent, which is the honest form of "the change stopped mattering".

The same between-job spread answers the question the single-run error rate
raises but does not close. Section VIII-D enumerates how often one profiling run
reverses a resolved sign; a reader planning their own study needs the threshold
rather than the rate. Under the normal approximation already used for the
job-count rule, n jobs per arm resolve a relative difference of
2.80 * CV * sqrt(2/n) at 80% power and alpha = 0.05, so n = 1 gives a smallest
resolvable difference that depends on nothing but the measured between-job CV.
At the median cell that floor is well above the magnitude of most published
architectural claims on this stack, and at the worst cell it is above every
contrast this work resolves. A leaderboard built from one run per entry cannot
separate entries closer than that, whatever the entries are.

Both quantities are computed from the 200-job grid of the seed-42 checkpoints,
so both inherit its boundaries: one vendor's profiling service, fixed
checkpoints, and a normal approximation calibrated on twenty cells.

Usage:  python3 -I analysis/latency_equivalence.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

CONTRASTS = [("B1", "B2"), ("GlobalSkip", "Baseline")]
ALPHA = 0.05
# Power and significance constants of the job-count rule of Section VIII-D,
# repeated here so the resolvable-difference floor is the same arithmetic.
Z_RULE = 2.80
# Job counts at which the smallest resolvable relative difference is tabulated.
JOB_POINTS = [1, 2, 3, 5, 10, 20, 50]


def tost_margin(xa, xb):
    """Smallest symmetric relative margin at which TOST rejects, in per cent.

    Two one-sided Welch tests at `ALPHA` reject non-equivalence against a
    margin m when |mean difference| + t_(1-alpha) * se <= m, so the smallest
    such m is that left-hand side. Expressed relative to the reference arm.
    """
    na, nb = len(xa), len(xb)
    va, vb = xa.var(ddof=1) / na, xb.var(ddof=1) / nb
    se = np.sqrt(va + vb)
    dof = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    diff = xa.mean() - xb.mean()
    margin = abs(diff) + stats.t.ppf(1.0 - ALPHA, dof) * se
    p_two_sided = 2.0 * stats.t.sf(abs(diff) / se, dof)
    return (100.0 * diff / xb.mean(), 100.0 * margin / xb.mean(),
            float(p_two_sided), float(dof))


def main(root, out_dir):
    jobs = cio.load_repeated_jobs(root)
    cells = cio.repeated_cells(jobs)
    job_means = {k: np.asarray([np.mean(j["samples_ms"]) for j in v])
                 for k, v in cells.items()}

    rows = []
    for a, b in CONTRASTS:
        for soc in cio.SOCS:
            xa, xb = job_means[(a, soc)], job_means[(b, soc)]
            diff_pct, margin_pct, p, dof = tost_margin(xa, xb)
            rows.append({
                "contrast": f"{a} - {b}",
                "soc": soc,
                "generation": cio.SOC_GENERATION[soc],
                "n_jobs_per_arm": int(min(len(xa), len(xb))),
                "difference_pct": diff_pct,
                "equivalence_margin_pct": margin_pct,
                "p_two_sided": p,
                "welch_dof": dof,
                "rejects_at_alpha": int(p < ALPHA),
            })

    unresolved = [r for r in rows if not r["rejects_at_alpha"]]
    resolved = [r for r in rows if r["rejects_at_alpha"]]

    # Between-job CV of the job mean, over the twenty cells, and the smallest
    # relative difference a given number of jobs per arm can resolve.
    cvs = {k: 100.0 * v.std(ddof=1) / v.mean() for k, v in job_means.items()}
    cv_values = np.asarray(sorted(cvs.values()))
    cv_median, cv_max = float(np.median(cv_values)), float(cv_values.max())

    def resolvable(cv, n):
        return Z_RULE * cv * np.sqrt(2.0 / n)

    floor = []
    for n in JOB_POINTS:
        floor.append({
            "n_jobs_per_arm": n,
            "resolvable_pct_median_cell": resolvable(cv_median, n),
            "resolvable_pct_worst_cell": resolvable(cv_max, n),
        })

    # How many of this work's own resolved contrasts a single run could have
    # established, as a check that the floor is binding rather than academic.
    single_floor = resolvable(cv_median, 1)
    below_floor = [r for r in resolved
                   if abs(r["difference_pct"]) < single_floor]

    summary = {
        "alpha": ALPHA,
        "n_cells": len(rows),
        "n_cells_rejecting": len(resolved),
        "n_cells_not_rejecting": len(unresolved),
        "equivalence_margin_pct_min": min(r["equivalence_margin_pct"]
                                          for r in rows),
        "equivalence_margin_pct_max": max(r["equivalence_margin_pct"]
                                          for r in rows),
        "unresolved_cells": [
            {"contrast": r["contrast"], "soc": r["soc"],
             "difference_pct": r["difference_pct"],
             "equivalence_margin_pct": r["equivalence_margin_pct"]}
            for r in unresolved],
        "tightest_unresolved_margin_pct": (
            min(r["equivalence_margin_pct"] for r in unresolved)
            if unresolved else None),
        "loosest_unresolved_margin_pct": (
            max(r["equivalence_margin_pct"] for r in unresolved)
            if unresolved else None),
        "between_job_cv_pct_median": cv_median,
        "between_job_cv_pct_min": float(cv_values.min()),
        "between_job_cv_pct_max": cv_max,
        "z_rule": Z_RULE,
        "single_run_resolvable_pct_median_cell": float(single_floor),
        "single_run_resolvable_pct_worst_cell": float(resolvable(cv_max, 1)),
        "n_resolved_contrasts_below_single_run_floor": len(below_floor),
        "resolved_contrasts_below_single_run_floor": [
            {"contrast": r["contrast"], "soc": r["soc"],
             "difference_pct": r["difference_pct"]} for r in below_floor],
        "resolvable_floor": floor,
        "cells": rows,
    }
    cio.write_json(os.path.join(out_dir, "latency_equivalence.json"), summary)
    cio.write_csv(
        os.path.join(out_dir, "latency_equivalence_bounds.csv"),
        ["contrast", "soc", "generation", "n_jobs_per_arm", "difference_pct",
         "equivalence_margin_pct", "p_two_sided", "rejects_at_alpha"],
        [[r["contrast"], r["soc"], r["generation"], r["n_jobs_per_arm"],
          f"{r['difference_pct']:+.2f}",
          f"{r['equivalence_margin_pct']:.2f}", f"{r['p_two_sided']:.3e}",
          r["rejects_at_alpha"]] for r in rows])
    cio.write_csv(
        os.path.join(out_dir, "single_run_resolution_limit.csv"),
        ["n_jobs_per_arm", "resolvable_pct_median_cell",
         "resolvable_pct_worst_cell"],
        [[f["n_jobs_per_arm"], f"{f['resolvable_pct_median_cell']:.2f}",
          f"{f['resolvable_pct_worst_cell']:.2f}"] for f in floor])

    print("latency contrasts as intervals, and the floor one run cannot cross")
    print(f"\n1. two one-sided tests at alpha = {ALPHA}, ten jobs per arm")
    print(f"  {'contrast':22s}{'soc':8s}{'difference':>11s}"
          f"{'equivalent within':>19s}  rejects")
    for r in rows:
        print(f"  {r['contrast']:22s}{r['soc']:8s}"
              f"{r['difference_pct']:+10.2f}%{r['equivalence_margin_pct']:18.2f}%"
              f"  {'yes' if r['rejects_at_alpha'] else 'no'}")
    print(f"  every cell carries a bound, from "
          f"{summary['equivalence_margin_pct_min']:.2f}% to "
          f"{summary['equivalence_margin_pct_max']:.2f}%")
    for r in unresolved:
        print(f"  {r['contrast']} on {r['soc']} does not reject and is "
              f"equivalent within +-{r['equivalence_margin_pct']:.2f}%")

    print(f"\n2. the smallest relative difference n jobs per arm can resolve")
    print(f"  between-job CV of the job mean: median {cv_median:.3f}%, "
          f"range {cv_values.min():.2f}-{cv_max:.2f}% over "
          f"{len(cv_values)} cells")
    print(f"  {'jobs/arm':>9s}{'median cell':>14s}{'worst cell':>13s}")
    for f in floor:
        print(f"  {f['n_jobs_per_arm']:9d}"
              f"{f['resolvable_pct_median_cell']:13.2f}%"
              f"{f['resolvable_pct_worst_cell']:12.2f}%")
    print(f"  so one run per arm resolves nothing below "
          f"{single_floor:.2f}% at the median cell and "
          f"{resolvable(cv_max, 1):.2f}% at the worst,")
    print(f"  and {len(below_floor)} of the {len(resolved)} contrasts this grid "
          f"does resolve lie below that floor:")
    for r in below_floor:
        print(f"    {r['contrast']:22s}{r['soc']:8s}"
              f"{r['difference_pct']:+7.2f}%")
    print("\n  verdict: a failure to reject is an interval, and a one-run "
          "leaderboard is a\n           ranking of entries it cannot tell "
          "apart")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
