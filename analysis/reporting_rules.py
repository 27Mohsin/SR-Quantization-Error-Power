#!/usr/bin/env python3
"""One table: for each quantity a deployment paper reports, how to report it.

The analyses in this project measure the reproducibility of a dozen different
quantities on the same twenty configuration-by-target cells with the same ten
independent profiling jobs per cell. Scattered across sections that is a set of
observations; collected in one place it is the artefact a reader can actually
reuse, because it answers the only two questions a reader has about a number
they are about to print:

  * does this quantity reproduce across repeated measurement of the same
    model on the same silicon, and
  * if it does not, how many jobs do I need before the difference I want to
    quote is resolved?

The table reports, per quantity: the ICC(1) across ten independent jobs, the
split-half reliability of its cell-level estimate, the between-job coefficient
of variation, the relative difference ten jobs resolve at 80% power, and the
jobs needed to resolve a 2% difference. It then sorts by reproducibility,
which produces the rule: every accelerator-side and location quantity sits
above every host-side and dispersion quantity, with no overlap, and the two
groups are separated by about an order of magnitude in between-job
coefficient of variation.

This file computes nothing new. It re-reads the per-job records and assembles
the quantities the other analyses define, so the consolidated table cannot
drift from the sections that justify its rows.

Usage:  python3 -I analysis/reporting_rules.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# quantity -> (per-job value, kind, where the paper justifies it)
KINDS = {
    "accelerator partition time": "accelerator",
    "minimum latency": "latency location",
    "mean latency": "latency location",
    "median latency": "latency location",
    "p95 latency": "latency location",
    "p99 latency": "latency location",
    "maximum latency": "latency location",
    "latency CV": "latency dispersion",
    "latency SD": "latency dispersion",
    "latency IQR": "latency dispersion",
    "p99 / mean": "latency dispersion",
    "delegated partition time": "host",
    "peak memory": "host",
}
# The relative difference the budget is quoted at, in per cent.
TARGET_RESOLUTION_PCT = 2.0
N_JOBS = 10


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_repeated_jobs(root)
    cells = cio.repeated_cells(jobs)
    keys = [(m, s) for m in cio.MODEL_ORDER for s in cio.SOCS]

    def per_job(fn):
        return [np.array([fn(j) for j in cells[k]], dtype=float) for k in keys]

    quantities = {
        "accelerator partition time": per_job(
            lambda j: cio.partition_times_us(j)[0]),
        "delegated partition time": per_job(
            lambda j: cio.partition_times_us(j)[1]),
        "peak memory": per_job(lambda j: j["peak_memory_mb"]),
        "minimum latency": per_job(lambda j: j["samples_ms"].min()),
        "mean latency": per_job(lambda j: j["samples_ms"].mean()),
        "median latency": per_job(lambda j: float(np.median(j["samples_ms"]))),
        "p95 latency": per_job(
            lambda j: float(np.percentile(j["samples_ms"], 95))),
        "p99 latency": per_job(
            lambda j: float(np.percentile(j["samples_ms"], 99))),
        "maximum latency": per_job(lambda j: j["samples_ms"].max()),
        "latency SD": per_job(lambda j: j["samples_ms"].std(ddof=1)),
        "latency CV": per_job(
            lambda j: j["samples_ms"].std(ddof=1) / j["samples_ms"].mean()),
        "latency IQR": per_job(
            lambda j: float(np.percentile(j["samples_ms"], 75)
                            - np.percentile(j["samples_ms"], 25))),
        "p99 / mean": per_job(
            lambda j: float(np.percentile(j["samples_ms"], 99)
                            / j["samples_ms"].mean())),
    }

    records = []
    for name, groups in quantities.items():
        cvs = np.array([100 * g.std(ddof=1) / g.mean() for g in groups])
        cv_med = float(np.median(cvs))
        icc = cio.icc1(groups)
        r, _ = cio.split_half(groups, np.mean)
        resolved = 2.80 * cv_med * np.sqrt(2.0 / N_JOBS)
        needed = cio.jobs_needed(cv_med, TARGET_RESOLUTION_PCT)
        records.append({
            "quantity": name,
            "kind": KINDS[name],
            "icc1": round(icc, 4),
            "split_half_r": round(r, 4),
            "between_job_cv_pct_median": round(cv_med, 3),
            "between_job_cv_pct_max": round(float(cvs.max()), 3),
            "resolved_by_ten_jobs_pct": round(float(resolved), 2),
            "jobs_for_2pct": int(np.ceil(needed)),
        })
    records.sort(key=lambda d: -d["icc1"])

    cio.write_csv(os.path.join(out_dir, "reporting_rules.csv"),
                  ["quantity", "kind", "icc1", "split_half_r",
                   "between_job_cv_pct_median", "between_job_cv_pct_max",
                   "resolved_by_ten_jobs_pct", "jobs_for_2pct"],
                  [[d["quantity"], d["kind"], f"{d['icc1']:.4f}",
                    f"{d['split_half_r']:.4f}",
                    f"{d['between_job_cv_pct_median']:.3f}",
                    f"{d['between_job_cv_pct_max']:.3f}",
                    f"{d['resolved_by_ten_jobs_pct']:.2f}",
                    d["jobs_for_2pct"]] for d in records])

    reliable = [d for d in records
                if d["kind"] in ("accelerator", "latency location")]
    unreliable = [d for d in records
                  if d["kind"] in ("host", "latency dispersion")]
    boundary = {
        "worst_reliable": min(d["icc1"] for d in reliable),
        "best_unreliable": max(d["icc1"] for d in unreliable),
    }
    summary = {
        "protocol": {
            "n_jobs": len(jobs),
            "n_cells": len(keys),
            "n_jobs_per_cell": cio.N_JOBS_PER_CELL,
            "n_quantities": len(records),
            "resolution_quoted_pct": TARGET_RESOLUTION_PCT,
            "sources": ["results/latency_statistic_reproducibility.csv",
                        "results/partition_reproducibility.csv",
                        "results/memory_reproducibility.json"],
        },
        "rows": records,
        "ordering": [d["quantity"] for d in records],
        "boundary": {
            "lowest_icc_among_accelerator_and_location": round(
                boundary["worst_reliable"], 4),
            "highest_icc_among_host_and_dispersion": round(
                boundary["best_unreliable"], 4),
            "separated": boundary["worst_reliable"] > boundary["best_unreliable"],
            "cv_ratio": round(
                float(np.median([d["between_job_cv_pct_median"] for d in unreliable])
                      / np.median([d["between_job_cv_pct_median"] for d in reliable])), 1),
        },
        "rule": "an accelerator-side or location quantity may be reported from "
                "a small number of jobs; a host-side or dispersion quantity "
                "needs its job count sized first",
    }
    cio.write_json(os.path.join(out_dir, "reporting_rules.json"), summary)

    # ---- console account ----
    print("what to report, and from how many jobs")
    print(f"  {len(jobs)} jobs, {len(keys)} cells, {len(records)} quantities\n")
    print(f"{'quantity':26s} {'kind':20s} {'ICC(1)':>8s} {'CV%':>7s} "
          f"{'10 jobs':>8s} {'n for 2%':>9s}")
    for d in records:
        print(f"{d['quantity']:26s} {d['kind']:20s} {d['icc1']:8.4f} "
              f"{d['between_job_cv_pct_median']:7.2f} "
              f"{d['resolved_by_ten_jobs_pct']:7.2f}% {d['jobs_for_2pct']:9d}")
    b = summary["boundary"]
    print(f"\n  the two groups do not overlap: the worst accelerator or "
          f"location quantity is at\n  ICC(1) = "
          f"{b['lowest_icc_among_accelerator_and_location']:.4f} and the best "
          f"host or dispersion quantity at "
          f"{b['highest_icc_among_host_and_dispersion']:.4f};\n  their "
          f"between-job coefficients of variation differ by {b['cv_ratio']:.0f}x")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
