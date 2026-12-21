#!/usr/bin/env python3
"""The reporting ladder as a budget: what each quantity costs in service time.

Section VIII-F prices thirteen quantities a deployment paper prints in jobs per
arm: one job resolves a two per cent difference in accelerator time, four in the
minimum latency, and four hundred and two in peak memory. A job count is the
right unit for a statistician and the wrong one for whoever has to schedule the
work, because a profiling job is not instantaneous and is not free. The shipped
job records carry a submission and a completion timestamp, so the conversion is
available without any new measurement: the two hundred jobs of the repeated grid
took a measured distribution of wall-clock durations on the vendor's service,
and multiplying the ladder by it turns a job count into hours.

The result changes which rows of that table are practical. Resolving two per
cent of accelerator operator time costs about an hour for a contrast; resolving
two per cent of peak memory costs a few hundred, on one target, for one pair of
candidates, before the same grid is repeated on any further target. Nothing in
the ladder's ordering changes --- it is a linear rescaling of it --- but the two
orders of magnitude the ladder spans become two orders of magnitude of calendar
time, which is the form in which the choice between reporting a quantity and
omitting it is actually made.

The durations are the service's queue plus execution as this project observed
it, on one vendor at one time, submitted without reserved capacity, so they size
this study's own experience rather than a quoted service level. They are
reported as a distribution for that reason, and the ladder is costed at the
median with the interquartile range beside it.

Usage:  python3 -I analysis/profiling_service_cost.py <project_root> <out_dir>
"""

import csv
import datetime as dt
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Target grid the costing assumes: both arms of one contrast on one target.
ARMS_PER_CONTRAST = 2


def job_durations_minutes(root):
    """Wall-clock minutes from submission to completion, per repeated job."""
    out = []
    for study in ("01_fresh_depth_b1_vs_b2",
                  "02_fresh_global_skip_vs_baseline"):
        path = os.path.join(root, "reproducibility_package", study,
                            "profiling_and_aihub", "all_jobs.json")
        with open(path) as fh:
            for rec in json.load(fh):
                a = rec.get("submission_time_utc")
                b = rec.get("completion_time_utc")
                if not a or not b:
                    continue
                delta = (dt.datetime.fromisoformat(b)
                         - dt.datetime.fromisoformat(a)).total_seconds()
                out.append({"soc": rec["soc"], "model": rec["model_key"],
                            "minutes": delta / 60.0})
    return out


def main(root, out_dir):
    durations = job_durations_minutes(root)
    minutes = np.asarray([d["minutes"] for d in durations])
    n_jobs_total = len(cio.load_repeated_jobs(root))
    median = float(np.median(minutes))
    q1, q3 = (float(np.percentile(minutes, 25)),
              float(np.percentile(minutes, 75)))

    with open(os.path.join(root, "results", "reporting_rules.csv"),
              newline="") as fh:
        ladder = list(csv.DictReader(fh))

    rows = []
    for row in ladder:
        n = int(row["jobs_for_2pct"])
        rows.append({
            "quantity": row["quantity"],
            "kind": row["kind"],
            "icc1": float(row["icc1"]),
            "jobs_for_2pct": n,
            "service_hours_per_arm": n * median / 60.0,
            "service_hours_per_contrast": ARMS_PER_CONTRAST * n * median / 60.0,
            "service_hours_per_contrast_q1":
                ARMS_PER_CONTRAST * n * q1 / 60.0,
            "service_hours_per_contrast_q3":
                ARMS_PER_CONTRAST * n * q3 / 60.0,
            "service_hours_five_targets":
                len(cio.SOCS) * ARMS_PER_CONTRAST * n * median / 60.0,
        })

    cheapest = min(rows, key=lambda r: r["jobs_for_2pct"])
    dearest = max(rows, key=lambda r: r["jobs_for_2pct"])
    ten_job = ARMS_PER_CONTRAST * 10 * median / 60.0

    summary = {
        "n_jobs_with_timestamps": len(minutes),
        "n_jobs_total": n_jobs_total,
        "job_minutes_median": median,
        "job_minutes_mean": float(minutes.mean()),
        "job_minutes_q1": q1,
        "job_minutes_q3": q3,
        "job_minutes_min": float(minutes.min()),
        "job_minutes_max": float(minutes.max()),
        "total_service_hours_observed": float(minutes.sum() / 60.0),
        "arms_per_contrast": ARMS_PER_CONTRAST,
        "hours_per_contrast_cheapest": cheapest["service_hours_per_contrast"],
        "cheapest_quantity": cheapest["quantity"],
        "hours_per_contrast_dearest": dearest["service_hours_per_contrast"],
        "dearest_quantity": dearest["quantity"],
        "cost_span": (dearest["service_hours_per_contrast"]
                      / cheapest["service_hours_per_contrast"]),
        "hours_for_one_ten_job_contrast": ten_job,
        "hours_for_the_shipped_grid": float(minutes.sum() / 60.0),
        "ladder": rows,
    }
    cio.write_json(os.path.join(out_dir, "profiling_service_cost.json"),
                   summary)
    cio.write_csv(
        os.path.join(out_dir, "profiling_service_cost.csv"),
        ["quantity", "kind", "icc1", "jobs_for_2pct", "service_hours_per_arm",
         "service_hours_per_contrast", "service_hours_five_targets"],
        [[r["quantity"], r["kind"], f"{r['icc1']:.4f}", r["jobs_for_2pct"],
          f"{r['service_hours_per_arm']:.1f}",
          f"{r['service_hours_per_contrast']:.1f}",
          f"{r['service_hours_five_targets']:.1f}"] for r in rows])
    cio.write_csv(
        os.path.join(out_dir, "profiling_job_duration.csv"),
        ["statistic", "minutes"],
        [["n_jobs", len(minutes)], ["median", f"{median:.1f}"],
         ["mean", f"{minutes.mean():.1f}"], ["q1", f"{q1:.1f}"],
         ["q3", f"{q3:.1f}"], ["min", f"{minutes.min():.1f}"],
         ["max", f"{minutes.max():.1f}"]])

    print("the reporting ladder costed in profiling-service time")
    print(f"\n1. what one job cost on this service, over "
          f"{len(minutes)} of the {n_jobs_total} repeated jobs")
    print(f"  median {median:.1f} min, mean {minutes.mean():.1f}, "
          f"IQR {q1:.1f}-{q3:.1f}, range {minutes.min():.1f}-"
          f"{minutes.max():.1f}")
    print(f"  the shipped grid therefore cost "
          f"{summary['total_service_hours_observed']:.1f} service-hours, and "
          f"one ten-job contrast costs {ten_job:.1f}")

    print(f"\n2. the cost of resolving a 2% difference in each quantity")
    print(f"  {'quantity':28s}{'ICC(1)':>8s}{'jobs':>6s}"
          f"{'h / arm':>9s}{'h / contrast':>14s}{'h / 5 targets':>15s}")
    for r in rows:
        print(f"  {r['quantity']:28s}{r['icc1']:8.4f}"
              f"{r['jobs_for_2pct']:6d}{r['service_hours_per_arm']:9.1f}"
              f"{r['service_hours_per_contrast']:14.1f}"
              f"{r['service_hours_five_targets']:15.1f}")
    print(f"  so the ladder spans {summary['cost_span']:.0f}x in calendar cost: "
          f"{cheapest['service_hours_per_contrast']:.1f} h to establish 2% of "
          f"{cheapest['quantity']},\n  "
          f"{dearest['service_hours_per_contrast']:.0f} h for 2% of "
          f"{dearest['quantity']}, on one target and for one pair of candidates")
    print("\n  verdict: the two orders of magnitude the ladder spans are two "
          "orders of\n           magnitude of service time, which is where "
          "the reporting choice is made")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
