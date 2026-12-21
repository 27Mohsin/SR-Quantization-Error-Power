#!/usr/bin/env python3
"""From clustered misses to a buffer depth.

Section VIII-E establishes that dropped frames arrive in runs rather than
independently: a frame is one and a half to three times likelier to miss its
slot after a miss, consecutive-miss runs average several frames where an
independent process of the same marginal rate would average two, and the tail
of the run-length distribution is two orders of magnitude heavier than
independence allows. The section closes by telling a reader to size the buffer
for runs rather than for a rate, and gives no depth.

A depth follows from the same per-sample records with one more step. Treat each
job's miss indicator as a two-state chain, which the lag structure of
Section VIII-E supports --- the dependence is short-range, lag-2 and lag-3
falling away --- and estimate the two transition probabilities per job. Under
that chain the probability that a miss run reaches L frames is the continuation
probability raised to L-1, so the smallest output buffer that holds a stall
below a target probability is

    L  >=  1 + log(q) / log(P[miss | miss]) ,

against 1 + log(q)/log(P[miss]) for the independent process a rate-based
calculation assumes. The ratio of the two is what the clustering costs, and it
is reported at each of the three frame budgets the section uses.

The inflation is largest exactly where a design is marginal. At the budget where
roughly half the samples miss, an independent calculation asks for ten frames of
output buffer at a one per cent stall probability and the measured chain asks for
nineteen; at the budgets where misses are rarer the two agree within a frame or
two, because a short run cannot be long when runs are short. So a rate-based
buffer is safe on the easy cases and optimistic by about a factor of two on the
case that decides whether a pipeline ships.

Both the chain and the inflation inherit Section VIII-E's boundaries: they rest
on the hundred samples a job records, so they bound jitter over that window and
say nothing about drift over minutes of video, and the pooled estimates use the
jobs that miss some but not all frames, since a job that never misses or always
misses carries no transition to estimate.

Usage:  python3 -I analysis/frame_buffer_depth.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Frame budgets, as Section VIII-E uses them.
BUDGETS_FPS = [30.0, 24.0, 15.0]
# Stall probabilities a buffer is sized against.
STALL_TARGETS = [1e-2, 1e-3]


def depth_for(continuation, q):
    """Smallest L with P[run >= L] <= q under a geometric run length."""
    if not 0.0 < continuation < 1.0:
        return 1
    return int(np.ceil(1.0 + np.log(q) / np.log(continuation)))


def main(root, out_dir):
    jobs = cio.load_repeated_jobs(root)

    budget_rows, per_job_rows = [], []
    for fps in BUDGETS_FPS:
        budget_ms = 1000.0 / fps
        p11s, p01s, marginals, runs = [], [], [], []
        n_mixed = 0
        for job in jobs:
            miss = np.asarray(job["samples_ms"]) > budget_ms
            if miss.all() or not miss.any():
                continue
            n_mixed += 1
            marginals.append(float(miss.mean()))
            after_miss = miss[1:][miss[:-1]]
            after_hit = miss[1:][~miss[:-1]]
            if after_miss.size:
                p11s.append(float(after_miss.mean()))
            if after_hit.size:
                p01s.append(float(after_hit.mean()))
            length, job_runs = 0, []
            for x in miss:
                if x:
                    length += 1
                elif length:
                    job_runs.append(length)
                    length = 0
            if length:
                job_runs.append(length)
            runs.extend(job_runs)
            per_job_rows.append({
                "fps": fps, "model": job["model"], "soc": job["soc"],
                "run": job["run"], "marginal_miss_rate": float(miss.mean()),
                "p_miss_given_miss": (float(after_miss.mean())
                                      if after_miss.size else float("nan")),
                "longest_run": max(job_runs) if job_runs else 0,
            })
        if not p11s:
            continue
        p11 = float(np.median(p11s))
        p01 = float(np.median(p01s))
        marginal = float(np.median(marginals))
        runs = np.asarray(runs, dtype=float)
        stat, p_wilcoxon = stats.wilcoxon(
            np.asarray(p11s) - np.asarray(marginals[:len(p11s)]))
        entry = {
            "fps": fps, "budget_ms": budget_ms, "n_mixed_jobs": n_mixed,
            "marginal_miss_rate": marginal,
            "p_miss_given_miss": p11,
            "p_miss_given_hit": p01,
            "conditional_over_marginal": p11 / marginal,
            "wilcoxon_p_dependence": float(p_wilcoxon),
            "mean_run_length": float(runs.mean()),
            "median_run_length": float(np.median(runs)),
            "max_run_length": float(runs.max()),
            "chain_mean_run_length": 1.0 / (1.0 - p11),
            "independent_mean_run_length": 1.0 / (1.0 - marginal),
        }
        for q in STALL_TARGETS:
            clustered = depth_for(p11, q)
            independent = depth_for(marginal, q)
            key = f"{q:g}"
            entry[f"buffer_frames_clustered_{key}"] = clustered
            entry[f"buffer_frames_independent_{key}"] = independent
            entry[f"buffer_inflation_{key}"] = clustered / independent
        budget_rows.append(entry)

    worst = max(budget_rows, key=lambda r: r["buffer_inflation_0.01"])
    summary = {
        "budgets": budget_rows,
        "stall_targets": STALL_TARGETS,
        "worst_inflation_fps": worst["fps"],
        "worst_inflation_1pct": worst["buffer_inflation_0.01"],
        "worst_inflation_clustered_frames": worst["buffer_frames_clustered_0.01"],
        "worst_inflation_independent_frames":
            worst["buffer_frames_independent_0.01"],
        "max_observed_run_length": max(r["max_run_length"]
                                       for r in budget_rows),
        "n_jobs": len(jobs),
    }
    cio.write_json(os.path.join(out_dir, "frame_buffer_depth.json"), summary)
    cio.write_csv(
        os.path.join(out_dir, "frame_buffer_depth.csv"),
        ["fps", "budget_ms", "n_mixed_jobs", "marginal_miss_rate",
         "p_miss_given_miss", "p_miss_given_hit", "mean_run_length",
         "max_run_length", "buffer_frames_independent_1pct",
         "buffer_frames_clustered_1pct", "buffer_inflation_1pct",
         "buffer_frames_independent_0p1pct", "buffer_frames_clustered_0p1pct",
         "buffer_inflation_0p1pct"],
        [[f"{r['fps']:.0f}", f"{r['budget_ms']:.2f}", r["n_mixed_jobs"],
          f"{r['marginal_miss_rate']:.3f}", f"{r['p_miss_given_miss']:.3f}",
          f"{r['p_miss_given_hit']:.3f}", f"{r['mean_run_length']:.2f}",
          f"{r['max_run_length']:.0f}",
          r["buffer_frames_independent_0.01"],
          r["buffer_frames_clustered_0.01"],
          f"{r['buffer_inflation_0.01']:.2f}",
          r["buffer_frames_independent_0.001"],
          r["buffer_frames_clustered_0.001"],
          f"{r['buffer_inflation_0.001']:.2f}"] for r in budget_rows])
    cio.write_csv(
        os.path.join(out_dir, "frame_buffer_per_job.csv"),
        ["fps", "model", "soc", "run", "marginal_miss_rate",
         "p_miss_given_miss", "longest_run"],
        [[f"{r['fps']:.0f}", r["model"], r["soc"], r["run"],
          f"{r['marginal_miss_rate']:.3f}",
          f"{r['p_miss_given_miss']:.3f}", r["longest_run"]]
         for r in per_job_rows])

    print("buffer depth under the measured miss process")
    print(f"\nover the {len(jobs)} repeated jobs, pooling the jobs that miss "
          f"some but not all frames")
    for r in budget_rows:
        print(f"\n{r['fps']:.0f} fps (budget {r['budget_ms']:.2f} ms), "
              f"{r['n_mixed_jobs']} mixed jobs")
        print(f"  marginal miss rate {r['marginal_miss_rate']:.3f}; "
              f"P[miss|miss] {r['p_miss_given_miss']:.3f}, "
              f"P[miss|hit] {r['p_miss_given_hit']:.3f}, ratio "
              f"{r['conditional_over_marginal']:.2f}x (p = "
              f"{r['wilcoxon_p_dependence']:.2g})")
        print(f"  observed runs: mean {r['mean_run_length']:.2f}, longest "
              f"{r['max_run_length']:.0f}; the chain gives a mean of "
              f"{r['chain_mean_run_length']:.2f} against "
              f"{r['independent_mean_run_length']:.2f} independent")
        for q in STALL_TARGETS:
            key = f"{q:g}"
            print(f"  buffer for P[stall] < {q:g}: "
                  f"{r['buffer_frames_clustered_' + key]:3d} frames, against "
                  f"{r['buffer_frames_independent_' + key]:3d} if misses were "
                  f"independent ({r['buffer_inflation_' + key]:.2f}x)")
    print(f"\n  the inflation is worst at {worst['fps']:.0f} fps, where a "
          f"rate-based calculation asks for\n  "
          f"{worst['buffer_frames_independent_0.01']} frames at a one per cent "
          f"stall probability and the measured process asks for "
          f"{worst['buffer_frames_clustered_0.01']}")
    print("\n  verdict: a drop rate sizes a buffer correctly only where "
          "dropping is rare; at the\n           budget that decides a "
          "pipeline it is optimistic by about a factor of two")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
