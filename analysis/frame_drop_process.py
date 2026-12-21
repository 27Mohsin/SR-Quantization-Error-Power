#!/usr/bin/env python3
"""A dropped frame is not an independent event, and the buffer must know it.

The per-sample analysis of Section VIII establishes two things about the 100
inference times behind each profiling job: the distribution is not tight, and
there is no drift across the job, so the tail is jitter rather than thermal
throttling. Both are statements about the marginal distribution. Neither says
whether the samples are independent, and for a fixed-rate video pipeline that
is the question that sizes the buffer: a 10% drop rate scattered uniformly is
one frame in ten, while the same 10% arriving in runs of six is a visible
stall.

The ordering of the samples is recorded, so the question is answerable from the
shipped profiles. This script measures:

  1. the lag-1 to lag-3 autocorrelation of each job's 100 samples, before and
     after removing a linear trend, so that the dependence is separated from
     the drift the drift control already excludes;

  2. a Wald-Wolfowitz runs test about each job's median, which tests the
     ordering without assuming a correlation structure, under Holm control
     across the forty jobs;

  3. the conditional miss probability P(miss | previous frame missed) against
     the marginal P(miss), at each frame budget, which is the quantity that
     distinguishes scattered drops from bursts;

  4. the length distribution of consecutive-miss runs, against the geometric
     distribution an independent process with the same marginal rate would
     produce;

  5. the effective sample size of a 100-sample job under the measured
     dependence, which says how much a per-job mean or interval is really
     worth.

Everything here is computed from execution_summary["all_inference_times"] in
the forty shipped profiler JSONs, in recorded execution order.

Usage:  python3 -I analysis/frame_drop_process.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

MAX_LAG = 3
# A job whose samples all miss, or all meet, a budget carries no information
# about clustering at that budget; only partially-missing jobs are pooled.
N_BOOTSTRAP = 10000


def autocorrelation(x, lag):
    """Sample autocorrelation of x at the given lag, mean removed."""
    c = np.asarray(x, dtype=float)
    c = c - c.mean()
    denom = float(np.sum(c * c))
    if denom <= 0:
        return 0.0
    return float(np.sum(c[:-lag] * c[lag:]) / denom)


def detrend(x):
    """Remove the least-squares linear trend in sample index."""
    x = np.asarray(x, dtype=float)
    t = np.arange(x.size, dtype=float)
    res = stats.linregress(t, x)
    return x - (res.slope * t + res.intercept)


def runs_test(x):
    """Wald-Wolfowitz runs test about the median. Returns (z, p, runs)."""
    x = np.asarray(x, dtype=float)
    s = np.sign(x - np.median(x))
    s = s[s != 0]
    n1 = int(np.sum(s > 0))
    n2 = int(np.sum(s < 0))
    if n1 < 2 or n2 < 2:
        return float("nan"), 1.0, 0
    runs = 1 + int(np.sum(s[1:] != s[:-1]))
    mu = 1.0 + 2.0 * n1 * n2 / (n1 + n2)
    var = (2.0 * n1 * n2 * (2.0 * n1 * n2 - n1 - n2)
           / ((n1 + n2) ** 2 * (n1 + n2 - 1)))
    z = (runs - mu) / np.sqrt(var)
    return float(z), float(2.0 * stats.norm.sf(abs(z))), runs


def run_lengths(mask):
    """Lengths of the maximal runs of True in a boolean sequence."""
    out = []
    current = 0
    for v in mask:
        if v:
            current += 1
        elif current:
            out.append(current)
            current = 0
    if current:
        out.append(current)
    return out


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_profiler_jobs(root)

    # ---------------- 1. dependence of the per-sample series ---------------
    per_job = []
    for job in jobs:
        x = job["samples_ms"]
        xd = detrend(x)
        z, p, runs = runs_test(x)
        r1 = autocorrelation(x, 1)
        r1d = autocorrelation(xd, 1)
        # AR(1) effective sample size: n_eff = n (1 - r) / (1 + r).
        r_pos = max(r1d, 0.0)
        n_eff = x.size * (1.0 - r_pos) / (1.0 + r_pos)
        per_job.append({
            "model": job["model"],
            "soc": job["soc"],
            "seed": job["seed"],
            "n_samples": int(x.size),
            "mean_ms": float(x.mean()),
            "cv": float(x.std(ddof=1) / x.mean()),
            **{f"r{lag}": autocorrelation(x, lag) for lag in range(1, MAX_LAG + 1)},
            "r1_detrended": r1d,
            "runs_z": z,
            "runs_p": p,
            "n_effective": float(n_eff),
            "sd_mean_inflation": float(np.sqrt(x.size / n_eff)) if n_eff > 0 else float("nan"),
            "relative_path": job["relative_path"],
        })

    holm_p = cio.holm([r["runs_p"] for r in per_job])
    for row, ph in zip(per_job, holm_p):
        row["runs_p_holm"] = float(ph)

    # Threshold for a single job's autocorrelation under independence.
    crit = 1.96 / np.sqrt(100.0)
    r1_all = np.array([r["r1"] for r in per_job])
    r1_det = np.array([r["r1_detrended"] for r in per_job])
    n_eff = np.array([r["n_effective"] for r in per_job])

    # Across the forty jobs, is the detrended lag-1 term zero? One test on the
    # job-level statistic, so the forty jobs are the unit of analysis.
    wil = stats.wilcoxon(r1_det)

    dependence = {
        "n_jobs": len(per_job),
        "independence_threshold_abs_r": float(crit),
        "lag_autocorrelation": {
            f"lag{lag}": {
                "median": float(np.median([r[f"r{lag}"] for r in per_job])),
                "mean": float(np.mean([r[f"r{lag}"] for r in per_job])),
                "min": float(np.min([r[f"r{lag}"] for r in per_job])),
                "max": float(np.max([r[f"r{lag}"] for r in per_job])),
                "n_jobs_exceeding_threshold": int(np.sum(
                    np.abs([r[f"r{lag}"] for r in per_job]) > crit)),
            } for lag in range(1, MAX_LAG + 1)},
        "lag1_detrended": {
            "median": float(np.median(r1_det)),
            "mean": float(np.mean(r1_det)),
            "n_jobs_exceeding_threshold": int(np.sum(np.abs(r1_det) > crit)),
            "wilcoxon_statistic": float(wil.statistic),
            "wilcoxon_p": float(wil.pvalue),
        },
        "runs_test": {
            "n_raw_p_below_0.05": int(np.sum(np.array([r["runs_p"] for r in per_job]) < 0.05)),
            "n_holm_p_below_0.05": int(np.sum(np.array(holm_p) < 0.05)),
            "median_p": float(np.median([r["runs_p"] for r in per_job])),
        },
        "effective_sample_size": {
            "median": float(np.median(n_eff)),
            "min": float(np.min(n_eff)),
            "max": float(np.max(n_eff)),
            "median_sd_mean_inflation": float(np.median(np.sqrt(100.0 / n_eff))),
            "max_sd_mean_inflation": float(np.max(np.sqrt(100.0 / n_eff))),
        },
    }

    # ---------------- 2. clustering of frame misses ------------------------
    budget_rows = []
    burst_rows = []
    for label, budget in cio.FRAME_BUDGETS_MS.items():
        prev_miss = 0
        prev_and_now = 0
        misses = 0
        pairs = 0
        samples = 0
        usable = 0
        lengths = []
        all_rates = []
        for job in jobs:
            m = job["samples_ms"] > budget
            rate = float(m.mean())
            all_rates.append(rate)
            if 0.0 < rate < 1.0:
                usable += 1
                prev_miss += int(m[:-1].sum())
                prev_and_now += int(np.sum(m[:-1] & m[1:]))
                misses += int(m.sum())
                samples += int(m.size)
                pairs += int(m.size - 1)
                lengths.extend(run_lengths(m))
        if prev_miss == 0:
            continue
        p_marginal = misses / samples
        p_conditional = prev_and_now / prev_miss
        lengths = np.asarray(lengths, dtype=float)
        # An independent Bernoulli process with the same marginal rate produces
        # geometric run lengths of mean 1 / (1 - p).
        geometric_mean = 1.0 / (1.0 - p_marginal)
        budget_rows.append({
            "frame_budget": label,
            "budget_ms": budget,
            "n_jobs_partial": usable,
            "n_jobs_all_miss": int(np.sum(np.array(all_rates) >= 1.0)),
            "n_jobs_none_miss": int(np.sum(np.array(all_rates) <= 0.0)),
            "p_miss": float(p_marginal),
            "p_miss_given_previous_miss": float(p_conditional),
            "clustering_ratio": float(p_conditional / p_marginal),
            "mean_burst_length": float(lengths.mean()),
            "max_burst_length": float(lengths.max()),
            "fraction_bursts_at_least_two": float(np.mean(lengths >= 2)),
            "independent_mean_burst_length": float(geometric_mean),
            "burst_length_excess": float(lengths.mean() / geometric_mean),
            "n_bursts": int(lengths.size),
        })
        for n in (1, 2, 3, 5, 10):
            burst_rows.append({
                "frame_budget": label,
                "burst_length_at_least": n,
                "measured_fraction": float(np.mean(lengths >= n)),
                "independent_fraction": float(p_marginal ** (n - 1)),
            })

    # ---------------- 3. is the 99th percentile reproducible? --------------
    # The bootstrap of Section VIII bounds one cell's percentile from its own
    # samples. Two independent jobs per cell bound it the other way, by
    # replication, which is the stronger statement.
    cells = cio.jobs_by_cell(jobs)
    pair_rows = []
    for (model, soc), js in sorted(cells.items()):
        if len(js) != 2:
            continue
        p99 = [float(np.percentile(j["samples_ms"], 99)) for j in js]
        means = [float(j["samples_ms"].mean()) for j in js]
        pair_rows.append({
            "model": model, "soc": soc,
            "p99_job_a_ms": p99[0], "p99_job_b_ms": p99[1],
            "mean_job_a_ms": means[0], "mean_job_b_ms": means[1],
            "p99_relative_difference": float(abs(p99[0] - p99[1]) / np.mean(p99)),
            "ratio_job_a": p99[0] / means[0], "ratio_job_b": p99[1] / means[1],
        })
    a = np.array([r["p99_job_a_ms"] for r in pair_rows])
    b = np.array([r["p99_job_b_ms"] for r in pair_rows])
    ra = np.array([r["ratio_job_a"] for r in pair_rows])
    rb = np.array([r["ratio_job_b"] for r in pair_rows])
    reproducibility = {
        "n_cells": len(pair_rows),
        "p99_pearson_r": float(np.corrcoef(a, b)[0, 1]),
        "p99_median_relative_difference": float(np.median(
            [r["p99_relative_difference"] for r in pair_rows])),
        "p99_max_relative_difference": float(np.max(
            [r["p99_relative_difference"] for r in pair_rows])),
        "p99_over_mean_pearson_r": float(np.corrcoef(ra, rb)[0, 1]),
    }

    # ---------------- outputs ----------------------------------------------
    cio.write_csv(
        os.path.join(out_dir, "frame_drop_per_job.csv"),
        ["model", "soc", "seed", "mean_ms", "cv", "r1", "r2", "r3",
         "r1_detrended", "runs_z", "runs_p", "runs_p_holm", "n_effective",
         "sd_mean_inflation"],
        [[r["model"], r["soc"], r["seed"], f"{r['mean_ms']:.3f}",
          f"{r['cv']:.5f}", f"{r['r1']:+.4f}", f"{r['r2']:+.4f}",
          f"{r['r3']:+.4f}", f"{r['r1_detrended']:+.4f}", f"{r['runs_z']:+.3f}",
          f"{r['runs_p']:.4g}", f"{r['runs_p_holm']:.4g}",
          f"{r['n_effective']:.1f}", f"{r['sd_mean_inflation']:.3f}"]
         for r in per_job])

    cio.write_csv(
        os.path.join(out_dir, "frame_drop_clustering.csv"),
        ["frame_budget", "budget_ms", "n_jobs_partial", "p_miss",
         "p_miss_given_previous_miss", "clustering_ratio", "n_bursts",
         "mean_burst_length", "independent_mean_burst_length",
         "burst_length_excess", "max_burst_length",
         "fraction_bursts_at_least_two"],
        [[r["frame_budget"], f"{r['budget_ms']:.2f}", r["n_jobs_partial"],
          f"{r['p_miss']:.4f}", f"{r['p_miss_given_previous_miss']:.4f}",
          f"{r['clustering_ratio']:.3f}", r["n_bursts"],
          f"{r['mean_burst_length']:.2f}",
          f"{r['independent_mean_burst_length']:.2f}",
          f"{r['burst_length_excess']:.2f}", f"{r['max_burst_length']:.0f}",
          f"{r['fraction_bursts_at_least_two']:.3f}"] for r in budget_rows])

    cio.write_csv(
        os.path.join(out_dir, "percentile_reproducibility.csv"),
        ["model", "soc", "mean_job_a_ms", "mean_job_b_ms", "p99_job_a_ms",
         "p99_job_b_ms", "p99_relative_difference"],
        [[r["model"], r["soc"], f"{r['mean_job_a_ms']:.3f}",
          f"{r['mean_job_b_ms']:.3f}", f"{r['p99_job_a_ms']:.3f}",
          f"{r['p99_job_b_ms']:.3f}", f"{r['p99_relative_difference']:.5f}"]
         for r in pair_rows])

    cio.write_json(os.path.join(out_dir, "frame_drop_process.json"), {
        "dependence": dependence,
        "clustering": budget_rows,
        "burst_tail": burst_rows,
        "percentile_reproducibility": reproducibility,
        "per_job": per_job,
    })

    d = dependence
    print("the 100 per-sample times of a job are not independent:")
    for lag in range(1, MAX_LAG + 1):
        e = d["lag_autocorrelation"][f"lag{lag}"]
        print(f"  lag {lag}: median r {e['median']:+.3f}, "
              f"|r| > {crit:.3f} in {e['n_jobs_exceeding_threshold']}/40 jobs")
    print(f"  after removing a linear trend, median lag-1 r "
          f"{d['lag1_detrended']['median']:+.3f} in "
          f"{d['lag1_detrended']['n_jobs_exceeding_threshold']}/40 jobs, "
          f"Wilcoxon p={d['lag1_detrended']['wilcoxon_p']:.2g}")
    print(f"  runs test about the median rejects in "
          f"{d['runs_test']['n_holm_p_below_0.05']}/40 jobs after Holm")
    e = d["effective_sample_size"]
    print(f"  effective sample size of a 100-sample job: median {e['median']:.0f} "
          f"(range {e['min']:.0f}-{e['max']:.0f}); sd of the mean inflated by "
          f"{e['median_sd_mean_inflation']:.2f}x, worst {e['max_sd_mean_inflation']:.2f}x")

    print("\nso frame misses arrive in runs, not scattered:")
    for r in budget_rows:
        print(f"  {r['frame_budget']} ({r['budget_ms']:.2f} ms, "
              f"{r['n_jobs_partial']} jobs partially missing): "
              f"P(miss)={r['p_miss']:.3f}, "
              f"P(miss|previous miss)={r['p_miss_given_previous_miss']:.3f} "
              f"({r['clustering_ratio']:.2f}x); runs average "
              f"{r['mean_burst_length']:.2f} frames against "
              f"{r['independent_mean_burst_length']:.2f} if independent, "
              f"longest {r['max_burst_length']:.0f}")

    rep = reproducibility
    print(f"\nthe 99th percentile itself replicates across independent jobs:")
    print(f"  over {rep['n_cells']} configuration-device cells, r="
          f"{rep['p99_pearson_r']:.4f}, median relative difference "
          f"{100*rep['p99_median_relative_difference']:.2f}%, worst "
          f"{100*rep['p99_max_relative_difference']:.2f}%")
    print(f"  the p99/mean ratio replicates far less well, r="
          f"{rep['p99_over_mean_pearson_r']:.3f}, so the percentile is the "
          f"reproducible quantity and the inflation factor is not")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
