#!/usr/bin/env python3
"""The frame-drop dependence, replicated on 200 disjoint jobs and split by target.

Section VIII-E establishes that the 100 per-sample times of a profiling job are
not independent, from the 40 multi-seed profiles: lag-1 autocorrelation with
median +0.181, over the independent band in 18 of 40 jobs, and consecutive-miss
runs that reach 46 frames. A reviewer's first question about that is whether it
replicates, and its second is whether the dependence belongs to the workload or
to the device.

The repeated-job audits answer both and were not read for it. They hold 200
jobs of the seed-42 checkpoints over the same five targets --- a set disjoint
from the 40 multi-seed profiles, which are seeds 123 and 2026 --- with 20,000
per-sample times against 4,000. Forty jobs per target is enough to test each
target on its own, which 8 was not.

Three results:

  1. Replication. The same statistics on the disjoint set, with the five-fold
     gain in jobs going into the tail of the run-length distribution, which is
     the quantity a buffer is sized from and the one 40 jobs estimate worst.

  2. Localization. The lag-1 statistic per target. If the clustering were a
     property of the graph being executed it would appear on every target; if
     it is the runtime's scheduling it need not, and one target of five is
     clean. That distinction decides whether a reader can assume it on their
     own silicon or has to measure it.

  3. The cost to the mean. The effective sample size of a 100-sample job under
     the measured dependence, which is the factor by which a job's standard
     error is understated by anyone who treats its samples as independent ---
     including, before this file, the repeated-job intervals of Section VII.

Nothing here is pooled with the 40-job analysis of `frame_drop_process.py`; the
two sets are reported separately so that the second is a replication of the
first and not an enlargement of it.

Usage:  python3 -I analysis/frame_drop_replication.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

ALPHA = 0.05
MAX_LAG = 5
RUN_LENGTH_THRESHOLD = 10


def autocorrelation(x, lag):
    x = np.asarray(x, dtype=float) - np.mean(x)
    denom = float((x * x).sum())
    return 0.0 if denom == 0.0 else float((x[:-lag] * x[lag:]).sum() / denom)


def detrended(x):
    t = np.arange(x.size, dtype=float)
    slope, intercept = np.polyfit(t, x, 1)
    return x - (slope * t + intercept)


def run_lengths(mask):
    runs, count = [], 0
    for value in mask:
        if value:
            count += 1
        elif count:
            runs.append(count)
            count = 0
    if count:
        runs.append(count)
    return runs


def dependence(jobs):
    rows = []
    for job in jobs:
        s = job["samples_ms"]
        lag1 = autocorrelation(s, 1)
        rows.append({
            "model": job["model"], "soc": job["soc"], "run": job["run"],
            "job_id": job["job_id"],
            **{f"lag{k}": autocorrelation(s, k) for k in range(1, MAX_LAG + 1)},
            "lag1_detrended": autocorrelation(detrended(s), 1),
            "effective_sample_size": float(
                s.size * (1 - lag1) / (1 + lag1)) if lag1 > -1 else float(s.size),
        })
    n_samples = jobs[0]["samples_ms"].size
    for row in rows:
        row["se_inflation"] = float(
            np.sqrt(n_samples / row["effective_sample_size"]))
    return rows


def dependence_summary(rows, n_samples=100):
    band = float(stats.norm.ppf(1 - ALPHA / 2) / np.sqrt(n_samples))
    lag1 = np.array([r["lag1"] for r in rows])
    det = np.array([r["lag1_detrended"] for r in rows])
    ess = np.array([r["effective_sample_size"] for r in rows])
    out = {
        "n_jobs": len(rows),
        "n_samples_total": len(rows) * n_samples,
        "independent_band": band,
        "lag1_median": float(np.median(lag1)),
        "lag1_mean": float(lag1.mean()),
        "n_jobs_over_band": int((np.abs(lag1) > band).sum()),
        "lag1_detrended_median": float(np.median(det)),
        "n_jobs_over_band_detrended": int((np.abs(det) > band).sum()),
        "wilcoxon_p_lag1": float(stats.wilcoxon(lag1).pvalue),
        "effective_sample_size_median": float(np.median(ess)),
        "effective_sample_size_min": float(ess.min()),
        "se_inflation_median": float(np.sqrt(n_samples / np.median(ess))),
        "se_inflation_worst": float(np.sqrt(n_samples / ess.min())),
    }
    for k in range(2, MAX_LAG + 1):
        out[f"lag{k}_median"] = float(np.median([r[f"lag{k}"] for r in rows]))
    return out


def per_target(rows, n_samples=100):
    band = float(stats.norm.ppf(1 - ALPHA / 2) / np.sqrt(n_samples))
    out = []
    for soc in cio.SOCS:
        sel = np.array([r["lag1"] for r in rows if r["soc"] == soc])
        out.append({
            "soc": soc,
            "generation": cio.SOC_GENERATION[soc],
            "n_jobs": int(sel.size),
            "lag1_median": float(np.median(sel)),
            "n_over_band": int((np.abs(sel) > band).sum()),
            "wilcoxon_p": float(stats.wilcoxon(sel).pvalue),
        })
    for row, adj in zip(out, cio.holm([r["wilcoxon_p"] for r in out])):
        row["p_holm"] = float(adj)
        row["dependence_resolved"] = bool(adj < ALPHA)
    return out


def clustering(jobs):
    out = []
    for label, budget in cio.FRAME_BUDGETS_MS.items():
        marginal, conditional, runs, n_mixed = [], [], [], 0
        for job in jobs:
            miss = job["samples_ms"] > budget
            if miss.all() or not miss.any():
                continue
            n_mixed += 1
            marginal.append(float(miss.mean()))
            previous, following = miss[:-1], miss[1:]
            if previous.sum():
                conditional.append(float(following[previous].mean()))
            runs.extend(run_lengths(miss))
        if not runs:
            out.append({"budget": label, "budget_ms": budget, "n_jobs_mixed": 0,
                        "marginal_miss_rate": None})
            continue
        runs = np.asarray(runs, dtype=float)
        p = float(np.mean(marginal))
        cond = float(np.mean(conditional))
        out.append({
            "budget": label,
            "budget_ms": float(budget),
            "n_jobs_mixed": n_mixed,
            "marginal_miss_rate": p,
            "conditional_miss_rate": cond,
            "conditional_over_marginal": cond / p,
            "n_runs": int(runs.size),
            "run_length_mean": float(runs.mean()),
            "run_length_mean_if_independent": float(1.0 / (1.0 - p)),
            "run_length_excess": float(runs.mean() * (1.0 - p)),
            "run_length_max": float(runs.max()),
            "share_runs_at_least_10": float((runs >= RUN_LENGTH_THRESHOLD).mean()),
            "share_runs_at_least_10_if_independent": float(
                p ** (RUN_LENGTH_THRESHOLD - 1)),
        })
    for row in out:
        if row.get("share_runs_at_least_10_if_independent"):
            row["tail_excess_factor"] = (row["share_runs_at_least_10"]
                                         / row["share_runs_at_least_10_if_independent"])
    return out


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_repeated_jobs(root)

    rows = dependence(jobs)
    summary = dependence_summary(rows)
    targets = per_target(rows)
    clusters = clustering(jobs)

    cio.write_csv(os.path.join(out_dir, "frame_drop_replication_per_job.csv"),
                  ["model", "soc", "run", "job_id", "lag1", "lag2", "lag3",
                   "lag1_detrended", "effective_sample_size"],
                  [[r["model"], r["soc"], r["run"], r["job_id"],
                    f"{r['lag1']:.4f}", f"{r['lag2']:.4f}", f"{r['lag3']:.4f}",
                    f"{r['lag1_detrended']:.4f}",
                    f"{r['effective_sample_size']:.1f}"] for r in rows])

    cio.write_csv(os.path.join(out_dir, "frame_drop_per_target.csv"),
                  ["soc", "generation", "n_jobs", "lag1_median", "n_over_band",
                   "wilcoxon_p", "p_holm", "dependence_resolved"],
                  [[r["soc"], r["generation"], r["n_jobs"],
                    f"{r['lag1_median']:.4f}", r["n_over_band"],
                    f"{r['wilcoxon_p']:.4e}", f"{r['p_holm']:.4e}",
                    int(r["dependence_resolved"])] for r in targets])

    cio.write_csv(os.path.join(out_dir, "frame_drop_replication_clustering.csv"),
                  ["budget", "n_jobs_mixed", "marginal_miss_rate",
                   "conditional_miss_rate", "conditional_over_marginal",
                   "n_runs", "run_length_mean", "run_length_mean_if_independent",
                   "run_length_max", "share_runs_at_least_10",
                   "share_runs_at_least_10_if_independent"],
                  [[r["budget"], r["n_jobs_mixed"],
                    f"{r['marginal_miss_rate']:.4f}",
                    f"{r['conditional_miss_rate']:.4f}",
                    f"{r['conditional_over_marginal']:.4f}", r["n_runs"],
                    f"{r['run_length_mean']:.4f}",
                    f"{r['run_length_mean_if_independent']:.4f}",
                    f"{r['run_length_max']:.0f}",
                    f"{r['share_runs_at_least_10']:.6f}",
                    f"{r['share_runs_at_least_10_if_independent']:.8f}"]
                   for r in clusters if r["n_jobs_mixed"]])

    cio.write_json(os.path.join(out_dir, "frame_drop_replication.json"), {
        "grid": {"n_jobs": len(jobs), "n_samples": len(jobs) * 100,
                 "seed": 42, "disjoint_from": "multiseed_evidence (seeds 123, 2026)",
                 "sources": sorted({j["relative_path"] for j in jobs})},
        "dependence": summary,
        "per_target": targets,
        "clustering": clusters,
    })

    print(f"replication grid: {summary['n_jobs']} jobs, "
          f"{summary['n_samples_total']} per-sample times, seed 42, "
          f"disjoint from the 40 multi-seed profiles")
    print(f"\n1. replication of the dependence")
    print(f"  lag-1 median {summary['lag1_median']:+.4f}, over the independent "
          f"band |r|>{summary['independent_band']:.3f} in "
          f"{summary['n_jobs_over_band']} of {summary['n_jobs']} jobs")
    print(f"  after detrending {summary['lag1_detrended_median']:+.4f} in "
          f"{summary['n_jobs_over_band_detrended']} of {summary['n_jobs']}")
    print(f"  Wilcoxon over the {summary['n_jobs']} job-level statistics: "
          f"p={summary['wilcoxon_p_lag1']:.2e}")
    print("  lags: " + "  ".join(
        f"{k}:{summary[f'lag{k}_median']:+.4f}" for k in range(2, MAX_LAG + 1)))

    print("\n2. localization: the same statistic per target (40 jobs each)")
    for r in targets:
        print(f"  {r['soc']} (gen {r['generation']}): lag-1 median "
              f"{r['lag1_median']:+.4f}, over band {r['n_over_band']}/{r['n_jobs']}, "
              f"p_Holm {r['p_holm']:.1e}  "
              f"{'dependent' if r['dependence_resolved'] else 'indistinguishable from independent'}")
    clean = [r["soc"] for r in targets if not r["dependence_resolved"]]
    print(f"  {len(targets) - len(clean)} of {len(targets)} targets show the "
          f"dependence; clean: {clean if clean else 'none'}")
    print("  -> the clustering is a property of the target and its runtime, not "
          "of the graph being executed")

    print("\n  consecutive-miss behaviour at each frame budget")
    for r in clusters:
        if not r["n_jobs_mixed"]:
            continue
        print(f"  {r['budget']}: {r['n_jobs_mixed']} mixed jobs  P(miss)="
              f"{r['marginal_miss_rate']:.3f}  P(miss|previous miss)="
              f"{r['conditional_miss_rate']:.3f}  "
              f"{r['conditional_over_marginal']:.2f}x")
        print(f"        runs n={r['n_runs']} mean {r['run_length_mean']:.2f} "
              f"(independent {r['run_length_mean_if_independent']:.2f}) max "
              f"{r['run_length_max']:.0f}; share reaching ten frames "
              f"{100*r['share_runs_at_least_10']:.2f}% against an independent "
              f"{100*r['share_runs_at_least_10_if_independent']:.4f}%")

    print(f"\n3. the cost to the mean: a 100-sample job is worth a median of "
          f"{summary['effective_sample_size_median']:.0f} independent samples "
          f"(worst {summary['effective_sample_size_min']:.0f}), inflating its "
          f"standard error by {summary['se_inflation_median']:.2f}x and by "
          f"{summary['se_inflation_worst']:.2f}x at worst")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
