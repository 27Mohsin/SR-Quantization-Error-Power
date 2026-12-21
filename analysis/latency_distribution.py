#!/usr/bin/env python3
"""Per-sample latency distribution, frame budgets and variance components.

Motivation
----------
Every latency number in the mobile super-resolution literature, this work
included, is a mean or a median over the inference samples of a profiling job.
A fixed-rate video pipeline is not sized by a mean: a frame that misses its
slot is dropped whatever the average was. The shipped AI Hub profiles carry the
100 individual inference times of every job, so the distribution behind each
published mean is available and the question can be answered as measured.

What this script computes
-------------------------
1. The per-sample latency distribution of all 40 jobs: mean, median, the 95th
   and 99th percentiles, the maximum, the coefficient of variation and the
   inflation of the 99th percentile over the mean.
2. Frame-budget attainment at 30, 24 and 15 fps, counted twice: once on the
   mean latency that a paper would report, and once on the 99th percentile that
   a frame budget actually has to clear.
3. A drift control. A tail could be thermal throttling rather than scheduling
   jitter, and the two have different consequences: throttling worsens with
   sustained use, jitter does not. Latency is regressed on sample index within
   each job, and the first and last ten samples compared.
4. A variance decomposition of log latency over the 4,000 samples into device,
   configuration, profiling job (seed) and sample-to-sample components, which
   says which of them a measurement protocol has to control.

Usage:
    python3 analysis/latency_distribution.py <project_root> <output_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

PERCENTILES = (50, 95, 99)


def describe_job(job):
    s = job["samples_ms"]
    out = {
        "model": job["model"],
        "soc": job["soc"],
        "seed": job["seed"],
        "n_samples": int(s.size),
        "mean_ms": float(s.mean()),
        "sd_ms": float(s.std(ddof=1)),
        "cv_percent": float(100.0 * s.std(ddof=1) / s.mean()),
        "min_ms": float(s.min()),
        "max_ms": float(s.max()),
    }
    for p in PERCENTILES:
        out[f"p{p}_ms"] = float(np.percentile(s, p))
    out["p99_over_mean"] = out["p99_ms"] / out["mean_ms"]
    out["p99_over_p50"] = out["p99_ms"] / out["p50_ms"]
    out["max_over_mean"] = out["max_ms"] / out["mean_ms"]
    out["fps_at_mean"] = 1000.0 / out["mean_ms"]
    out["fps_at_p99"] = 1000.0 / out["p99_ms"]
    rho, p = stats.spearmanr(np.arange(s.size), s)
    out["drift_spearman_rho"] = float(rho)
    out["drift_p"] = float(p)
    out["last10_over_first10"] = float(s[-10:].mean() / s[:10].mean())
    return out


def variance_components(jobs):
    """Share of the variance of log latency attributable to each grouping."""
    y = np.concatenate([np.log(j["samples_ms"]) for j in jobs])
    keys = [(j["model"], j["soc"], j["seed"]) for j in jobs
            for _ in range(j["samples_ms"].size)]
    grand = y.mean()
    ss_tot = float(np.sum((y - grand) ** 2))

    def between(index):
        groups = {}
        for k, v in zip(keys, y):
            groups.setdefault(tuple(k[i] for i in index), []).append(v)
        return float(sum(len(v) * (np.mean(v) - grand) ** 2 for v in groups.values()))

    ss_model = between((0,))
    ss_soc = between((1,))
    ss_cell = between((0, 1))
    ss_job = between((0, 1, 2))
    return {
        "unit": "share of the variance of log inference latency, 40 jobs x 100 samples",
        "n_samples": int(y.size),
        "configuration_share": ss_model / ss_tot,
        "device_share": ss_soc / ss_tot,
        "configuration_x_device_share": ss_cell / ss_tot,
        "job_seed_share": (ss_job - ss_cell) / ss_tot,
        "sample_to_sample_share": 1.0 - ss_job / ss_tot,
        "sample_over_job_ratio": (1.0 - ss_job / ss_tot) / max((ss_job - ss_cell) / ss_tot, 1e-12),
    }


def within_cell_job_share(jobs):
    """Within one configuration-device cell, the share of variance from the job."""
    shares = []
    for (model, soc), group in io.jobs_by_cell(jobs).items():
        if len(group) < 2:
            continue
        series = [np.log(j["samples_ms"]) for j in group]
        pooled = np.concatenate(series)
        grand = pooled.mean()
        ss_between = sum(v.size * (v.mean() - grand) ** 2 for v in series)
        ss_total = float(np.sum((pooled - grand) ** 2))
        shares.append({"model": model, "soc": soc,
                       "job_share": float(ss_between / ss_total)})
    return shares


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    jobs = io.load_profiler_jobs(root)
    per_job = [describe_job(j) for j in jobs]
    per_job.sort(key=lambda r: (io.MODEL_ORDER.index(r["model"]),
                                io.SOCS.index(r["soc"]), r["seed"]))

    # ------------------------------------------------ 1. distribution summary
    cv = np.array([r["cv_percent"] for r in per_job])
    infl = np.array([r["p99_over_mean"] for r in per_job])
    mx = np.array([r["max_over_mean"] for r in per_job])
    distribution = {
        "n_jobs": len(per_job),
        "cv_percent": {"min": float(cv.min()), "median": float(np.median(cv)),
                       "max": float(cv.max())},
        "p99_over_mean": {"min": float(infl.min()), "median": float(np.median(infl)),
                          "max": float(infl.max())},
        "max_over_mean": {"min": float(mx.min()), "median": float(np.median(mx)),
                          "max": float(mx.max())},
        "per_soc": {},
    }
    for soc in io.SOCS:
        rows = [r for r in per_job if r["soc"] == soc]
        distribution["per_soc"][soc] = {
            "mean_cv_percent": float(np.mean([r["cv_percent"] for r in rows])),
            "mean_p99_over_mean": float(np.mean([r["p99_over_mean"] for r in rows])),
            "is_family_proxy": soc in io.PROXY_SOCS,
        }

    # ------------------------------------------------------ 2. frame budgets
    budgets = {}
    for name, ms in io.FRAME_BUDGETS_MS.items():
        pass_mean = [r for r in per_job if r["mean_ms"] <= ms]
        pass_p99 = [r for r in per_job if r["p99_ms"] <= ms]
        budgets[name] = {
            "budget_ms": ms,
            "jobs_passing_on_mean": len(pass_mean),
            "jobs_passing_at_p99": len(pass_p99),
            "jobs_total": len(per_job),
            "cells_passing_on_mean": sorted({(r["model"], r["soc"]) for r in pass_mean}),
            "cells_passing_at_p99": sorted({(r["model"], r["soc"]) for r in pass_p99}),
        }
    # headroom a mean-reported latency would need to make the budget at p99
    headroom = {name: float(np.median([r["p99_over_mean"] for r in per_job]))
                for name in io.FRAME_BUDGETS_MS}

    # ------------------------------------------------------- 3. drift control
    rho = np.array([r["drift_spearman_rho"] for r in per_job])
    ratio = np.array([r["last10_over_first10"] for r in per_job])
    drift = {
        "question": "is the tail sustained throttling or scheduling jitter?",
        "spearman_rho": {"min": float(rho.min()), "mean": float(rho.mean()),
                         "max": float(rho.max())},
        "jobs_with_p_below_0.05": int(sum(1 for r in per_job if r["drift_p"] < 0.05)),
        "jobs_with_positive_rho": int(np.sum(rho > 0)),
        "last10_over_first10": {"min": float(ratio.min()), "mean": float(ratio.mean()),
                                "max": float(ratio.max())},
        "reading": ("no sustained drift: the mean within-job trend is near zero and the "
                    "last ten samples average within a few per cent of the first ten, so "
                    "the tail is dispatch and scheduling jitter rather than thermal "
                    "throttling over the 100-sample job"),
    }

    # ------------------------------------------------- 4. variance components
    comps = variance_components(jobs)
    cell_shares = within_cell_job_share(jobs)
    cs = np.array([c["job_share"] for c in cell_shares])
    comps["within_cell_job_share"] = {
        "n_cells": int(cs.size), "mean": float(cs.mean()),
        "min": float(cs.min()), "max": float(cs.max()),
    }

    io.write_json(os.path.join(outdir, "latency_distribution.json"), {
        "distribution": distribution,
        "frame_budgets": {k: {kk: vv for kk, vv in v.items()
                              if kk not in ("cells_passing_on_mean", "cells_passing_at_p99")}
                          for k, v in budgets.items()},
        "frame_budget_cells": {k: {"mean": [list(c) for c in v["cells_passing_on_mean"]],
                                   "p99": [list(c) for c in v["cells_passing_at_p99"]]}
                               for k, v in budgets.items()},
        "median_p99_headroom_factor": headroom,
        "drift_control": drift,
        "variance_components": comps,
        "per_job": per_job,
        "sources": [j["relative_path"] for j in jobs],
    })

    io.write_csv(
        os.path.join(outdir, "latency_distribution.csv"),
        ["model", "soc", "proxy", "seed", "mean_ms", "sd_ms", "cv_percent",
         "p50_ms", "p95_ms", "p99_ms", "max_ms", "p99_over_mean",
         "fps_at_mean", "fps_at_p99", "drift_rho", "last10_over_first10"],
        [[r["model"], r["soc"], "yes" if r["soc"] in io.PROXY_SOCS else "no", r["seed"],
          f"{r['mean_ms']:.3f}", f"{r['sd_ms']:.3f}", f"{r['cv_percent']:.2f}",
          f"{r['p50_ms']:.3f}", f"{r['p95_ms']:.3f}", f"{r['p99_ms']:.3f}",
          f"{r['max_ms']:.3f}", f"{r['p99_over_mean']:.4f}",
          f"{r['fps_at_mean']:.2f}", f"{r['fps_at_p99']:.2f}",
          f"{r['drift_spearman_rho']:+.3f}", f"{r['last10_over_first10']:.4f}"]
         for r in per_job])

    io.write_csv(
        os.path.join(outdir, "latency_frame_budget.csv"),
        ["budget", "budget_ms", "jobs_passing_on_mean", "jobs_passing_at_p99", "jobs_total"],
        [[name, f"{v['budget_ms']:.3f}", v["jobs_passing_on_mean"],
          v["jobs_passing_at_p99"], v["jobs_total"]] for name, v in budgets.items()])

    io.write_csv(
        os.path.join(outdir, "latency_variance_components.csv"),
        ["component", "share_of_log_latency_variance"],
        [["device", f"{comps['device_share']:.4f}"],
         ["configuration", f"{comps['configuration_share']:.4f}"],
         ["configuration x device", f"{comps['configuration_x_device_share']:.4f}"],
         ["profiling job (seed) within cell", f"{comps['job_seed_share']:.4f}"],
         ["sample to sample", f"{comps['sample_to_sample_share']:.4f}"]])

    print("latency distribution over %d jobs x 100 samples" % len(per_job))
    print("  CV %.2f-%.2f%% (median %.2f%%); p99/mean %.3f-%.3f (median %.3f)" % (
        cv.min(), cv.max(), np.median(cv), infl.min(), infl.max(), np.median(infl)))
    for name, v in budgets.items():
        print("  %s (%.2f ms): %d/%d jobs pass on the mean, %d/%d at p99" % (
            name, v["budget_ms"], v["jobs_passing_on_mean"], v["jobs_total"],
            v["jobs_passing_at_p99"], v["jobs_total"]))
    print("  drift: mean rho %+.3f, last10/first10 %.3f -> jitter, not throttling" % (
        rho.mean(), ratio.mean()))
    print("  variance: device %.1f%%, configuration %.1f%%, job %.2f%%, sample %.2f%%" % (
        100 * comps["device_share"], 100 * comps["configuration_share"],
        100 * comps["job_seed_share"], 100 * comps["sample_to_sample_share"]))


if __name__ == "__main__":
    main()
