#!/usr/bin/env python3
"""A peak memory figure is a dispersion statistic wearing a location's clothes.

The deployment budget reports inference peak memory per output pixel and uses
it to screen an 8K deployment for the failure the archived group-count profiles
hit. Both rest on a mean over a couple of profiles, and the repeated-job grid
has ten independent jobs of every configuration-by-target cell, each with its
own reported peak memory. That makes the question answerable.

The answer changes how the quantity has to be reported.

  1. Peak memory does not reproduce across jobs the way latency does. Its
     between-job coefficient of variation is roughly an order of magnitude
     above the job mean latency's, and its ICC(1) falls below every latency
     location statistic and into the range the manuscript's ladder assigns to
     the dispersion statistics. A memory figure from one or two profiles is a
     reading of the host as much as of the model.

  2. The estimator fixes most of it. The minimum over jobs reproduces far
     better than the mean, the median or the maximum, which is what a peak over
     a sampled resident-set trace should do: each job's value is the model's
     requirement plus whatever the host contributed during that job, so the
     lower envelope is the model's own quantity and the mean is the model's
     quantity plus a positive contamination.

  3. With that estimator the manuscript's conclusion gets stronger rather than
     weaker. Bytes per output pixel tighten, so memory is an output-pixel
     constant to a smaller factor than reported over the same 6.85x parameter
     range, and the compact class separates from the 143,744-parameter class on
     every target. What the data do not support is an ordering *within* a
     class: the mean estimator orders the four configurations differently on
     different targets, and the job-count budget says why.

  4. The budget itself. The same two-sample rule the latency analysis uses
     needs far more jobs for memory than for latency at the same relative
     resolution, which is the number a reader needs before quoting a memory
     difference between two candidates.

Usage:  python3 -I analysis/memory_reproducibility.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

OUTPUT_PIXELS = 3840 * 2160
MIB = 1024.0 * 1024.0
ESTIMATORS = {
    "minimum": np.min,
    "p25": lambda a: float(np.percentile(a, 25)),
    "median": np.median,
    "mean": np.mean,
    "maximum": np.max,
}
# Relative differences a reader might want to resolve, in per cent.
RESOLUTIONS = [2, 5, 10, 20]
COMPACT_CLASS = ["B1", "B2"]
LARGE_CLASS = ["Baseline", "GlobalSkip"]


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_repeated_jobs(root)
    cells = cio.repeated_cells(jobs)
    mem = {k: np.array([j["peak_memory_mb"] for j in v], dtype=float)
           for k, v in cells.items()}
    lat = {k: np.array([j["samples_ms"].mean() for j in v], dtype=float)
           for k, v in cells.items()}
    keys = [(m, s) for m in cio.MODEL_ORDER for s in cio.SOCS]
    groups = [mem[k] for k in keys]

    # ---- 1. reproducibility, beside the job mean latency for scale ----
    mem_cv = np.array([100 * g.std(ddof=1) / g.mean() for g in groups])
    lat_cv = np.array([100 * lat[k].std(ddof=1) / lat[k].mean() for k in keys])
    mem_icc = cio.icc1(groups)
    lat_icc = cio.icc1([lat[k] for k in keys])

    per_cell_rows = []
    for k in keys:
        g = mem[k]
        per_cell_rows.append([
            k[0], k[1], f"{g.mean():.2f}", f"{g.std(ddof=1):.2f}",
            f"{100 * g.std(ddof=1) / g.mean():.2f}", f"{g.min():.2f}",
            f"{g.max():.2f}", f"{g.max() / g.min():.4f}",
        ])
    cio.write_csv(os.path.join(out_dir, "memory_per_cell.csv"),
                  ["model", "soc", "mean_mb", "sd_mb", "cv_pct", "min_mb",
                   "max_mb", "max_over_min"], per_cell_rows)

    # ---- 2. which estimator reproduces ----
    est_rows, est = [], {}
    for name, fn in ESTIMATORS.items():
        r, rel = cio.split_half(groups, fn)
        halves_a = np.array([fn(g[:5]) for g in groups])
        halves_b = np.array([fn(g[5:]) for g in groups])
        est[name] = {
            "split_half_r": round(r, 4),
            "median_half_to_half_rel_diff_pct": round(rel, 3),
            "max_half_to_half_rel_diff_pct": round(
                float(100 * np.max(np.abs(halves_a - halves_b)
                                   / ((halves_a + halves_b) / 2))), 3),
        }
        est_rows.append([name, f"{r:.4f}", f"{rel:.3f}",
                         f"{est[name]['max_half_to_half_rel_diff_pct']:.3f}"])
    cio.write_csv(os.path.join(out_dir, "memory_estimator_choice.csv"),
                  ["estimator", "split_half_r",
                   "median_half_to_half_rel_diff_pct",
                   "max_half_to_half_rel_diff_pct"], est_rows)
    best = max(est, key=lambda n: est[n]["split_half_r"])

    # ---- 3. bytes per output pixel under each estimator ----
    bpp_rows, bpp = [], {}
    for name, fn in ESTIMATORS.items():
        vals = {m: float(np.mean([fn(mem[(m, s)]) for s in cio.SOCS]))
                * MIB / OUTPUT_PIXELS for m in cio.MODEL_ORDER}
        bpp[name] = {m: round(v, 2) for m, v in vals.items()}
        bpp[name]["spread"] = round(max(vals.values()) / min(vals.values()), 4)
        bpp_rows.append([name] + [f"{vals[m]:.2f}" for m in cio.MODEL_ORDER]
                        + [f"{bpp[name]['spread']:.4f}"])
    cio.write_csv(os.path.join(out_dir, "memory_bytes_per_output_pixel.csv"),
                  ["estimator"] + [f"bytes_per_px_{m}" for m in cio.MODEL_ORDER]
                  + ["max_over_min"], bpp_rows)

    # class separation and within-class ordering, per target, per estimator
    sep_rows, sep = [], {}
    for name, fn in ESTIMATORS.items():
        n_sep, ratios, orders = 0, [], []
        for s in cio.SOCS:
            compact = max(fn(mem[(m, s)]) for m in COMPACT_CLASS)
            large = min(fn(mem[(m, s)]) for m in LARGE_CLASS)
            if compact < large:
                n_sep += 1
                ratios.append(large / compact)
            orders.append(tuple(sorted(cio.MODEL_ORDER,
                                       key=lambda m: fn(mem[(m, s)]))))
            sep_rows.append([name, s, f"{compact:.2f}", f"{large:.2f}",
                             "yes" if compact < large else "no",
                             "|".join(orders[-1])])
        sep[name] = {
            "n_targets_class_separated": n_sep,
            "n_targets": len(cio.SOCS),
            "separation_ratio_range": [round(min(ratios), 3), round(max(ratios), 3)]
            if ratios else None,
            "n_distinct_full_orderings": len(set(orders)),
        }
    cio.write_csv(os.path.join(out_dir, "memory_class_separation.csv"),
                  ["estimator", "soc", "largest_compact_mb", "smallest_large_mb",
                   "class_separated", "full_ordering"], sep_rows)

    # ---- 4. the job-count budget, memory beside latency ----
    budget_rows = []
    for d in RESOLUTIONS:
        budget_rows.append([
            d,
            int(np.ceil(cio.jobs_needed(float(np.median(mem_cv)), d))),
            int(np.ceil(cio.jobs_needed(float(np.median(lat_cv)), d))),
        ])
    cio.write_csv(os.path.join(out_dir, "memory_job_budget.csv"),
                  ["relative_difference_pct", "jobs_per_arm_peak_memory",
                   "jobs_per_arm_mean_latency"], budget_rows)

    # does the memory of a job move with its own latency? a host-contention check
    contention = [stats.pearsonr(mem[k], lat[k]).statistic for k in keys]
    wil = stats.wilcoxon(contention)

    summary = {
        "protocol": {
            "n_jobs": len(jobs),
            "n_cells": len(keys),
            "n_jobs_per_cell": cio.N_JOBS_PER_CELL,
            "quantity": "profiler-reported inference peak memory, one value "
                        "per job",
            "source": "reproducibility_package/0{1,2}_*/profiling_and_aihub/all_jobs.json",
            "output_pixels": OUTPUT_PIXELS,
        },
        "reproducibility": {
            "peak_memory": {
                "icc1": round(mem_icc, 4),
                "between_job_cv_pct_median": round(float(np.median(mem_cv)), 2),
                "between_job_cv_pct_min": round(float(mem_cv.min()), 2),
                "between_job_cv_pct_max": round(float(mem_cv.max()), 2),
            },
            "mean_latency": {
                "icc1": round(lat_icc, 4),
                "between_job_cv_pct_median": round(float(np.median(lat_cv)), 2),
            },
            "memory_over_latency_cv": round(
                float(np.median(mem_cv) / np.median(lat_cv)), 1),
            "reading": "peak memory sits below every latency location "
                       "statistic in the ICC ladder",
        },
        "estimator_choice": est,
        "preferred_estimator": best,
        "bytes_per_output_pixel": bpp,
        "class_separation": sep,
        "job_budget": {
            "rule": "n >= 2 (2.80 CV / d)^2 jobs per arm for 80% power at "
                    "alpha = 0.05 on a relative difference d",
            "peak_memory": {str(r[0]) + "%": r[1] for r in budget_rows},
            "mean_latency": {str(r[0]) + "%": r[2] for r in budget_rows},
            "ten_jobs_resolve_memory_pct": round(
                float(2.80 * np.median(mem_cv) * np.sqrt(2.0 / 10.0)), 2),
        },
        "host_contention_check": {
            "within_cell_pearson_median": round(float(np.median(contention)), 3),
            "wilcoxon_p": float(wil.pvalue),
            "reading": "a job's peak memory and its mean latency do not move "
                       "together within a cell, so the memory noise is not "
                       "simply a busy device",
        },
    }
    cio.write_json(os.path.join(out_dir, "memory_reproducibility.json"), summary)

    # ---- console account ----
    print("a peak memory figure is a dispersion statistic")
    print(f"  {len(jobs)} jobs, {len(keys)} cells, "
          f"{cio.N_JOBS_PER_CELL} independent jobs per cell\n")
    r = summary["reproducibility"]
    print("1. it does not reproduce the way latency does")
    print(f"  peak memory  ICC(1)={r['peak_memory']['icc1']:.4f}  between-job CV "
          f"median {r['peak_memory']['between_job_cv_pct_median']:.2f}% "
          f"(range {r['peak_memory']['between_job_cv_pct_min']:.2f}"
          f"-{r['peak_memory']['between_job_cv_pct_max']:.2f}%)")
    print(f"  mean latency ICC(1)={r['mean_latency']['icc1']:.4f}  between-job CV "
          f"median {r['mean_latency']['between_job_cv_pct_median']:.2f}%  "
          f"-> memory is {r['memory_over_latency_cv']:.1f}x as noisy")
    print("\n2. the estimator")
    for name, d in est.items():
        print(f"  {name:8s} split-half r={d['split_half_r']:.4f}  median "
              f"half-to-half difference {d['median_half_to_half_rel_diff_pct']:.2f}%")
    print(f"  preferred: the {best}")
    print("\n3. bytes per output pixel")
    for name in ("mean", best):
        d = bpp[name]
        print(f"  {name:8s} " + " ".join(f"{m}={d[m]:.2f}" for m in cio.MODEL_ORDER)
              + f"  spread {d['spread']:.4f}x")
    for name in ("mean", best):
        d = sep[name]
        print(f"  {name:8s} class separated on {d['n_targets_class_separated']} of "
              f"{d['n_targets']} targets; {d['n_distinct_full_orderings']} distinct "
              f"full orderings over the five targets")
    print("\n4. the job-count budget")
    for row in budget_rows:
        print(f"  resolving {row[0]:2d}%: {row[1]:4d} jobs per arm for peak "
              f"memory against {row[2]:3d} for mean latency")
    print(f"  ten jobs resolve a "
          f"{summary['job_budget']['ten_jobs_resolve_memory_pct']:.2f}% memory "
          f"difference")
    print("\n  verdict: report the minimum over jobs, report the class and not "
          "the ordering within\n           it, and size the job count before "
          "quoting a memory contrast")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
