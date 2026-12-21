#!/usr/bin/env python3
"""Where does a profile's irreproducibility live? In the delegated island.

The repeated-job grid settles that the job is a real level of variation and
that ten jobs resolve a 1.77% latency difference. It does not say what inside
a job moves between jobs, and that is answerable from evidence already
shipped: besides its 100 per-sample times, every one of the 200 jobs carries
the delegate's partition table, with the reported operator time of each NPU
and each CPU island, and the per-operator time of each CPU-delegated operator.

Three results follow, and they point the same way.

  1. The accelerator partition is very nearly deterministic. Over the twenty
     configuration-by-target cells the NPU island's reported operator time
     reproduces across ten independent jobs at an ICC(1) above that of any
     latency statistic, with a between-job coefficient of variation of a few
     tenths of a per cent.

  2. The CPU island is not. Its between-job coefficient of variation is an
     order of magnitude larger, its ICC(1) sits among the dispersion
     statistics rather than the location ones, and although it is about a
     twentieth of the profiled operator time it carries a disproportionate
     share of the between-job variance of that time. The two layout operator
     types delegated to the CPU are individually as noisy.

  3. The island is a fixed cost of the export, not of the architecture. Its
     mean time varies by a few per cent at most between the four
     configurations of a target over a 6.85x parameter range, exactly as the
     bilinear resize does.

Together they re-price the operator budget's smallest Amdahl ceiling. Removing
the CPU island cannot buy more than about 1.05x of mean latency, so on a speed
argument it is the least interesting repair in the budget. On a reproducibility
argument it is the most interesting one: it is where a profile's variance is,
it is paid identically by a compact graph and by a graph seven times its size,
and a graph that keeps it needs repeated jobs before any latency ordering can
be stated.

Usage:  python3 -I analysis/partition_variance.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402


def cell_table(cells):
    """Per-cell partition times, job means and peak memory, run-ordered."""
    rows = []
    for model in cio.MODEL_ORDER:
        for soc in cio.SOCS:
            jobs = cells[(model, soc)]
            npu, cpu = zip(*(cio.partition_times_us(j) for j in jobs))
            rows.append({
                "model": model,
                "soc": soc,
                "npu_us": np.asarray(npu, dtype=float),
                "cpu_us": np.asarray(cpu, dtype=float),
                "latency_ms": np.array([j["samples_ms"].mean() for j in jobs]),
            })
    return rows


def cv_pct(a):
    a = np.asarray(a, dtype=float)
    return float(100.0 * a.std(ddof=1) / a.mean())


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_repeated_jobs(root)
    cells = cio.repeated_cells(jobs)
    rows = cell_table(cells)

    # ---- 1/2. reproducibility of the two islands, beside the job mean ----
    quantities = {
        "npu_partition_time": [r["npu_us"] for r in rows],
        "cpu_partition_time": [r["cpu_us"] for r in rows],
        "job_mean_latency": [r["latency_ms"] for r in rows],
    }
    repro_rows = []
    repro = {}
    for name, groups in quantities.items():
        cvs = np.array([cv_pct(g) for g in groups])
        icc = cio.icc1(groups)
        r, rel = cio.split_half(groups, np.mean)
        repro[name] = {
            "icc1": round(icc, 4),
            "split_half_r": round(r, 4),
            "between_job_cv_pct_median": round(float(np.median(cvs)), 3),
            "between_job_cv_pct_min": round(float(cvs.min()), 3),
            "between_job_cv_pct_max": round(float(cvs.max()), 3),
            "n_cells": len(groups),
            "n_jobs_per_cell": cio.N_JOBS_PER_CELL,
        }
        repro_rows.append([name, f"{icc:.4f}", f"{r:.4f}",
                           f"{np.median(cvs):.3f}", f"{cvs.min():.3f}",
                           f"{cvs.max():.3f}"])
    cio.write_csv(os.path.join(out_dir, "partition_reproducibility.csv"),
                  ["quantity", "icc1", "split_half_r", "between_job_cv_pct_median",
                   "between_job_cv_pct_min", "between_job_cv_pct_max"], repro_rows)

    # paired test across the twenty cells: is the CPU island noisier?
    cpu_cv = np.array([cv_pct(r["cpu_us"]) for r in rows])
    npu_cv = np.array([cv_pct(r["npu_us"]) for r in rows])
    wil = stats.wilcoxon(cpu_cv, npu_cv)
    cv_ratio = cpu_cv / npu_cv

    # ---- level against variance: the island's share of each ----
    level_share, var_share, per_cell_rows = [], [], []
    for r in rows:
        total = r["npu_us"] + r["cpu_us"]
        ls = 100.0 * r["cpu_us"].mean() / total.mean()
        vs = 100.0 * r["cpu_us"].var(ddof=1) / (r["cpu_us"].var(ddof=1)
                                                + r["npu_us"].var(ddof=1))
        level_share.append(ls)
        var_share.append(vs)
        per_cell_rows.append([
            r["model"], r["soc"],
            f"{r['npu_us'].mean():.1f}", f"{cv_pct(r['npu_us']):.3f}",
            f"{r['cpu_us'].mean():.1f}", f"{cv_pct(r['cpu_us']):.3f}",
            f"{ls:.2f}", f"{vs:.1f}",
        ])
    cio.write_csv(os.path.join(out_dir, "partition_cost_per_cell.csv"),
                  ["model", "soc", "npu_us_mean", "npu_cv_pct",
                   "cpu_us_mean", "cpu_cv_pct", "cpu_level_share_pct",
                   "cpu_variance_share_pct"], per_cell_rows)

    pooled_cpu_var = float(sum(r["cpu_us"].var(ddof=1) for r in rows))
    pooled_npu_var = float(sum(r["npu_us"].var(ddof=1) for r in rows))
    pooled_var_share = 100.0 * pooled_cpu_var / (pooled_cpu_var + pooled_npu_var)
    pooled_level_share = 100.0 * sum(r["cpu_us"].mean() for r in rows) / sum(
        (r["cpu_us"] + r["npu_us"]).mean() for r in rows)

    # ---- per-operator-type noise inside the island ----
    op_rows = []
    by_type = {}
    for j in jobs:
        for op in j["cpu_fallback_operators"]:
            by_type.setdefault(op["type"], []).append(float(op["time_us"]))
    for op_type in sorted(by_type):
        a = np.asarray(by_type[op_type], dtype=float)
        op_rows.append([op_type, len(a), f"{a.mean():.1f}", f"{cv_pct(a):.2f}"])
    cio.write_csv(os.path.join(out_dir, "cpu_island_operator_noise.csv"),
                  ["operator_type", "n_readings", "mean_us", "cv_pct"], op_rows)

    # ---- 3. the island as an architecture-independent fixed cost ----
    fixed_rows, spreads = [], []
    for soc in cio.SOCS:
        means = {m: float(np.mean([cio.partition_times_us(j)[1]
                                   for j in cells[(m, soc)]]))
                 for m in cio.MODEL_ORDER}
        spread = max(means.values()) / min(means.values())
        spreads.append(spread)
        fixed_rows.append([soc] + [f"{means[m]:.1f}" for m in cio.MODEL_ORDER]
                          + [f"{spread:.4f}"])
    cio.write_csv(os.path.join(out_dir, "cpu_island_fixed_cost.csv"),
                  ["soc"] + [f"cpu_us_{m}" for m in cio.MODEL_ORDER]
                  + ["max_over_min"], fixed_rows)

    param_range = max(cio.PARAMS.values()) / min(cio.PARAMS.values())
    summary = {
        "protocol": {
            "n_jobs": len(jobs),
            "n_cells": len(rows),
            "n_jobs_per_cell": cio.N_JOBS_PER_CELL,
            "source": "reproducibility_package/0{1,2}_*/profiling_and_aihub/all_jobs.json",
            "quantity": "delegate partition operator time, as the profiler "
                        "reports it; operator time is internal accounting and "
                        "does not sum to the job's mean latency",
        },
        "reproducibility": repro,
        "cv_contrast": {
            "cpu_over_npu_cv_median": round(float(np.median(cv_ratio)), 1),
            "cpu_over_npu_cv_min": round(float(cv_ratio.min()), 1),
            "cpu_over_npu_cv_max": round(float(cv_ratio.max()), 1),
            "wilcoxon_statistic": float(wil.statistic),
            "wilcoxon_p": float(wil.pvalue),
            "n_cells": len(rows),
        },
        "level_against_variance": {
            "cpu_level_share_pct": round(pooled_level_share, 2),
            "cpu_variance_share_pct": round(pooled_var_share, 1),
            "over_representation": round(pooled_var_share / pooled_level_share, 1),
            "per_cell_level_share_range": [round(min(level_share), 2),
                                           round(max(level_share), 2)],
            "reading": "the delegated island is about a twentieth of the "
                       "profiled operator time and carries far more than a "
                       "twentieth of its between-job variance",
        },
        "cpu_island_operator_noise": {
            r[0]: {"n": int(r[1]), "mean_us": float(r[2]), "cv_pct": float(r[3])}
            for r in op_rows
        },
        "fixed_cost": {
            "max_over_min_per_target": {
                row[0]: float(row[-1]) for row in fixed_rows},
            "spread_min": round(float(min(spreads)), 4),
            "spread_max": round(float(max(spreads)), 4),
            "parameter_range_covered": round(param_range, 3),
            "reading": "the island's cost is set by the export and the target, "
                       "not by the architecture, as the bilinear resize is",
        },
        "amdahl_ceiling_note": "removing the island bounds a mean-latency gain "
                               "at about 1.05x (results/operator_cost_decomposition.json); "
                               "its value is reproducibility, not speed",
    }
    cio.write_json(os.path.join(out_dir, "partition_variance.json"), summary)

    # ---- console account ----
    print("where a profile's irreproducibility lives")
    print(f"  {len(jobs)} jobs, {len(rows)} cells, "
          f"{cio.N_JOBS_PER_CELL} independent jobs per cell\n")
    print("1/2. reproducibility across ten independent jobs")
    for name, d in repro.items():
        print(f"  {name:20s} ICC(1)={d['icc1']:.4f}  between-job CV "
              f"median {d['between_job_cv_pct_median']:.2f}% "
              f"(range {d['between_job_cv_pct_min']:.2f}"
              f"-{d['between_job_cv_pct_max']:.2f}%)")
    c = summary["cv_contrast"]
    print(f"  the CPU island's CV is {c['cpu_over_npu_cv_median']:.1f}x the NPU "
          f"island's (median over {c['n_cells']} cells, range "
          f"{c['cpu_over_npu_cv_min']:.1f}-{c['cpu_over_npu_cv_max']:.1f}x), "
          f"Wilcoxon p={c['wilcoxon_p']:.2g}")
    lv = summary["level_against_variance"]
    print(f"  it is {lv['cpu_level_share_pct']:.2f}% of profiled operator time "
          f"and {lv['cpu_variance_share_pct']:.1f}% of its between-job "
          f"variance: {lv['over_representation']:.1f}x over-represented")
    for op_type, d in summary["cpu_island_operator_noise"].items():
        print(f"    {op_type:10s} n={d['n']:3d} mean {d['mean_us']:7.1f} us  "
              f"CV {d['cv_pct']:.2f}%")
    f = summary["fixed_cost"]
    print("\n3. the island is a fixed cost of the export")
    print(f"  its mean time varies {f['spread_min']:.4f}-{f['spread_max']:.4f}x "
          f"between the four configurations of a target over a "
          f"{f['parameter_range_covered']:.2f}x parameter range")
    print("\n  verdict: the accelerator partition is deterministic to a few "
          "tenths of a per cent;\n           the delegated island is where a "
          "profile's variance is, and a compact graph\n           pays it in "
          "full")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
