#!/usr/bin/env python3
"""Converting a published mean latency into a frame budget, and how far to trust it.

Section VIII-E establishes that a mean latency is not a frame budget. That is of
no use to a reader whose own measurements, and every number in the literature it
sits in, are means. The 4,000 per-sample times behind the 40 shipped profiles are
enough to supply the conversion, to bound its error, and to say how the headroom
it asks for changes with the silicon.

Four things are computed.

1. *A conversion rule.* The 99th percentile of a job divided by its mean is
   compared with 1 + z * CV at the standard normal 99th-percentile quantile
   z = 2.3263, with no parameter fitted, and with a lognormal estimate. The rule
   is then applied in the degraded case where only a mean is available, using
   the median CV of the forty jobs as a stand-in.

2. *Whether the CV travels.* Each configuration-device cell was profiled twice.
   If the CV of one job predicts the CV of the other, the dispersion is a
   property of the cell and the rule can be carried to a cell someone else
   profiles; if it does not, the rule is a per-job curiosity.

3. *Headroom against generation.* The CV and the percentile ratio are regressed
   on the release order of the five targets.

4. *Whether the frame-budget conclusion survives its own sampling error.* A
   99th percentile taken from 100 samples rests on about one observation, so the
   percentile of each cell is bootstrapped over its pooled samples and the
   resulting interval is tested against the three frame budgets.

Usage:  python3 -I analysis/latency_percentile_model.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

N_BOOTSTRAP = 4000
SEED = 20261204


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_profiler_jobs(root)

    per_job = []
    for job in jobs:
        s = job["samples_ms"]
        mean = float(s.mean())
        sd = float(s.std(ddof=1))
        per_job.append({
            "model": job["model"],
            "soc": job["soc"],
            "seed": job["seed"],
            "n_samples": int(s.size),
            "mean_ms": mean,
            "sd_ms": sd,
            "cv": sd / mean,
            "p99_ms": float(np.percentile(s, 99)),
            "p99_over_mean": float(np.percentile(s, 99) / mean),
            "skewness": float(stats.skew(s)),
            "excess_kurtosis": float(stats.kurtosis(s)),
            "shapiro_p": float(stats.shapiro(s).pvalue),
            "shapiro_p_log": float(stats.shapiro(np.log(s)).pvalue),
            "log_mean": float(np.log(s).mean()),
            "log_sd": float(np.log(s).std(ddof=1)),
        })

    cv = np.array([r["cv"] for r in per_job])
    ratio = np.array([r["p99_over_mean"] for r in per_job])
    mean_ms = np.array([r["mean_ms"] for r in per_job])
    p99 = np.array([r["p99_ms"] for r in per_job])

    # ---------------- 1. the conversion rule ----------------
    def score(predicted):
        return {
            "mae_ms": float(np.abs(predicted - p99).mean()),
            "mape_pct": float((np.abs(predicted - p99) / p99).mean() * 100),
            "max_abs_err_ms": float(np.abs(predicted - p99).max()),
            "max_abs_err_pct": float((np.abs(predicted - p99) / p99).max() * 100),
        }

    rules = {
        "mean only (p99 = mean)": score(mean_ms),
        f"normal quantile, 1+{cio.Z99:.4f}*CV": score(mean_ms * (1 + cio.Z99 * cv)),
        "lognormal quantile": score(np.array([
            np.exp(r["log_mean"] + cio.Z99 * r["log_sd"]) for r in per_job])),
    }
    fitted = stats.linregress(cv, ratio)
    rules[f"fitted, {fitted.slope:.3f}*CV+{fitted.intercept:.3f}"] = score(
        mean_ms * (fitted.slope * cv + fitted.intercept))
    median_cv = float(np.median(cv))
    fixed_factor = 1 + cio.Z99 * median_cv
    rules[f"median CV, {fixed_factor:.3f}*mean"] = score(mean_ms * fixed_factor)

    # ---------------- 2. does the CV travel ----------------
    cells = cio.jobs_by_cell(jobs)
    cv_a, cv_b, ratio_a, ratio_b = [], [], [], []
    for key in sorted(cells):
        group = cells[key]
        if len(group) != 2:
            continue
        a, b = (g["samples_ms"] for g in group)
        cv_a.append(a.std(ddof=1) / a.mean())
        cv_b.append(b.std(ddof=1) / b.mean())
        ratio_a.append(np.percentile(a, 99) / a.mean())
        ratio_b.append(np.percentile(b, 99) / b.mean())
    cv_repeat = stats.pearsonr(cv_a, cv_b)
    ratio_repeat = stats.pearsonr(ratio_a, ratio_b)

    # ---------------- 3. headroom against generation ----------------
    gen = np.array([cio.SOC_GENERATION[r["soc"]] for r in per_job])
    cv_vs_gen = stats.spearmanr(gen, cv)
    ratio_vs_gen = stats.spearmanr(gen, ratio)
    per_soc = []
    for soc in cio.SOCS:
        sel = [r for r in per_job if r["soc"] == soc]
        c = np.array([r["cv"] for r in sel])
        q = np.array([r["p99_over_mean"] for r in sel])
        per_soc.append({
            "soc": soc,
            "generation_index": cio.SOC_GENERATION[soc],
            "n_jobs": len(sel),
            "cv_mean": float(c.mean()),
            "cv_sd": float(c.std(ddof=1)),
            "p99_over_mean_mean": float(q.mean()),
            "p99_over_mean_sd": float(q.std(ddof=1)),
        })

    # ---------------- 4. bootstrap of the percentile ----------------
    rng = np.random.default_rng(SEED)
    boot_rows = []
    for key in sorted(cells):
        model, soc = key
        pooled = np.concatenate([g["samples_ms"] for g in cells[key]])
        draws = np.percentile(
            rng.choice(pooled, size=(N_BOOTSTRAP, pooled.size), replace=True),
            99, axis=1)
        lo, hi = (float(v) for v in np.percentile(draws, [2.5, 97.5]))
        point = float(np.percentile(pooled, 99))
        row = {
            "model": model,
            "soc": soc,
            "n_samples": int(pooled.size),
            "mean_ms": float(pooled.mean()),
            "p99_ms": point,
            "p99_ci_low_ms": lo,
            "p99_ci_high_ms": hi,
            "ci_width_relative": (hi - lo) / point,
        }
        for name, budget in cio.FRAME_BUDGETS_MS.items():
            row[f"p99_passes_{name.replace(' ', '')}"] = point <= budget
            row[f"ci_straddles_{name.replace(' ', '')}"] = lo <= budget <= hi
        boot_rows.append(row)

    budget_summary = {}
    for name, budget in cio.FRAME_BUDGETS_MS.items():
        key = name.replace(" ", "")
        budget_summary[name] = {
            "budget_ms": budget,
            "cells_passing_on_mean": sum(1 for r in boot_rows
                                         if r["mean_ms"] <= budget),
            "cells_passing_at_p99": sum(1 for r in boot_rows
                                        if r[f"p99_passes_{key}"]),
            "cells_whose_p99_ci_straddles_budget":
                sum(1 for r in boot_rows if r[f"ci_straddles_{key}"]),
            "n_cells": len(boot_rows),
        }

    cio.write_csv(
        os.path.join(out_dir, "latency_percentile_per_job.csv"),
        ["model", "soc", "seed", "mean_ms", "sd_ms", "cv", "p99_ms",
         "p99_over_mean", "skewness", "excess_kurtosis", "shapiro_p"],
        [[r["model"], r["soc"], r["seed"], f"{r['mean_ms']:.4f}",
          f"{r['sd_ms']:.4f}", f"{r['cv']:.5f}", f"{r['p99_ms']:.4f}",
          f"{r['p99_over_mean']:.4f}", f"{r['skewness']:+.4f}",
          f"{r['excess_kurtosis']:+.4f}", f"{r['shapiro_p']:.3e}"]
         for r in per_job],
    )
    cio.write_csv(
        os.path.join(out_dir, "latency_percentile_rules.csv"),
        ["rule", "mae_ms", "mape_pct", "max_abs_err_ms", "max_abs_err_pct"],
        [[name, f"{v['mae_ms']:.4f}", f"{v['mape_pct']:.3f}",
          f"{v['max_abs_err_ms']:.4f}", f"{v['max_abs_err_pct']:.3f}"]
         for name, v in rules.items()],
    )
    cio.write_csv(
        os.path.join(out_dir, "latency_jitter_by_generation.csv"),
        ["soc", "generation_index", "n_jobs", "cv_mean", "cv_sd",
         "p99_over_mean_mean", "p99_over_mean_sd"],
        [[r["soc"], r["generation_index"], r["n_jobs"], f"{r['cv_mean']:.5f}",
          f"{r['cv_sd']:.5f}", f"{r['p99_over_mean_mean']:.4f}",
          f"{r['p99_over_mean_sd']:.4f}"] for r in per_soc],
    )
    cio.write_csv(
        os.path.join(out_dir, "latency_tail_bootstrap.csv"),
        ["model", "soc", "n_samples", "mean_ms", "p99_ms", "p99_ci_low_ms",
         "p99_ci_high_ms", "ci_width_relative"],
        [[r["model"], r["soc"], r["n_samples"], f"{r['mean_ms']:.4f}",
          f"{r['p99_ms']:.4f}", f"{r['p99_ci_low_ms']:.4f}",
          f"{r['p99_ci_high_ms']:.4f}", f"{r['ci_width_relative']:.4f}"]
         for r in boot_rows],
    )
    cio.write_json(os.path.join(out_dir, "latency_percentile_model.json"), {
        "n_jobs": len(per_job),
        "n_samples_total": int(sum(r["n_samples"] for r in per_job)),
        "cv_range": [float(cv.min()), float(cv.max())],
        "cv_median": median_cv,
        "p99_over_mean_range": [float(ratio.min()), float(ratio.max())],
        "p99_over_mean_median": float(np.median(ratio)),
        "z99": cio.Z99,
        "rules": rules,
        "fixed_factor_from_median_cv": fixed_factor,
        "fitted_ratio_slope": float(fitted.slope),
        "fitted_ratio_intercept": float(fitted.intercept),
        "fitted_ratio_r2": float(fitted.rvalue ** 2),
        "shapiro_rejected_raw": int(sum(1 for r in per_job if r["shapiro_p"] < 0.05)),
        "shapiro_rejected_log": int(sum(1 for r in per_job if r["shapiro_p_log"] < 0.05)),
        "skewness_median": float(np.median([r["skewness"] for r in per_job])),
        "cv_job_to_job_pearson": float(cv_repeat.statistic),
        "cv_job_to_job_p": float(cv_repeat.pvalue),
        "ratio_job_to_job_pearson": float(ratio_repeat.statistic),
        "cv_vs_generation_spearman": float(cv_vs_gen.statistic),
        "cv_vs_generation_p": float(cv_vs_gen.pvalue),
        "p99_ratio_vs_generation_spearman": float(ratio_vs_gen.statistic),
        "p99_ratio_vs_generation_p": float(ratio_vs_gen.pvalue),
        "per_soc": per_soc,
        "bootstrap": {"n_resamples": N_BOOTSTRAP, "seed": SEED, "cells": boot_rows,
                      "ci_width_relative_median":
                          float(np.median([r["ci_width_relative"] for r in boot_rows])),
                      "ci_width_relative_max":
                          float(max(r["ci_width_relative"] for r in boot_rows))},
        "frame_budgets": budget_summary,
    })

    print(f"{len(per_job)} jobs, {sum(r['n_samples'] for r in per_job)} per-sample times")
    print(f"CV {cv.min()*100:.2f}-{cv.max()*100:.2f}% (median {median_cv*100:.2f}%); "
          f"p99/mean {ratio.min():.3f}-{ratio.max():.3f} (median {np.median(ratio):.3f})")
    print("\nconverting a mean into a 99th percentile:")
    for name, v in rules.items():
        print(f"  {name:36s} MAE {v['mae_ms']:6.3f} ms  "
              f"MAPE {v['mape_pct']:5.2f}%  worst {v['max_abs_err_pct']:5.2f}%")
    print(f"\nthe dispersion travels: CV of one job against the other of the same "
          f"cell, r={cv_repeat.statistic:+.3f} (p={cv_repeat.pvalue:.1e}, n={len(cv_a)} cells); "
          f"percentile ratio r={ratio_repeat.statistic:+.3f}")
    print(f"distribution shape: normality rejected in "
          f"{sum(1 for r in per_job if r['shapiro_p'] < 0.05)}/{len(per_job)} jobs, "
          f"median skewness {np.median([r['skewness'] for r in per_job]):+.3f}, "
          f"so the rule is an empirical calibration and not a distributional claim")
    print("\nheadroom against release order:")
    for r in per_soc:
        print(f"  {r['soc']} (gen {r['generation_index']}) CV={r['cv_mean']*100:5.2f}% "
              f"+-{r['cv_sd']*100:4.2f}  p99/mean={r['p99_over_mean_mean']:.3f}")
    print(f"  CV against generation: Spearman {cv_vs_gen.statistic:+.3f} "
          f"(p={cv_vs_gen.pvalue:.1e}); p99/mean {ratio_vs_gen.statistic:+.3f} "
          f"(p={ratio_vs_gen.pvalue:.3f})")
    print(f"\nbootstrap of the cell percentile ({N_BOOTSTRAP} resamples): relative 95% CI "
          f"width median {np.median([r['ci_width_relative'] for r in boot_rows])*100:.2f}%, "
          f"max {max(r['ci_width_relative'] for r in boot_rows)*100:.2f}%")
    for name, v in budget_summary.items():
        print(f"  {name}: {v['cells_passing_on_mean']}/{v['n_cells']} cells pass on the mean, "
              f"{v['cells_passing_at_p99']} at the 99th percentile, "
              f"{v['cells_whose_p99_ci_straddles_budget']} with a CI straddling the budget")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
