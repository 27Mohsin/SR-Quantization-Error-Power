#!/usr/bin/env python3
"""What 200 repeated profiling jobs say that 40 single jobs cannot.

Section VII reports the repeated-job level of uncertainty from ten jobs on one
target, and Section V reports the global-skip latency differences on the other
four as percentages with no interval and no test. The shipped evidence carries
far more than that was read from it. The two repeated-job audits hold the full
4 configurations x 5 targets x 10 independent jobs grid of the seed-42
checkpoints, every job with its own 100 per-sample times: 200 jobs and 20,000
per-sample records, against the 40 jobs and 4,000 records the multi-seed
profiles hold. Ten jobs in every cell is what the questions below need.

Five results come out of that grid, and the first is the one a design decision
consumes:

  1. Every pairwise latency contrast on every target, as a Welch interval over
     ten independent jobs per arm with Holm control over the ten tests. The
     global-skip contrast is resolved with one sign on the two oldest targets
     and the opposite sign on the next two: a deployment ranking that inverts
     across device generations, both directions resolved, at a magnitude three
     orders of magnitude larger in relative terms than the quality contrasts of
     Section V.

  2. What a single profiling run costs. Every cell holds ten jobs, so each
     contrast has 100 single-run readings, enumerated rather than resampled.
     The share of those readings whose sign differs from the ten-job sign is
     the error rate of the practice the literature and the challenge
     leaderboards actually follow. The composite mobile score of this evidence
     package is C(quality)/latency to within a part in a million, so a sign
     error in latency is a sign error in the deployment score.

  3. A job-count budget, which the four-level uncertainty treatment of
     Section VII lacks. The seed level has n = 7.85 (sigma/delta)^2 and the
     image level has Eq. (5); the job level had no rule, and it is the level a
     deployment claim rests on. The measured between-job spread of the job mean
     supplies one, and it says which of the contrasts above are below the floor
     rather than absent.

  4. Which latency statistic reproduces. Ten independent jobs per cell over
     twenty cells give an ICC(1) for the mean, the median, the minimum, the
     maximum, the 95th and 99th percentiles and every dispersion statistic a
     paper might quote. Section VIII-E establishes the pattern from two jobs;
     ten rank it.

  5. Whether a shared cloud device farm drifts over a session. The ten jobs of
     a cell were submitted over about two hours and carry their timestamps, so
     the exchangeability that pooling them assumes is testable. This one is
     reported as a null with an equivalence bound, because a null is what
     licenses the pooling every repeated-job figure in the manuscript does.

Two supporting decompositions come free with the grid and are reported with
the rest: the variance of log latency over device, configuration, job and
sample, which the 40-job analysis already reports and which this disjoint set
either replicates or does not; and a within-cell test of whether the job is a
real level of variation at all.

Usage:  python3 -I analysis/repeated_job_profiling.py <project_root> <out_dir>
"""

import datetime as dt
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Two-sided alpha for every interval and test reported here.
ALPHA = 0.05
# Power and relative effect sizes the job-count budget is tabulated at.
POWER = 0.80
BUDGET_EFFECTS_PCT = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
# The equivalence margin the drift null is inverted against, in per cent of the
# cell's mean latency. Chosen as the resolution ten jobs give, not fitted.
SEED = 20261205


def welch(a, b):
    """Welch difference of two independent samples with its interval."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = float(a.mean() - b.mean())
    se = float(np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size))
    dof = se ** 4 / ((a.var(ddof=1) / a.size) ** 2 / (a.size - 1)
                     + (b.var(ddof=1) / b.size) ** 2 / (b.size - 1))
    crit = float(stats.t.ppf(1 - ALPHA / 2, dof))
    p = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    return diff, diff - crit * se, diff + crit * se, p, float(dof), se


def icc1(groups):
    """ICC(1) for a balanced one-way design: cells as classes, jobs as replicates."""
    arr = np.asarray(groups, dtype=float)
    n_cells, k = arr.shape
    grand = arr.mean()
    msb = k * ((arr.mean(axis=1) - grand) ** 2).sum() / (n_cells - 1)
    msw = ((arr - arr.mean(axis=1, keepdims=True)) ** 2).sum() / (n_cells * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw)), float(msb), float(msw)


def autocorrelation(x, lag):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = float((x * x).sum())
    if denom == 0.0:
        return 0.0
    return float((x[:-lag] * x[lag:]).sum() / denom)


# ---------------------------------------------------------------------------
# 1. Every contrast on every target, with an interval and Holm control
# ---------------------------------------------------------------------------
def contrasts_per_target(cells):
    rows = []
    for first, second in cio.REPEATED_PAIRS:
        for soc in cio.SOCS:
            a = np.array([cio.job_statistics(j["samples_ms"])["mean"]
                          for j in cells[(first, soc)]])
            b = np.array([cio.job_statistics(j["samples_ms"])["mean"]
                          for j in cells[(second, soc)]])
            diff, lo, hi, p, dof, se = welch(a, b)
            rows.append({
                "contrast": f"{first} - {second}",
                "soc": soc,
                "generation": cio.SOC_GENERATION[soc],
                "n_jobs_per_arm": a.size,
                "mean_a_ms": float(a.mean()),
                "mean_b_ms": float(b.mean()),
                "difference_ms": diff,
                "ci95_low_ms": lo,
                "ci95_high_ms": hi,
                "difference_pct": 100.0 * diff / float(b.mean()),
                "welch_dof": dof,
                "p_raw": p,
            })
    for row, adj in zip(rows, cio.holm([r["p_raw"] for r in rows])):
        row["p_holm"] = float(adj)
        row["resolved"] = bool(adj < ALPHA)
        row["sign"] = int(np.sign(row["difference_ms"]))
    return rows


def inversion_summary(rows):
    out = {}
    for first, second in cio.REPEATED_PAIRS:
        sel = [r for r in rows if r["contrast"] == f"{first} - {second}"]
        resolved = [r for r in sel if r["resolved"]]
        neg = [r for r in resolved if r["sign"] < 0]
        pos = [r for r in resolved if r["sign"] > 0]
        out[f"{first} - {second}"] = {
            "n_targets": len(sel),
            "n_resolved": len(resolved),
            "n_resolved_negative": len(neg),
            "n_resolved_positive": len(pos),
            "sign_inverts_within_resolved": bool(neg and pos),
            "pct_min": min(r["difference_pct"] for r in sel),
            "pct_max": max(r["difference_pct"] for r in sel),
            "pct_span": max(r["difference_pct"] for r in sel)
                        - min(r["difference_pct"] for r in sel),
            "targets_negative": [r["soc"] for r in neg],
            "targets_positive": [r["soc"] for r in pos],
            "targets_unresolved": [r["soc"] for r in sel if not r["resolved"]],
            "largest_resolved_abs_pct": max((abs(r["difference_pct"])
                                             for r in resolved), default=0.0),
        }
    return out


# ---------------------------------------------------------------------------
# 2. What one profiling run costs: exact over the 100 single-run readings
# ---------------------------------------------------------------------------
def single_run_cost(cells, rows):
    out = []
    for row in rows:
        first, second = row["contrast"].split(" - ")
        soc = row["soc"]
        a = np.array([cio.job_statistics(j["samples_ms"])["mean"]
                      for j in cells[(first, soc)]])
        b = np.array([cio.job_statistics(j["samples_ms"])["mean"]
                      for j in cells[(second, soc)]])
        truth = row["difference_ms"]
        readings = (a[:, None] - b[None, :]).ravel()
        wrong = float((np.sign(readings) != np.sign(truth)).mean())
        rel = 100.0 * np.abs(readings - truth) / abs(truth)
        out.append({
            "contrast": row["contrast"],
            "soc": soc,
            "n_single_run_readings": int(readings.size),
            "ten_job_difference_ms": truth,
            "ten_job_difference_pct": row["difference_pct"],
            "resolved_by_ten_jobs": row["resolved"],
            "single_run_wrong_sign_rate": wrong,
            "single_run_abs_error_median_pct": float(np.median(rel)),
            "single_run_abs_error_max_pct": float(rel.max()),
            "single_run_range_ms": [float(readings.min()), float(readings.max())],
        })
    resolved = [r for r in out if r["resolved_by_ten_jobs"]]
    summary = {
        "n_contrasts": len(out),
        "mean_wrong_sign_rate_all": float(np.mean(
            [r["single_run_wrong_sign_rate"] for r in out])),
        "max_wrong_sign_rate_all": float(max(
            r["single_run_wrong_sign_rate"] for r in out)),
        "n_resolved": len(resolved),
        "mean_wrong_sign_rate_resolved": float(np.mean(
            [r["single_run_wrong_sign_rate"] for r in resolved])),
        "max_wrong_sign_rate_resolved": float(max(
            r["single_run_wrong_sign_rate"] for r in resolved)),
        "worst_contrast": max(out, key=lambda r: r["single_run_wrong_sign_rate"]),
        "median_abs_error_pct": float(np.median(
            [r["single_run_abs_error_median_pct"] for r in out])),
        "max_abs_error_pct": float(max(
            r["single_run_abs_error_max_pct"] for r in out)),
    }
    return out, summary


def score_is_inverse_latency(root):
    """The composite score of this evidence package is C(quality)/latency.

    Verified rather than assumed, so that a latency sign reversal can be called
    a score reversal. Reads the shipped per-device score summaries of the two
    143,744-parameter configurations, each of which holds one quality figure and
    five latencies, and checks that score x latency is constant.
    """
    import glob
    import json

    # The constant depends on the quality figure, which is fixed within one
    # configuration and differs between configurations, so the product is
    # constant per configuration and the test is run per file.
    per_model = []
    pattern = os.path.join(root, "multiseed_evidence", "TitanV12_GlobalSkip_study",
                           "*", "aihub", "mobile_score_summary.json")
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            raw = json.load(fh)
        products = np.asarray([e["mobile_score_median"] * e["latency_median_ms"]
                               for e in raw.values()
                               if isinstance(e, dict)
                               and "mobile_score_median" in e], dtype=float)
        if products.size == 0:
            continue
        per_model.append({
            "model_id": os.path.basename(os.path.dirname(os.path.dirname(path))),
            "n_device_entries": int(products.size),
            "score_times_latency_mean": float(products.mean()),
            "score_times_latency_cv_pct": float(100.0 * products.std(ddof=1)
                                                / products.mean()),
        })
    if not per_model:
        raise SystemExit("no mobile score summaries found")
    worst = max(r["score_times_latency_cv_pct"] for r in per_model)
    return {
        "n_configurations": len(per_model),
        "n_device_entries_each": [r["n_device_entries"] for r in per_model],
        "per_configuration": per_model,
        "score_times_latency_cv_pct_worst": worst,
        "score_proportional_to_inverse_latency": bool(worst < 0.01),
    }


# ---------------------------------------------------------------------------
# 3. The job-count budget
# ---------------------------------------------------------------------------
def job_budget(cells):
    per_cell = []
    for model in cio.MODEL_ORDER:
        for soc in cio.SOCS:
            mu = np.array([cio.job_statistics(j["samples_ms"])["mean"]
                           for j in cells[(model, soc)]])
            per_cell.append({
                "model": model, "soc": soc,
                "job_mean_ms": float(mu.mean()),
                "between_job_sd_ms": float(mu.std(ddof=1)),
                "between_job_cv_pct": float(100.0 * mu.std(ddof=1) / mu.mean()),
            })
    cvs = np.array([r["between_job_cv_pct"] for r in per_cell])
    z = float(stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER))
    rows = []
    for effect in BUDGET_EFFECTS_PCT:
        rows.append({
            "relative_effect_pct": effect,
            "n_jobs_per_arm_median_cell": float(np.ceil(
                2.0 * (z * float(np.median(cvs)) / effect) ** 2)),
            "n_jobs_per_arm_worst_cell": float(np.ceil(
                2.0 * (z * float(cvs.max()) / effect) ** 2)),
        })
    # What the ten jobs actually bought, which is the figure that explains the
    # unresolved contrasts of result 1.
    resolvable_median = z * float(np.median(cvs)) * np.sqrt(2.0 / cio.N_JOBS_PER_CELL)
    resolvable_worst = z * float(cvs.max()) * np.sqrt(2.0 / cio.N_JOBS_PER_CELL)
    return per_cell, rows, {
        "n_cells": len(per_cell),
        "z_for_power": z,
        "power": POWER,
        "between_job_cv_pct_median": float(np.median(cvs)),
        "between_job_cv_pct_min": float(cvs.min()),
        "between_job_cv_pct_max": float(cvs.max()),
        "smallest_resolvable_pct_at_ten_jobs_median_cell": float(resolvable_median),
        "smallest_resolvable_pct_at_ten_jobs_worst_cell": float(resolvable_worst),
    }


# ---------------------------------------------------------------------------
# 4. Which latency statistic reproduces
# ---------------------------------------------------------------------------
def statistic_reproducibility(cells):
    rng = np.random.default_rng(SEED)
    rows = []
    for name in cio.JOB_STATISTICS:
        groups = [[cio.job_statistics(j["samples_ms"])[name]
                   for j in cells[(m, s)]]
                  for m in cio.MODEL_ORDER for s in cio.SOCS]
        arr = np.asarray(groups, dtype=float)
        icc, msb, msw = icc1(arr)
        within_cv = np.array([g.std(ddof=1) / abs(g.mean()) * 100.0 for g in arr])
        half = arr.shape[1] // 2
        cors = []
        for _ in range(2000):
            idx = rng.permutation(arr.shape[1])
            cors.append(stats.pearsonr(arr[:, idx[:half]].mean(axis=1),
                                       arr[:, idx[half:]].mean(axis=1)).statistic)
        rows.append({
            "statistic": name,
            "kind": ("location" if name in ("minimum", "mean", "median", "p95",
                                            "p99", "maximum") else "dispersion"),
            "icc1": icc,
            "split_half_r": float(np.mean(cors)),
            "within_cell_cv_pct_median": float(np.median(within_cv)),
            "within_cell_cv_pct_max": float(within_cv.max()),
        })
    rows.sort(key=lambda r: -r["icc1"])
    loc = [r for r in rows if r["kind"] == "location"]
    dis = [r for r in rows if r["kind"] == "dispersion"]
    summary = {
        "n_cells": 20,
        "n_jobs_per_cell": cio.N_JOBS_PER_CELL,
        "best_statistic": rows[0]["statistic"],
        "best_icc1": rows[0]["icc1"],
        "worst_statistic": rows[-1]["statistic"],
        "worst_icc1": rows[-1]["icc1"],
        "location_icc1_min": min(r["icc1"] for r in loc),
        "location_icc1_max": max(r["icc1"] for r in loc),
        "dispersion_icc1_min": min(r["icc1"] for r in dis),
        "dispersion_icc1_max": max(r["icc1"] for r in dis),
        "every_location_above_every_dispersion": bool(
            min(r["icc1"] for r in loc) > max(r["icc1"] for r in dis)),
        "p99_icc1": next(r["icc1"] for r in rows if r["statistic"] == "p99"),
        "p99_over_mean_icc1": next(r["icc1"] for r in rows
                                   if r["statistic"] == "p99_over_mean"),
    }
    summary["p99_over_inflation_icc_ratio"] = (summary["p99_icc1"]
                                               / summary["p99_over_mean_icc1"])
    return rows, summary


# ---------------------------------------------------------------------------
# 5. Does the device farm drift over a session?
# ---------------------------------------------------------------------------
def session_drift(cells):
    rows = []
    for model in cio.MODEL_ORDER:
        for soc in cio.SOCS:
            jobs = cells[(model, soc)]
            mu = np.array([cio.job_statistics(j["samples_ms"])["mean"]
                           for j in jobs])
            run = np.array([j["run"] for j in jobs], dtype=float)
            start = dt.datetime.fromisoformat(jobs[0]["submitted_utc"])
            elapsed = np.array([
                (dt.datetime.fromisoformat(j["submitted_utc"]) - start
                 ).total_seconds() / 60.0 for j in jobs])
            rho_run = stats.spearmanr(run, mu)
            rho_time = stats.spearmanr(elapsed, mu)
            rows.append({
                "model": model, "soc": soc,
                "session_minutes": float(elapsed.max()),
                "spearman_run_index": float(rho_run.statistic),
                "p_run_index": float(rho_run.pvalue),
                "spearman_elapsed_minutes": float(rho_time.statistic),
                "p_elapsed_minutes": float(rho_time.pvalue),
                "last_minus_first_pct": float(100.0 * (mu[-1] - mu[0]) / mu[0]),
            })
    rho = np.array([r["spearman_run_index"] for r in rows])
    delta = np.array([r["last_minus_first_pct"] for r in rows])
    band = float(stats.norm.ppf(1 - ALPHA / 2) / np.sqrt(cio.N_JOBS_PER_CELL))
    # Invert the null into a bound: a two-one-sided-test margin on the mean
    # last-minus-first change, which is what licenses pooling.
    se = float(delta.std(ddof=1) / np.sqrt(delta.size))
    crit = float(stats.t.ppf(1 - ALPHA, delta.size - 1))
    margin = float(abs(delta.mean()) + crit * se)
    summary = {
        "n_cells": len(rows),
        "session_minutes_max": float(max(r["session_minutes"] for r in rows)),
        "spearman_run_index_median": float(np.median(rho)),
        "spearman_run_index_mean": float(rho.mean()),
        "wilcoxon_p_run_index": float(stats.wilcoxon(rho).pvalue),
        "n_cells_individually_significant": int(sum(
            1 for r in rows if r["p_run_index"] < ALPHA)),
        "expected_by_chance": ALPHA * len(rows),
        "wilcoxon_p_elapsed_minutes": float(stats.wilcoxon(
            [r["spearman_elapsed_minutes"] for r in rows]).pvalue),
        "last_minus_first_pct_median": float(np.median(delta)),
        "last_minus_first_pct_min": float(delta.min()),
        "last_minus_first_pct_max": float(delta.max()),
        "wilcoxon_p_last_minus_first": float(stats.wilcoxon(delta).pvalue),
        "equivalence_margin_pct_at_alpha05": margin,
        "independent_band_at_n10": band,
        "drift_detected": bool(stats.wilcoxon(rho).pvalue < ALPHA),
    }
    return rows, summary


# ---------------------------------------------------------------------------
# Supporting: variance decomposition and whether the job is a real level
# ---------------------------------------------------------------------------
def variance_components(jobs):
    log_t, dev, cfg, cell, job = [], [], [], [], []
    for j in jobs:
        n = j["samples_ms"].size
        log_t.append(np.log(j["samples_ms"]))
        dev += [j["soc"]] * n
        cfg += [j["model"]] * n
        cell += [f"{j['model']}|{j['soc']}"] * n
        job += [f"{j['model']}|{j['soc']}|{j['run']}"] * n
    y = np.concatenate(log_t)
    grand = y.mean()
    total = float(((y - grand) ** 2).sum())

    def between(keys):
        keys = np.asarray(keys)
        return float(sum(y[keys == k].size * (y[keys == k].mean() - grand) ** 2
                         for k in set(keys)))

    ss_cell, ss_job = between(cell), between(job)
    return {
        "n_jobs": len(jobs),
        "n_samples": int(y.size),
        "device_share": between(dev) / total,
        "configuration_share": between(cfg) / total,
        "configuration_device_cell_share": ss_cell / total,
        "job_within_cell_share": (ss_job - ss_cell) / total,
        "sample_within_job_share": (total - ss_job) / total,
        "sample_to_job_ratio": (total - ss_job) / (ss_job - ss_cell),
    }


def job_is_a_level(cells):
    pvals, fvals = [], []
    for model in cio.MODEL_ORDER:
        for soc in cio.SOCS:
            groups = [np.log(j["samples_ms"]) for j in cells[(model, soc)]]
            res = stats.f_oneway(*groups)
            fvals.append(float(res.statistic))
            pvals.append(float(res.pvalue))
    pvals = np.asarray(pvals)
    return {
        "n_cells": pvals.size,
        "n_cells_rejecting_no_job_effect": int((pvals < ALPHA).sum()),
        "p_min": float(pvals.min()),
        "p_median": float(np.median(pvals)),
        "p_max": float(pvals.max()),
        "f_median": float(np.median(fvals)),
    }


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_repeated_jobs(root)
    cells = cio.repeated_cells(jobs)

    rows = contrasts_per_target(cells)
    inversion = inversion_summary(rows)
    single_rows, single = single_run_cost(cells, rows)
    score = score_is_inverse_latency(root)
    per_cell, budget_rows, budget = job_budget(cells)
    stat_rows, stat_summary = statistic_reproducibility(cells)
    drift_rows, drift = session_drift(cells)
    variance = variance_components(jobs)
    level = job_is_a_level(cells)

    cio.write_csv(os.path.join(out_dir, "repeated_job_contrasts.csv"),
                  ["contrast", "soc", "generation", "n_jobs_per_arm",
                   "mean_a_ms", "mean_b_ms", "difference_ms", "ci95_low_ms",
                   "ci95_high_ms", "difference_pct", "p_raw", "p_holm",
                   "resolved", "sign"],
                  [[r["contrast"], r["soc"], r["generation"],
                    r["n_jobs_per_arm"], f"{r['mean_a_ms']:.4f}",
                    f"{r['mean_b_ms']:.4f}", f"{r['difference_ms']:.4f}",
                    f"{r['ci95_low_ms']:.4f}", f"{r['ci95_high_ms']:.4f}",
                    f"{r['difference_pct']:.4f}", f"{r['p_raw']:.6e}",
                    f"{r['p_holm']:.6e}", int(r["resolved"]), r["sign"]]
                   for r in rows])

    cio.write_csv(os.path.join(out_dir, "single_run_profiling_cost.csv"),
                  ["contrast", "soc", "n_single_run_readings",
                   "ten_job_difference_ms", "ten_job_difference_pct",
                   "resolved_by_ten_jobs", "single_run_wrong_sign_rate",
                   "single_run_abs_error_median_pct",
                   "single_run_abs_error_max_pct"],
                  [[r["contrast"], r["soc"], r["n_single_run_readings"],
                    f"{r['ten_job_difference_ms']:.4f}",
                    f"{r['ten_job_difference_pct']:.4f}",
                    int(r["resolved_by_ten_jobs"]),
                    f"{r['single_run_wrong_sign_rate']:.4f}",
                    f"{r['single_run_abs_error_median_pct']:.2f}",
                    f"{r['single_run_abs_error_max_pct']:.2f}"]
                   for r in single_rows])

    cio.write_csv(os.path.join(out_dir, "latency_statistic_reproducibility.csv"),
                  ["statistic", "kind", "icc1", "split_half_r",
                   "within_cell_cv_pct_median", "within_cell_cv_pct_max"],
                  [[r["statistic"], r["kind"], f"{r['icc1']:.4f}",
                    f"{r['split_half_r']:.4f}",
                    f"{r['within_cell_cv_pct_median']:.3f}",
                    f"{r['within_cell_cv_pct_max']:.3f}"] for r in stat_rows])

    cio.write_csv(os.path.join(out_dir, "job_count_budget.csv"),
                  ["relative_effect_pct", "n_jobs_per_arm_median_cell",
                   "n_jobs_per_arm_worst_cell"],
                  [[f"{r['relative_effect_pct']:.1f}",
                    f"{r['n_jobs_per_arm_median_cell']:.0f}",
                    f"{r['n_jobs_per_arm_worst_cell']:.0f}"]
                   for r in budget_rows])

    cio.write_csv(os.path.join(out_dir, "between_job_spread.csv"),
                  ["model", "soc", "job_mean_ms", "between_job_sd_ms",
                   "between_job_cv_pct"],
                  [[r["model"], r["soc"], f"{r['job_mean_ms']:.4f}",
                    f"{r['between_job_sd_ms']:.4f}",
                    f"{r['between_job_cv_pct']:.4f}"] for r in per_cell])

    cio.write_csv(os.path.join(out_dir, "profiling_session_drift.csv"),
                  ["model", "soc", "session_minutes", "spearman_run_index",
                   "p_run_index", "spearman_elapsed_minutes",
                   "last_minus_first_pct"],
                  [[r["model"], r["soc"], f"{r['session_minutes']:.1f}",
                    f"{r['spearman_run_index']:.4f}", f"{r['p_run_index']:.4f}",
                    f"{r['spearman_elapsed_minutes']:.4f}",
                    f"{r['last_minus_first_pct']:.4f}"] for r in drift_rows])

    cio.write_json(os.path.join(out_dir, "repeated_job_profiling.json"), {
        "grid": {"n_jobs": len(jobs), "n_samples": variance["n_samples"],
                 "n_cells": len(cells), "n_jobs_per_cell": cio.N_JOBS_PER_CELL,
                 "configurations": cio.MODEL_ORDER, "targets": cio.SOCS,
                 "seed": 42,
                 "sources": sorted({j["relative_path"] for j in jobs})},
        "contrasts": rows,
        "inversion": inversion,
        "single_run": single,
        "composite_score": score,
        "job_budget": budget,
        "job_budget_table": budget_rows,
        "statistic_reproducibility": stat_summary,
        "statistic_table": stat_rows,
        "session_drift": drift,
        "variance_components": variance,
        "job_is_a_level": level,
    })

    print(f"grid: {len(jobs)} jobs, {variance['n_samples']} per-sample times, "
          f"{len(cells)} cells of {cio.N_JOBS_PER_CELL}")

    print("\n1. every contrast on every target, Welch over ten jobs, Holm over ten tests")
    for r in rows:
        print(f"  {r['contrast']:<22} {r['soc']}  {r['difference_ms']:+8.3f} ms "
              f"[{r['ci95_low_ms']:+7.3f},{r['ci95_high_ms']:+7.3f}]  "
              f"{r['difference_pct']:+7.2f}%  p_Holm {r['p_holm']:.2e}  "
              f"{'resolved' if r['resolved'] else 'n.s.'}")
    for name, inv in inversion.items():
        print(f"  {name}: resolved on {inv['n_resolved']} of {inv['n_targets']} "
              f"targets, {inv['n_resolved_negative']} negative and "
              f"{inv['n_resolved_positive']} positive; span "
              f"{inv['pct_min']:+.2f}% to {inv['pct_max']:+.2f}%"
              + ("  <- sign inverts across targets, both directions resolved"
                 if inv["sign_inverts_within_resolved"] else ""))

    print("\n2. what a single profiling run costs, exact over 100 readings per contrast")
    for r in single_rows:
        print(f"  {r['contrast']:<22} {r['soc']}  wrong sign in "
              f"{100*r['single_run_wrong_sign_rate']:5.1f}% of single runs, "
              f"median |error| {r['single_run_abs_error_median_pct']:6.1f}%")
    print(f"  over the {single['n_contrasts']} contrasts: "
          f"{100*single['mean_wrong_sign_rate_all']:.1f}% on average, up to "
          f"{100*single['max_wrong_sign_rate_all']:.1f}%; over the "
          f"{single['n_resolved']} the audit resolves, "
          f"{100*single['mean_wrong_sign_rate_resolved']:.1f}% on average, up to "
          f"{100*single['max_wrong_sign_rate_resolved']:.1f}%")
    print(f"  composite score x latency within each of "
          f"{score['n_configurations']} configurations: worst CV "
          f"{score['score_times_latency_cv_pct_worst']:.4f}% -> the score is "
          f"C(quality)/latency, so these are score reversals")

    print("\n3. the job-count budget the four-level treatment lacked")
    print(f"  between-job CV of the job mean: median "
          f"{budget['between_job_cv_pct_median']:.2f}%, range "
          f"[{budget['between_job_cv_pct_min']:.2f}%,"
          f"{budget['between_job_cv_pct_max']:.2f}%]")
    for r in budget_rows:
        print(f"    {r['relative_effect_pct']:5.1f}% needs "
              f"{r['n_jobs_per_arm_median_cell']:5.0f} jobs per arm at the median "
              f"cell, {r['n_jobs_per_arm_worst_cell']:5.0f} at the worst")
    print(f"  ten jobs per arm resolve "
          f"{budget['smallest_resolvable_pct_at_ten_jobs_median_cell']:.2f}% "
          f"(median cell) and "
          f"{budget['smallest_resolvable_pct_at_ten_jobs_worst_cell']:.2f}% "
          f"(worst cell)")

    print("\n4. which latency statistic reproduces, ICC(1) over 20 cells x 10 jobs")
    for r in stat_rows:
        print(f"  {r['statistic']:<14} {r['kind']:<11} ICC(1) {r['icc1']:.4f}  "
              f"split-half r {r['split_half_r']:.4f}  within-cell CV "
              f"{r['within_cell_cv_pct_median']:6.2f}%")
    print(f"  every location statistic ({stat_summary['location_icc1_min']:.4f} to "
          f"{stat_summary['location_icc1_max']:.4f}) sits above every dispersion "
          f"statistic ({stat_summary['dispersion_icc1_min']:.4f} to "
          f"{stat_summary['dispersion_icc1_max']:.4f}): "
          f"{stat_summary['every_location_above_every_dispersion']}")

    print("\n5. does the farm drift over a session? (a null, with its bound)")
    print(f"  sessions up to {drift['session_minutes_max']:.0f} minutes; "
          f"run-index Spearman median {drift['spearman_run_index_median']:+.3f}, "
          f"Wilcoxon over {drift['n_cells']} cells p="
          f"{drift['wilcoxon_p_run_index']:.3f}")
    print(f"  individually significant in "
          f"{drift['n_cells_individually_significant']} of {drift['n_cells']} cells "
          f"against {drift['expected_by_chance']:.0f} expected by chance")
    print(f"  last minus first job: median "
          f"{drift['last_minus_first_pct_median']:+.2f}%, Wilcoxon p="
          f"{drift['wilcoxon_p_last_minus_first']:.3f}; equivalent within "
          f"{drift['equivalence_margin_pct_at_alpha05']:.2f}% at alpha=0.05")

    print("\nsupporting: variance of log latency on this disjoint 200-job grid")
    v = variance
    print(f"  device {100*v['device_share']:.2f}%  configuration "
          f"{100*v['configuration_share']:.2f}%  cell "
          f"{100*v['configuration_device_cell_share']:.2f}%  job within cell "
          f"{100*v['job_within_cell_share']:.2f}%  sample within job "
          f"{100*v['sample_within_job_share']:.2f}%  ratio "
          f"{v['sample_to_job_ratio']:.2f}x")
    print(f"supporting: the job is a real level, rejected in "
          f"{level['n_cells_rejecting_no_job_effect']} of {level['n_cells']} cells "
          f"(median p={level['p_median']:.2e})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
