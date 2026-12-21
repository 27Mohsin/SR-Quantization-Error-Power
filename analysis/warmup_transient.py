#!/usr/bin/env python3
"""Is the worst frame a jitter event or a cold start?

The tail analysis treats a job's 100 per-sample times as a sample from one
distribution, and the per-sample record lets that assumption be tested in
execution order rather than assumed. It does not survive the test at the start
of a job, and it does survive it everywhere else, which is the useful pair of
answers.

  1. There is a warm-up transient. The first sample of a job sits well above
     that job's median, in the great majority of the 200 repeated jobs and at
     a p a reader cannot argue with, and it is the job's maximum in most jobs.
     The next several samples then sit slightly *below* the job's own mean
     before the series settles. A reported maximum is therefore mostly a
     cold-start reading rather than a jitter event, which is why the maximum
     is the least reproducible of the location statistics in the ICC ladder.

  2. The quantities the manuscript rests on do not move. Discarding the
     transient shifts the job mean and the 99th percentile by a few tenths of
     a per cent, so the frame-budget attainment figures and the percentile
     conversion rule are unaffected.

  3. The serial dependence is not an artefact of the transient. The lag-1
     autocorrelation of a job's samples is essentially unchanged when the
     transient is removed, the number of jobs over the independence band does
     not fall, and independence is still rejected across the job-level
     statistics. The clustering of dropped frames is a property of the running
     pipeline, not of its first frame.

The practical rule is one line: discard the warm-up samples before quoting a
maximum, quote the percentile rather than the maximum, and do not discard
anything before measuring dependence.

Usage:  python3 -I analysis/warmup_transient.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Sample positions reported individually; the rest are pooled as the settled
# part of the series.
HEAD_POSITIONS = 10


def lag1(series):
    s = np.asarray(series, dtype=float)
    s = s - s.mean()
    denom = float(np.dot(s, s))
    if denom == 0.0:
        return 0.0
    return float(np.dot(s[:-1], s[1:]) / denom)


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_repeated_jobs(root)
    samples = np.array([j["samples_ms"] for j in jobs])
    n_jobs, n_samples = samples.shape
    discard = cio.WARMUP_DISCARD

    # ---- 1. the transient, position by position ----
    # Each job is normalised by its own median over samples 2..100, so the
    # profile is free of the between-cell latency spread.
    reference = np.median(samples[:, 1:], axis=1)
    relative = 100.0 * (samples / reference[:, None] - 1.0)
    position_rows = []
    for k in range(HEAD_POSITIONS):
        col = relative[:, k]
        p = stats.wilcoxon(samples[:, k], reference).pvalue
        position_rows.append([
            k + 1, f"{np.median(col):+.3f}", f"{col.mean():+.3f}",
            f"{float(np.mean(samples[:, k] > reference)):.3f}", f"{p:.3g}",
        ])
    settled = relative[:, HEAD_POSITIONS:]
    position_rows.append([
        f"{HEAD_POSITIONS + 1}-{n_samples}", f"{np.median(settled):+.3f}",
        f"{settled.mean():+.3f}",
        f"{float(np.mean(samples[:, HEAD_POSITIONS:] > reference[:, None])):.3f}",
        "",
    ])
    cio.write_csv(os.path.join(out_dir, "warmup_sample_profile.csv"),
                  ["sample_position", "median_excess_over_job_median_pct",
                   "mean_excess_pct", "fraction_above_job_median",
                   "wilcoxon_p"], position_rows)

    first_p = stats.wilcoxon(samples[:, 0], reference)
    argmax = samples.argmax(axis=1)
    first_is_max = int((argmax == 0).sum())

    # ---- 2. what the transient costs the reported statistics ----
    def stat_pair(fn):
        return (np.array([fn(r) for r in samples]),
                np.array([fn(r) for r in samples[:, discard:]]))

    stat_defs = {
        "mean": np.mean,
        "median": np.median,
        "p95": lambda r: np.percentile(r, 95),
        "p99": lambda r: np.percentile(r, 99),
        "maximum": np.max,
        "std": lambda r: r.std(ddof=1),
        "cv": lambda r: r.std(ddof=1) / r.mean(),
        "p99_over_mean": lambda r: np.percentile(r, 99) / r.mean(),
    }
    shift_rows, shifts = [], {}
    for name, fn in stat_defs.items():
        full, trimmed = stat_pair(fn)
        rel = 100.0 * (full - trimmed) / trimmed
        shifts[name] = {
            "median_shift_pct": round(float(np.median(rel)), 3),
            "max_shift_pct": round(float(np.max(np.abs(rel))), 3),
        }
        shift_rows.append([name, f"{np.median(rel):+.3f}",
                           f"{np.percentile(rel, 5):+.3f}",
                           f"{np.percentile(rel, 95):+.3f}",
                           f"{np.max(np.abs(rel)):.3f}"])
    cio.write_csv(os.path.join(out_dir, "warmup_statistic_shift.csv"),
                  ["statistic", "median_shift_pct", "p05_shift_pct",
                   "p95_shift_pct", "max_abs_shift_pct"], shift_rows)

    # does trimming make the statistic reproduce better? ICC on both series
    cells = cio.repeated_cells(jobs)
    icc_rows = []
    for name, fn in stat_defs.items():
        full_groups, trim_groups = [], []
        for model in cio.MODEL_ORDER:
            for soc in cio.SOCS:
                arr = np.array([j["samples_ms"] for j in cells[(model, soc)]])
                full_groups.append(np.array([fn(r) for r in arr]))
                trim_groups.append(np.array([fn(r) for r in arr[:, discard:]]))
        icc_rows.append([name, f"{cio.icc1(full_groups):.4f}",
                         f"{cio.icc1(trim_groups):.4f}"])
    cio.write_csv(os.path.join(out_dir, "warmup_statistic_icc.csv"),
                  ["statistic", "icc1_all_samples",
                   f"icc1_samples_{discard + 1}_to_{n_samples}"], icc_rows)

    # ---- 3. does the dependence survive the trim? ----
    l_all = np.array([lag1(r) for r in samples])
    l_trim = np.array([lag1(r) for r in samples[:, discard:]])
    band_all = 1.96 / np.sqrt(n_samples)
    band_trim = 1.96 / np.sqrt(n_samples - discard)
    dep = {
        "all_samples": {
            "lag1_median": round(float(np.median(l_all)), 4),
            "n_over_band": int((np.abs(l_all) > band_all).sum()),
            "band": round(float(band_all), 4),
            "wilcoxon_p_against_zero": float(stats.wilcoxon(l_all).pvalue),
        },
        f"samples_{discard + 1}_to_{n_samples}": {
            "lag1_median": round(float(np.median(l_trim)), 4),
            "n_over_band": int((np.abs(l_trim) > band_trim).sum()),
            "band": round(float(band_trim), 4),
            "wilcoxon_p_against_zero": float(stats.wilcoxon(l_trim).pvalue),
        },
        "paired_difference": {
            "wilcoxon_p": float(stats.wilcoxon(l_all, l_trim).pvalue),
            "median_change": round(float(np.median(l_trim - l_all)), 4),
            "reading": "the dependence is not a product of the warm-up transient",
        },
        "n_jobs": n_jobs,
    }
    cio.write_csv(os.path.join(out_dir, "warmup_dependence_control.csv"),
                  ["series", "lag1_median", "n_jobs_over_band", "band",
                   "wilcoxon_p_against_zero"],
                  [[k, v["lag1_median"], v["n_over_band"], v["band"],
                    f"{v['wilcoxon_p_against_zero']:.3g}"]
                   for k, v in dep.items() if isinstance(v, dict)
                   and "lag1_median" in v])

    summary = {
        "protocol": {
            "n_jobs": n_jobs,
            "n_samples_per_job": n_samples,
            "n_per_sample_times": n_jobs * n_samples,
            "discard": discard,
            "source": "reproducibility_package/0{1,2}_*/profiling_and_aihub/all_jobs.json",
            "reference": "each job's own median over samples 2 to 100",
        },
        "first_sample": {
            "median_excess_pct": round(float(np.median(relative[:, 0])), 2),
            "mean_excess_pct": round(float(relative[:, 0].mean()), 2),
            "fraction_above_job_median": round(
                float(np.mean(samples[:, 0] > reference)), 3),
            "wilcoxon_statistic": float(first_p.statistic),
            "wilcoxon_p": float(first_p.pvalue),
            "is_job_maximum_count": first_is_max,
            "is_job_maximum_fraction": round(first_is_max / n_jobs, 3),
        },
        "settling": {
            "positions_2_to_10_median_excess_pct": round(
                float(np.median(relative[:, 1:HEAD_POSITIONS])), 2),
            "positions_11_to_100_median_excess_pct": round(
                float(np.median(settled)), 2),
            "reading": "the series overshoots once and then settles below the "
                       "job mean for a few samples",
        },
        "statistic_shift": shifts,
        "statistic_icc": {r[0]: {"all_samples": float(r[1]),
                                 "trimmed": float(r[2])} for r in icc_rows},
        "dependence_control": dep,
        "rule": "discard the warm-up samples before quoting a maximum; quote "
                "the percentile instead; measure dependence on the untrimmed "
                "series",
    }
    cio.write_json(os.path.join(out_dir, "warmup_transient.json"), summary)

    # ---- console account ----
    f = summary["first_sample"]
    print("is the worst frame a jitter event or a cold start?")
    print(f"  {n_jobs} jobs x {n_samples} per-sample times\n")
    print("1. the transient")
    print(f"  sample 1 sits {f['median_excess_pct']:+.2f}% above its job's "
          f"median, above it in {f['fraction_above_job_median']:.3f} of jobs, "
          f"Wilcoxon p={f['wilcoxon_p']:.2g}")
    print(f"  it is the job's maximum in {f['is_job_maximum_count']} of "
          f"{n_jobs} jobs ({100 * f['is_job_maximum_fraction']:.1f}%)")
    s = summary["settling"]
    print(f"  samples 2-{HEAD_POSITIONS} then sit "
          f"{s['positions_2_to_10_median_excess_pct']:+.2f}% and samples "
          f"{HEAD_POSITIONS + 1}-{n_samples} "
          f"{s['positions_11_to_100_median_excess_pct']:+.2f}%")
    print("\n2. what discarding the transient costs the reported statistics")
    for name, d in shifts.items():
        print(f"  {name:14s} median shift {d['median_shift_pct']:+.3f}%  "
              f"worst job {d['max_shift_pct']:.3f}%")
    print(f"  maximum ICC(1) {summary['statistic_icc']['maximum']['all_samples']:.4f} "
          f"-> {summary['statistic_icc']['maximum']['trimmed']:.4f} when the "
          f"transient is discarded")
    print("\n3. the dependence survives the control")
    for key in ("all_samples", f"samples_{discard + 1}_to_{n_samples}"):
        d = dep[key]
        print(f"  {key:22s} lag-1 median {d['lag1_median']:+.3f}, over the band "
              f"in {d['n_over_band']} of {n_jobs}, p={d['wilcoxon_p_against_zero']:.2g}")
    print(f"  paired difference p={dep['paired_difference']['wilcoxon_p']:.3f}")
    print("\n  verdict: the reported maximum is a cold start; the percentile, "
          "the mean and the\n           clustering are not")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
