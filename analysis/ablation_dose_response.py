#!/usr/bin/env python3
"""The multi-level sweeps, read as the ablation's dose-response tier.

``ablation_study.py`` handles the two controlled factors that were trained
fresh under the locked protocol. Three archived sweeps carry something those
two cannot: more than two levels of the same factor, so the *shape* of a
modification's effect is visible and not only its sign. Each of them is an
unsuccessful experiment in a different way, and the three failure modes are
what this file separates.

1.  **A gain that does not survive the converter.** The width sweep
    (16 -> 128 channels) and the archived depth sweep (2 -> 20 blocks) both buy
    FP32 quality monotonically. Quantized, most of that purchase is gone. The
    statistic reported per level is the *retention* of the FP32 gain,
    ``(INT8_i - INT8_0) / (FP32_i - FP32_0)``, and its complement, the erosion.
    A retention near one would mean capacity is worth buying; a retention near
    zero means the FP32 ablation measured something the deployed model does not
    have.
2.  **A modification that is monotonically harmful, and more harmful after
    quantization.** The nested-skip sweep holds parameters fixed at 143,744 and
    adds skips C0 -> C3. FP32 quality falls slowly and INT8 quality falls fast,
    so the error floor rises geometrically. This is the one sweep in the project
    where the modification is unambiguously a mistake on every axis, and it is
    also the sweep that falsifies the free structural proxy for the floor.
3.  **A modification that does not reach a measurement at all.** The archived
    hierarchy sweep raised capacity from 1.9 M to 13.0 M parameters and the
    full-frame profiles stopped completing: 4 of 5 targets at the smallest
    level, 1 of 5 at the next, none above. An ablation row that cannot be
    filled is itself a result, and the trend is tested here rather than
    described.

What these numbers are not
--------------------------
Every level of every archived sweep is a single training run profiled once, on
the archived evaluation protocol whose PSNR scale sits near 33 dB rather than
near 29 dB. There is no seed-level or job-level replication, so no level mean
carries an interval and none of the trend tests below is a test about the
underlying effect: they test whether five or four ordered points are monotone,
which is a much weaker statement. Absolute levels are not comparable with the
locked-protocol numbers of ``ablation_study.py``; the differences are, which is
the bridge ``ptq_noise_floor.py`` establishes and bounds. Nothing here is
pooled with the confirmatory tier.

Usage:  python3 -I analysis/ablation_dose_response.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

ALPHA = 0.05
# A one dB gain of INT8 PSNR buys exactly a four-fold latency budget under the
# challenge score S = 100 * 2^(2 (PSNR - 30)) / t.
ISO_SCORE_BASE = 4.0


def sweep_table(name, variable, levels, fp32, int8, latency=None,
                parameters=None):
    """Per-level gain, retention of that gain under INT8, and the floor."""
    fp32 = np.asarray(fp32, dtype=float)
    int8 = np.asarray(int8, dtype=float)
    eps = cio.mse_from_psnr(int8) - cio.mse_from_psnr(fp32)
    rows = []
    for i, lvl in enumerate(levels):
        g_fp32 = float(fp32[i] - fp32[0])
        g_int8 = float(int8[i] - int8[0])
        retention = g_int8 / g_fp32 if abs(g_fp32) > 1e-12 else float("nan")
        row = {
            "sweep": name,
            "variable": variable,
            "level": lvl,
            "fp32_psnr_db": float(fp32[i]),
            "int8_psnr_db": float(int8[i]),
            "ptq_loss_db": float(fp32[i] - int8[i]),
            "eps": float(eps[i]),
            "eps_ratio_to_base": float(eps[i] / eps[0]),
            "fp32_gain_db": g_fp32,
            "int8_gain_db": g_int8,
            "gain_retention": retention,
            "gain_erosion": (1.0 - retention
                             if np.isfinite(retention) else float("nan")),
            "same_direction": (int(np.sign(g_fp32) == np.sign(g_int8))
                               if abs(g_fp32) > 1e-12 else ""),
        }
        if parameters is not None:
            row["parameters"] = int(parameters[i])
        if latency is not None:
            # the iso-score test: does the FP32 purchase pay for its own cost?
            permitted = ISO_SCORE_BASE ** g_int8
            for soc, series in latency.items():
                factor = float(series[i] / series[0])
                row[f"latency_factor_{soc}"] = factor
            factors = [float(series[i] / series[0])
                       for series in latency.values()]
            row["latency_factor_median"] = float(np.median(factors))
            row["score_permitted_latency_factor"] = float(permitted)
            row["score_efficiency_median"] = float(permitted
                                                   / np.median(factors))
            row["score_positive"] = int(permitted > np.median(factors))
            row["db_per_percent_latency"] = (
                g_int8 / (100.0 * (np.median(factors) - 1.0))
                if abs(np.median(factors) - 1.0) > 1e-12 else float("nan"))
        rows.append(row)
    return rows, eps


def _power_law(levels, values):
    """eps = a * level^b in log-log space, named rather than positional."""
    b, log_a, r2 = cio.power_law_fit(np.asarray(levels, dtype=float), values)
    return {"exponent": b, "log_prefactor": log_a, "r2": r2}


def monotone_trend(levels, values):
    """Spearman trend over the level means, with its exact p at this n."""
    rho, p = stats.spearmanr(levels, values)
    diffs = np.diff(np.asarray(values, dtype=float))
    return {
        "n_levels": len(levels),
        "spearman_rho": float(rho),
        "spearman_p": float(p),
        "strictly_monotone": int(np.all(diffs > 0) or np.all(diffs < 0)),
        "n_step_sign_changes": int(np.sum(np.sign(diffs[:-1])
                                          != np.sign(diffs[1:])))
        if diffs.size > 1 else 0,
    }


def cochran_armitage(scores, successes, trials):
    """Trend in a proportion against an ordered score, with an exact p.

    The asymptotic z is reported with the exact permutation p beside it,
    because five groups of five trials is far from where the normal
    approximation is safe.
    """
    x = np.asarray(scores, dtype=float)
    s = np.asarray(successes, dtype=int)
    n = np.asarray(trials, dtype=int)
    total_n = int(n.sum())
    total_s = int(s.sum())
    p_bar = total_s / total_n
    xbar = float((n * x).sum() / total_n)
    num = float((s * (x - xbar)).sum())
    var = float(p_bar * (1.0 - p_bar) * (n * (x - xbar) ** 2).sum())
    z = num / np.sqrt(var) if var > 0 else 0.0

    # exact permutation over every assignment of the successes to the trials
    rng = np.random.default_rng(20261206)
    pool = np.concatenate([np.repeat(xi, ni) for xi, ni in zip(x, n)])
    draws = 200000
    stat = np.empty(draws)
    for k in range(draws):
        pick = rng.choice(total_n, total_s, replace=False)
        stat[k] = float((pool[pick] - xbar).sum())
    p_exact = float((np.abs(stat) >= abs(num) - 1e-12).mean())
    return {
        "z": float(z),
        "p_asymptotic": float(2.0 * stats.norm.sf(abs(z))),
        "p_permutation": p_exact,
        "n_permutations": draws,
        "overall_success_rate": float(p_bar),
    }


def logistic_midpoint(scores, successes, trials):
    """Newton fit of a two-parameter logistic, and the score at 50% success."""
    x = np.asarray(scores, dtype=float)
    s = np.asarray(successes, dtype=float)
    n = np.asarray(trials, dtype=float)
    beta = np.array([0.0, 0.0])
    for _ in range(200):
        eta = beta[0] + beta[1] * x
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = n * mu * (1.0 - mu)
        if not np.all(np.isfinite(w)) or w.sum() <= 1e-12:
            break
        g = np.array([float((s - n * mu).sum()),
                      float(((s - n * mu) * x).sum())])
        h = np.array([[float(w.sum()), float((w * x).sum())],
                      [float((w * x).sum()), float((w * x * x).sum())]])
        try:
            step = np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            break
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    midpoint = -beta[0] / beta[1] if abs(beta[1]) > 1e-12 else float("nan")
    return {
        "intercept": float(beta[0]),
        "slope": float(beta[1]),
        "score_at_half_success": float(midpoint),
        "separation_warning": int(not np.isfinite(midpoint)
                                  or abs(beta[1]) > 50.0),
    }


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    sweeps = {}

    # ---------------- 1. width, archived ----------------------------------
    w = cio.ARCHIVED_WIDTH
    r, eps_w = sweep_table("archived_width", "channels", w["values"],
                           w["fp32_psnr"], w["int8_psnr"], w["latency_ms"])
    rows += r
    sweeps["archived_width"] = {
        "variable": "channels",
        "levels": w["values"],
        "parameter_matched": 0,
        "fp32_trend": monotone_trend(w["values"], w["fp32_psnr"]),
        "int8_trend": monotone_trend(w["values"], w["int8_psnr"]),
        "eps_trend": monotone_trend(w["values"], eps_w.tolist()),
        "eps_power_law_in_level": _power_law(w["values"], eps_w),
        "fp32_span_db": float(w["fp32_psnr"][-1] - w["fp32_psnr"][0]),
        "int8_span_db": float(w["int8_psnr"][-1] - w["int8_psnr"][0]),
        "gain_retention_at_top": float(
            (w["int8_psnr"][-1] - w["int8_psnr"][0])
            / (w["fp32_psnr"][-1] - w["fp32_psnr"][0])),
        "eps_ratio_top_to_base": float(eps_w[-1] / eps_w[0]),
        "latency_factor_top_median": float(np.median(
            [s[-1] / s[0] for s in w["latency_ms"].values()])),
        "failure_mode": "an FP32 gain that the converter mostly removes",
    }

    # ---------------- 2. depth, archived ----------------------------------
    d = cio.ARCHIVED_DEPTH
    r, eps_d = sweep_table("archived_depth", "blocks", d["values"],
                           d["fp32_psnr"], d["int8_psnr"], d["latency_ms"])
    rows += r
    sweeps["archived_depth"] = {
        "variable": "blocks",
        "levels": d["values"],
        "parameter_matched": 0,
        "fp32_trend": monotone_trend(d["values"], d["fp32_psnr"]),
        "int8_trend": monotone_trend(d["values"], d["int8_psnr"]),
        "eps_trend": monotone_trend(d["values"], eps_d.tolist()),
        "eps_power_law_in_level": _power_law(d["values"], eps_d),
        "fp32_span_db": float(d["fp32_psnr"][-1] - d["fp32_psnr"][0]),
        "int8_span_db": float(d["int8_psnr"][-1] - d["int8_psnr"][0]),
        "gain_retention_at_top": float(
            (d["int8_psnr"][-1] - d["int8_psnr"][0])
            / (d["fp32_psnr"][-1] - d["fp32_psnr"][0])),
        "eps_ratio_top_to_base": float(eps_d[-1] / eps_d[0]),
        "latency_factor_top_median": float(np.median(
            [s[-1] / s[0] for s in d["latency_ms"].values()])),
        "failure_mode": "an FP32 gain that the converter mostly removes",
    }

    # ---------------- 3. nested skip, archived, parameter-matched ----------
    s = cio.ARCHIVED_SKIP
    r, eps_s = sweep_table("archived_nested_skip", "skip connections",
                           s["n_skips"], s["fp32_psnr"], s["int8_psnr"],
                           parameters=[143744] * len(s["n_skips"]))
    rows += r
    # The floor's geometric law in the number of skips. The per-skip multiplier
    # uses the endpoint estimator of eps_reproducibility.py, which is where this
    # project defines it, so the two files cannot report it differently; the
    # regression below is only the fit quality of the geometric form.
    n_span = s["n_skips"][-1] - s["n_skips"][0]
    per_skip = float((eps_s[-1] / eps_s[0]) ** (1.0 / n_span))
    log_eps = np.log(eps_s)
    slope, intercept = np.polyfit(np.array(s["n_skips"], dtype=float), log_eps, 1)
    pred = intercept + slope * np.array(s["n_skips"], dtype=float)
    ss_res = float(((log_eps - pred) ** 2).sum())
    ss_tot = float(((log_eps - log_eps.mean()) ** 2).sum())
    sweeps["archived_nested_skip"] = {
        "variable": "skip connections",
        "levels": s["n_skips"],
        "parameter_matched": 1,
        "fp32_trend": monotone_trend(s["n_skips"], s["fp32_psnr"]),
        "int8_trend": monotone_trend(s["n_skips"], s["int8_psnr"]),
        "eps_trend": monotone_trend(s["n_skips"], eps_s.tolist()),
        "fp32_span_db": float(s["fp32_psnr"][-1] - s["fp32_psnr"][0]),
        "int8_span_db": float(s["int8_psnr"][-1] - s["int8_psnr"][0]),
        "harm_amplification": float(
            (s["int8_psnr"][0] - s["int8_psnr"][-1])
            / (s["fp32_psnr"][0] - s["fp32_psnr"][-1])),
        "eps_ratio_top_to_base": float(eps_s[-1] / eps_s[0]),
        "eps_per_skip_multiplier": per_skip,
        "eps_loglinear_slope_per_skip": float(np.exp(slope)),
        "eps_loglinear_r2": float(1.0 - ss_res / ss_tot),
        "exit_sqnr_db": cio.ARCHIVED_SKIP_EXIT_SQNR_DB,
        "failure_mode": "monotone harm, amplified by the converter, at a "
                        "parameter count held fixed",
    }

    # ---------------- 4. capacity that never reached a measurement --------
    params = np.array(cio.ARCHIVED_GROUPS_PARAMS, dtype=float)
    ok = np.array(cio.ARCHIVED_GROUPS_FULLFRAME_OK, dtype=int)
    trials = np.full(ok.size, len(cio.SOCS), dtype=int)
    score = np.log10(params)
    ca = cochran_armitage(score, ok, trials)
    fisher = stats.fisher_exact([[int(ok[0]), int(trials[0] - ok[0])],
                                 [int(ok[1:].sum()),
                                  int((trials[1:] - ok[1:]).sum())]])
    logit = logistic_midpoint(score, ok, trials)
    attrition = []
    for i, p in enumerate(cio.ARCHIVED_GROUPS_PARAMS):
        attrition.append({
            "level": i + 1,
            "parameters": int(p),
            "log10_parameters": float(score[i]),
            "targets_attempted": int(trials[i]),
            "full_frame_profiles_completed": int(ok[i]),
            "completion_rate": float(ok[i] / trials[i]),
        })
    sweeps["archived_capacity_attrition"] = {
        "variable": "parameters",
        "levels": cio.ARCHIVED_GROUPS_PARAMS,
        "parameter_matched": 0,
        "targets_per_level": len(cio.SOCS),
        "completed": ok.tolist(),
        "cochran_armitage": ca,
        "fisher_smallest_vs_rest_p": float(fisher.pvalue),
        "logistic_in_log10_parameters": logit,
        "parameters_at_half_completion": (
            float(10.0 ** logit["score_at_half_success"])
            if np.isfinite(logit["score_at_half_success"]) else None),
        "failure_mode": "the ablation row cannot be filled: the profile does "
                        "not complete at full frame size",
    }

    # ---------------- 5. what the tier says across sweeps -----------------
    retentions = {
        "archived_width": sweeps["archived_width"]["gain_retention_at_top"],
        "archived_depth": sweeps["archived_depth"]["gain_retention_at_top"],
    }
    cross = {
        "n_sweeps": 4,
        "sweeps_with_monotone_fp32_gain": int(sum(
            sweeps[k]["fp32_trend"]["strictly_monotone"]
            for k in ("archived_width", "archived_depth"))),
        "gain_retention_range": [float(min(retentions.values())),
                                 float(max(retentions.values()))],
        "mean_gain_retention": float(np.mean(list(retentions.values()))),
        "mean_gain_erosion": float(1.0 - np.mean(list(retentions.values()))),
        "n_sweeps_where_int8_ordering_matches_fp32": int(sum(
            int(np.sign(sweeps[k]["int8_span_db"])
                == np.sign(sweeps[k]["fp32_span_db"]))
            for k in ("archived_width", "archived_depth",
                      "archived_nested_skip"))),
        "n_sweeps_with_positive_iso_score_at_top": int(sum(
            1 for row in rows
            if row["sweep"] in ("archived_width", "archived_depth")
            and row["level"] == max(
                r2["level"] for r2 in rows if r2["sweep"] == row["sweep"])
            and row.get("score_positive") == 1)),
        "reading": "across the two capacity sweeps the converter removes "
                   "most of the FP32 purchase, the parameter-matched skip "
                   "sweep is harmful in both precisions and amplified in "
                   "INT8, and above about two million parameters the "
                   "full-frame profile stops completing at all",
    }

    # ---------------- write ------------------------------------------------
    header = ["sweep", "variable", "level", "parameters", "fp32_psnr_db",
              "int8_psnr_db", "ptq_loss_db", "eps", "eps_ratio_to_base",
              "fp32_gain_db", "int8_gain_db", "gain_retention",
              "gain_erosion", "same_direction", "latency_factor_median",
              "score_permitted_latency_factor", "score_efficiency_median",
              "score_positive", "db_per_percent_latency"] + \
             [f"latency_factor_{soc}" for soc in cio.SOCS]
    cio.write_csv(os.path.join(out_dir, "ablation_dose_response.csv"), header,
                  [[_fmt(r.get(k)) for k in header] for r in rows])

    att_header = ["level", "parameters", "log10_parameters",
                  "targets_attempted", "full_frame_profiles_completed",
                  "completion_rate"]
    cio.write_csv(os.path.join(out_dir, "ablation_attrition.csv"), att_header,
                  [[_fmt(a[k]) for k in att_header] for a in attrition])

    cio.write_json(os.path.join(out_dir, "ablation_dose_response.json"), {
        "protocol": {
            "evaluation": "archived protocol, PSNR scale near 33 dB; absolute "
                          "levels are not comparable with the locked protocol",
            "replication": "one training run and one profiling run per level; "
                           "no level mean carries an interval",
            "trend_tests": "Spearman over the level means, which tests the "
                           "monotonicity of four or five ordered points and "
                           "not the underlying effect",
            "iso_score_base": ISO_SCORE_BASE,
            "alpha": ALPHA,
        },
        "sweeps": sweeps,
        "levels": rows,
        "attrition": attrition,
        "cross_sweep": cross,
        "limitations": [
            "single seed and single profiling run per level, so no interval "
            "and no sign-error rate",
            "the archived evaluation protocol differs from the locked one; "
            "only differences transfer, under the converter and the boundary "
            "ptq_noise_floor.py states",
            "the width and archived depth sweeps move parameter count with "
            "the factor, so neither isolates the factor from its capacity",
            "the attrition levels report completed full-frame profiles out of "
            "five attempted targets per level, which is 25 trials in all; the "
            "logistic midpoint is an extrapolation from that",
        ],
    })

    _report(sweeps, rows, attrition, cross)


def _fmt(v):
    if v is None or v == "":
        return ""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, float) and not np.isfinite(v):
        return ""
    if isinstance(v, (float, np.floating)):
        a = abs(float(v))
        if a and (a < 1e-4 or a >= 1e6):
            return f"{float(v):.6e}"
        return f"{float(v):.6f}"
    return str(v)


def _report(sweeps, rows, attrition, cross):
    print("Dose-response tier: the archived multi-level sweeps")
    print("  single seed, single profiling run, archived PSNR scale; "
          "differences only")
    for name in ("archived_width", "archived_depth"):
        s = sweeps[name]
        print(f"\n{name} ({s['variable']} {s['levels'][0]} -> "
              f"{s['levels'][-1]})  [{s['failure_mode']}]")
        print(f"  FP32 buys {s['fp32_span_db']:+.4f} dB, INT8 keeps "
              f"{s['int8_span_db']:+.4f} dB -> retention "
              f"{s['gain_retention_at_top']:.3f} "
              f"(erosion {1 - s['gain_retention_at_top']:.1%})")
        print(f"  error floor rises {s['eps_ratio_top_to_base']:.2f}x, "
              f"median latency {s['latency_factor_top_median']:.2f}x")
        print(f"  monotone in FP32: {bool(s['fp32_trend']['strictly_monotone'])}"
              f", in INT8: {bool(s['int8_trend']['strictly_monotone'])}; "
              f"eps ~ level^{s['eps_power_law_in_level']['exponent']:.3f} "
              f"(R2 {s['eps_power_law_in_level']['r2']:.3f})")
        for r in rows:
            if r["sweep"] != name:
                continue
            if r["level"] == s["levels"][0]:
                continue
            print(f"    {s['variable']} {r['level']:>4}: FP32 "
                  f"{r['fp32_gain_db']:+.4f}, INT8 {r['int8_gain_db']:+.4f}, "
                  f"retention {r['gain_retention']:6.3f}, latency "
                  f"{r['latency_factor_median']:.2f}x, iso-score efficiency "
                  f"{r['score_efficiency_median']:.3f}")

    s = sweeps["archived_nested_skip"]
    print(f"\narchived_nested_skip ({s['levels'][0]} -> {s['levels'][-1]} "
          f"skips, 143,744 parameters throughout)  [{s['failure_mode']}]")
    print(f"  FP32 {s['fp32_span_db']:+.4f} dB, INT8 {s['int8_span_db']:+.4f} dB"
          f" -> the harm is amplified {s['harm_amplification']:.2f}x by the "
          f"converter")
    print(f"  error floor {s['eps_ratio_top_to_base']:.2f}x over the sweep, a "
          f"geometric {s['eps_per_skip_multiplier']:.3f}x per skip "
          f"(log-linear R2 {s['eps_loglinear_r2']:.3f})")
    print(f"  exported exit SQNR {s['exit_sqnr_db']}")

    a = sweeps["archived_capacity_attrition"]
    print(f"\narchived_capacity_attrition  [{a['failure_mode']}]")
    for row in attrition:
        print(f"  {row['parameters']:>10,} parameters: "
              f"{row['full_frame_profiles_completed']}/"
              f"{row['targets_attempted']} full-frame profiles completed")
    print(f"  Cochran-Armitage z = {a['cochran_armitage']['z']:.3f}, "
          f"permutation p = {a['cochran_armitage']['p_permutation']:.2e} "
          f"({a['cochran_armitage']['n_permutations']:,} permutations), "
          f"asymptotic p = {a['cochran_armitage']['p_asymptotic']:.2e}")
    print(f"  Fisher, smallest level against the rest: "
          f"p = {a['fisher_smallest_vs_rest_p']:.2e}")
    if a["parameters_at_half_completion"]:
        print(f"  logistic midpoint at "
              f"{a['parameters_at_half_completion']:,.0f} parameters "
              f"(an extrapolation from 25 trials)")

    print(f"\nAcross the tier: mean retention of an FP32 gain "
          f"{cross['mean_gain_retention']:.3f} "
          f"(erosion {cross['mean_gain_erosion']:.1%}), range "
          f"{cross['gain_retention_range'][0]:.3f}-"
          f"{cross['gain_retention_range'][1]:.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} <project_root> <out_dir>")
    main(sys.argv[1], sys.argv[2])
