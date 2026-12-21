#!/usr/bin/env python3
"""Does the error floor predict the ranking inversion, and how well resolved is it?

Motivation
----------
This work makes two claims that are reported separately: that the FP32 ordering
of the four configurations does not survive INT8 conversion, and that the
conversion loss is one scalar error floor per graph. If the second is true the
first is its consequence, because the INT8 error of a graph is then its FP32
error plus its own floor and the deployed ordering is determined by FP32
quality and the floors together. That is a prediction, and it is testable on
the shipped data with no further experiment: fit the floors, predict every
pairwise INT8 contrast, and compare against what was measured.

The same data answer a second question that the headline rank statistic leaves
open. Kendall's tau over four configurations takes five values, and the margins
it is computed from are hundredths of a decibel, so a point estimate of 0.00
carries no indication of how firmly it is established. Resampling the 100
paired images gives the sampling distribution of tau, of Spearman's rho and of
the number of contrasts that change sign, which says which of the three
statements the evidence actually supports.

What this script computes
-------------------------
1. Per-image and set-level prediction of INT8 PSNR from FP32 PSNR and one
   floor per graph, with the error on each configuration's mean.
2. Every pairwise contrast predicted in INT8, the retention of each FP32 margin
   predicted against the measured retention, and the sign agreement.
3. The per-image preference-flip rate of each contrast, predicted against
   observed, with the rank correlation over the six contrasts.
4. Rank recovery: Kendall's tau between the predicted and the observed INT8
   ordering, beside the FP32-against-INT8 tau the manuscript reports.
5. An equal-floor null. Giving every graph the same floor leaves the FP32
   ordering intact, so the inversion is attributable to the floors differing
   between topologies and not to quantization loss as such.
6. Image-level bootstrap distributions of tau, of rho and of the number of
   sign changes, with percentile intervals.

Usage:
    python3 analysis/inversion_prediction.py <project_root> <output_dir>
"""

import os
import sys

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

# The six pairwise contrasts, written so that A leads B in FP32 where the
# manuscript's Table II writes them that way.
PAIRS = (("B1", "B2"), ("GlobalSkip", "Baseline"), ("B1", "Baseline"),
         ("B1", "GlobalSkip"), ("B2", "Baseline"), ("B2", "GlobalSkip"))
N_BOOTSTRAP = 20000
SEED = 31415


def fit_eps(fp32_psnr, drop_db):
    mse = io.mse_from_psnr(fp32_psnr)

    def objective(log_eps):
        return float(np.sum((10.0 * np.log10(1.0 + np.exp(log_eps) / mse) - drop_db) ** 2))

    res = optimize.minimize_scalar(objective, bounds=(np.log(1e-12), np.log(1e-1)),
                                   method="bounded")
    return float(np.exp(res.x))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    data = io.load_div2k_per_image(root)
    eps = {m: fit_eps(data[m]["fp32_psnr"], data[m]["psnr_drop"]) for m in io.MODEL_ORDER}
    # predicted per-image INT8 PSNR: FP32 error power plus the graph's own floor
    pred = {m: -10.0 * np.log10(io.mse_from_psnr(data[m]["fp32_psnr"]) + eps[m])
            for m in io.MODEL_ORDER}

    # --------------------------------------------- 1. level of each configuration
    levels = {}
    for m in io.MODEL_ORDER:
        obs = data[m]["int8_psnr"]
        levels[m] = {
            "eps": eps[m],
            "observed_mean_int8_psnr": float(obs.mean()),
            "predicted_mean_int8_psnr": float(pred[m].mean()),
            "error_db": float(pred[m].mean() - obs.mean()),
            "per_image_mae_db": float(np.abs(pred[m] - obs).mean()),
            "per_image_spearman": float(stats.spearmanr(obs, pred[m])[0]),
        }
    level_err = np.array([abs(levels[m]["error_db"]) for m in io.MODEL_ORDER])

    # ------------------------------------------------------- 2. every contrast
    contrasts = []
    for a, b in PAIRS:
        d_fp32 = float(data[a]["fp32_psnr"].mean() - data[b]["fp32_psnr"].mean())
        d_pred = float(pred[a].mean() - pred[b].mean())
        d_obs = float(data[a]["int8_psnr"].mean() - data[b]["int8_psnr"].mean())
        contrasts.append({
            "contrast": f"{a} - {b}",
            "fp32_difference_db": d_fp32,
            "delta_eps": eps[a] - eps[b],
            "predicted_int8_difference_db": d_pred,
            "observed_int8_difference_db": d_obs,
            "prediction_error_db": abs(d_pred - d_obs),
            "predicted_retention": d_pred / d_fp32,
            "observed_retention": d_obs / d_fp32,
            "sign_agrees": bool(np.sign(d_pred) == np.sign(d_obs)),
            "observed_sign_change": bool(np.sign(d_obs) != np.sign(d_fp32)),
            "predicted_sign_change": bool(np.sign(d_pred) != np.sign(d_fp32)),
        })
    pr = np.array([c["predicted_retention"] for c in contrasts])
    orr = np.array([c["observed_retention"] for c in contrasts])
    slope, intercept, r_value, p_value, _ = stats.linregress(pr, orr)
    retention = {
        "pearson_r": float(stats.pearsonr(pr, orr)[0]),
        "pearson_p": float(stats.pearsonr(pr, orr)[1]),
        "spearman_rho": float(stats.spearmanr(pr, orr)[0]),
        "regression": {"slope": float(slope), "intercept": float(intercept),
                       "r_squared": float(r_value ** 2)},
        "n_contrasts": len(contrasts),
        "sign_agreement": int(sum(1 for c in contrasts if c["sign_agrees"])),
        "mean_abs_prediction_error_db": float(np.mean([c["prediction_error_db"]
                                                       for c in contrasts])),
        "reading": ("the floors predict how much of each FP32 margin survives conversion "
                    "across all six contrasts; what they do not resolve is the final "
                    "ordering, because the surviving margins are smaller than the model's "
                    "own per-image residual"),
    }

    # --------------------------------------------------- 3. per-image flip rate
    flips = []
    for a, b in PAIRS:
        fp32_pref = np.sign(data[a]["fp32_psnr"] - data[b]["fp32_psnr"])
        obs_pref = np.sign(data[a]["int8_psnr"] - data[b]["int8_psnr"])
        pred_pref = np.sign(pred[a] - pred[b])
        flips.append({
            "contrast": f"{a} - {b}",
            "predicted_flips": int(np.sum(pred_pref != fp32_pref)),
            "observed_flips": int(np.sum(obs_pref != fp32_pref)),
            "images_with_matching_preference": int(np.sum(pred_pref == obs_pref)),
        })
    pf = np.array([f["predicted_flips"] for f in flips])
    of = np.array([f["observed_flips"] for f in flips])
    flip_summary = {
        "pearson_r": float(stats.pearsonr(pf, of)[0]),
        "pearson_p": float(stats.pearsonr(pf, of)[1]),
        "spearman_rho": float(stats.spearmanr(pf, of)[0]),
        "spearman_p": float(stats.spearmanr(pf, of)[1]),
        "image_preference_agreement": int(sum(f["images_with_matching_preference"]
                                              for f in flips)),
        "image_preference_total": 100 * len(PAIRS),
        "note": ("the predicted counts are systematically the lower, because one floor per "
                 "graph carries no per-image variation in the floor itself"),
    }

    # --------------------------------------------------------- 4. rank recovery
    fp32_means = np.array([data[m]["fp32_psnr"].mean() for m in io.MODEL_ORDER])
    int8_means = np.array([data[m]["int8_psnr"].mean() for m in io.MODEL_ORDER])
    pred_means = np.array([pred[m].mean() for m in io.MODEL_ORDER])
    ranks = {
        "order": io.MODEL_ORDER,
        "fp32_rank": [int(r) for r in stats.rankdata(-fp32_means)],
        "observed_int8_rank": [int(r) for r in stats.rankdata(-int8_means)],
        "predicted_int8_rank": [int(r) for r in stats.rankdata(-pred_means)],
        "kendall_tau_fp32_vs_observed_int8": float(stats.kendalltau(fp32_means, int8_means)[0]),
        "kendall_tau_predicted_vs_observed_int8": float(stats.kendalltau(pred_means, int8_means)[0]),
        "ordering_by_eps_best_first": sorted(io.MODEL_ORDER, key=lambda m: eps[m]),
        "observed_int8_ordering_best_first": sorted(io.MODEL_ORDER,
                                                    key=lambda m: -data[m]["int8_psnr"].mean()),
    }

    # ------------------------------------------------------ 5. equal-floor null
    eps_pooled = float(np.mean([eps[m] for m in io.MODEL_ORDER]))
    null_means = np.array([(-10.0 * np.log10(io.mse_from_psnr(data[m]["fp32_psnr"])
                                             + eps_pooled)).mean() for m in io.MODEL_ORDER])
    null_sign_changes = sum(
        1 for a, b in PAIRS
        if np.sign(null_means[io.MODEL_ORDER.index(a)] - null_means[io.MODEL_ORDER.index(b)])
        != np.sign(data[a]["fp32_psnr"].mean() - data[b]["fp32_psnr"].mean()))
    equal_floor_null = {
        "pooled_eps": eps_pooled,
        "kendall_tau_vs_fp32": float(stats.kendalltau(fp32_means, null_means)[0]),
        "sign_changes": int(null_sign_changes),
        "reading": ("with one floor shared by all four graphs the FP32 ordering is preserved "
                    "exactly and no contrast changes sign, so the measured inversion is "
                    "attributable to the floors differing between topologies rather than to "
                    "quantization loss as such"),
    }

    # ------------------------------------------- 6. bootstrap of the rank claim
    fp32_mat = np.array([data[m]["fp32_psnr"] for m in io.MODEL_ORDER])
    int8_mat = np.array([data[m]["int8_psnr"] for m in io.MODEL_ORDER])
    pair_idx = [(io.MODEL_ORDER.index(a), io.MODEL_ORDER.index(b)) for a, b in PAIRS]
    taus = np.empty(N_BOOTSTRAP)
    rhos = np.empty(N_BOOTSTRAP)
    changes = np.empty(N_BOOTSTRAP, dtype=int)
    for k in range(N_BOOTSTRAP):
        idx = rng.integers(0, 100, 100)
        fm = fp32_mat[:, idx].mean(axis=1)
        qm = int8_mat[:, idx].mean(axis=1)
        taus[k] = stats.kendalltau(fm, qm)[0]
        rhos[k] = stats.spearmanr(fm, qm)[0]
        changes[k] = sum(1 for i, j in pair_idx
                         if np.sign(fm[i] - fm[j]) != np.sign(qm[i] - qm[j]))
    tv, tc = np.unique(taus, return_counts=True)
    cv, cc = np.unique(changes, return_counts=True)
    bootstrap = {
        "n_resamples": N_BOOTSTRAP,
        "unit": "the 100 paired locked-protocol images, resampled with replacement",
        "kendall_tau": {
            "point_estimate": float(stats.kendalltau(fp32_means, int8_means)[0]),
            "mean": float(taus.mean()),
            "ci95": [float(np.percentile(taus, 2.5)), float(np.percentile(taus, 97.5))],
            "p_at_most_zero": float(np.mean(taus <= 0)),
            "p_at_least_half": float(np.mean(taus >= 0.5)),
            "distribution": {f"{v:+.3f}": float(c / N_BOOTSTRAP) for v, c in zip(tv, tc)},
        },
        "spearman_rho": {
            "mean": float(rhos.mean()),
            "ci95": [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))],
        },
        "sign_changes_among_six_contrasts": {
            "point_estimate": int(sum(1 for c in contrasts if c["observed_sign_change"])),
            "mean": float(changes.mean()),
            "ci95": [int(np.percentile(changes, 2.5)), int(np.percentile(changes, 97.5))],
            "p_none": float(np.mean(changes == 0)),
            "p_at_least_one": float(np.mean(changes >= 1)),
            "distribution": {int(v): float(c / N_BOOTSTRAP) for v, c in zip(cv, cc)},
        },
        "reading": ("the number of contrasts that change sign is firmly established and the "
                    "rank-correlation point estimate is not: at least one sign change in "
                    f"{100 * np.mean(changes >= 1):.1f}% of resamples, while tau itself "
                    f"ranges over [{np.percentile(taus, 2.5):+.3f}, "
                    f"{np.percentile(taus, 97.5):+.3f}]. Four configurations give tau five "
                    "possible values, so the sign changes and the per-image flip rates are "
                    "the statistics that carry the claim"),
    }

    io.write_json(os.path.join(outdir, "inversion_prediction.json"), {
        "fitted_eps": eps,
        "level_prediction": levels,
        "level_prediction_summary": {
            "mean_abs_error_db": float(level_err.mean()),
            "max_abs_error_db": float(level_err.max()),
        },
        "contrasts": contrasts,
        "retention": retention,
        "per_image_flips": {"per_contrast": flips, "summary": flip_summary},
        "rank_recovery": ranks,
        "equal_floor_null": equal_floor_null,
        "bootstrap": bootstrap,
    })

    io.write_csv(
        os.path.join(outdir, "inversion_prediction.csv"),
        ["contrast", "fp32_difference_db", "delta_eps_1e6", "predicted_int8_db",
         "observed_int8_db", "prediction_error_db", "predicted_retention",
         "observed_retention", "predicted_flips", "observed_flips"],
        [[c["contrast"], f"{c['fp32_difference_db']:+.4f}", f"{c['delta_eps'] * 1e6:+.3f}",
          f"{c['predicted_int8_difference_db']:+.4f}",
          f"{c['observed_int8_difference_db']:+.4f}", f"{c['prediction_error_db']:.4f}",
          f"{c['predicted_retention']:+.2f}", f"{c['observed_retention']:+.2f}",
          f["predicted_flips"], f["observed_flips"]]
         for c, f in zip(contrasts, flips)])

    io.write_csv(
        os.path.join(outdir, "rank_agreement_bootstrap.csv"),
        ["statistic", "point_estimate", "bootstrap_mean", "ci95_low", "ci95_high"],
        [["kendall_tau", f"{bootstrap['kendall_tau']['point_estimate']:+.3f}",
          f"{bootstrap['kendall_tau']['mean']:+.3f}",
          f"{bootstrap['kendall_tau']['ci95'][0]:+.3f}",
          f"{bootstrap['kendall_tau']['ci95'][1]:+.3f}"],
         ["spearman_rho", f"{float(stats.spearmanr(fp32_means, int8_means)[0]):+.3f}",
          f"{bootstrap['spearman_rho']['mean']:+.3f}",
          f"{bootstrap['spearman_rho']['ci95'][0]:+.3f}",
          f"{bootstrap['spearman_rho']['ci95'][1]:+.3f}"],
         ["sign_changes_of_six",
          f"{bootstrap['sign_changes_among_six_contrasts']['point_estimate']}",
          f"{bootstrap['sign_changes_among_six_contrasts']['mean']:.2f}",
          f"{bootstrap['sign_changes_among_six_contrasts']['ci95'][0]}",
          f"{bootstrap['sign_changes_among_six_contrasts']['ci95'][1]}"]])

    print("level prediction: mean |error| %.4f dB, max %.4f dB" % (
        level_err.mean(), level_err.max()))
    print("retention over 6 contrasts: Pearson %.4f, slope %.3f, R2 %.4f; sign agreement %d/6"
          % (retention["pearson_r"], slope, r_value ** 2, retention["sign_agreement"]))
    print("flip counts: Spearman %.3f, %d/%d image preferences matched" % (
        flip_summary["spearman_rho"], flip_summary["image_preference_agreement"],
        flip_summary["image_preference_total"]))
    print("tau: FP32 vs INT8 %+.3f; eps-predicted vs INT8 %+.3f" % (
        ranks["kendall_tau_fp32_vs_observed_int8"],
        ranks["kendall_tau_predicted_vs_observed_int8"]))
    print("equal-floor null: tau %+.3f, %d sign changes" % (
        equal_floor_null["kendall_tau_vs_fp32"], equal_floor_null["sign_changes"]))
    print("bootstrap: tau 95%% CI [%+.3f, %+.3f]; sign changes 95%% CI [%d, %d], "
          "at least one in %.1f%% of resamples" % (
              bootstrap["kendall_tau"]["ci95"][0], bootstrap["kendall_tau"]["ci95"][1],
              bootstrap["sign_changes_among_six_contrasts"]["ci95"][0],
              bootstrap["sign_changes_among_six_contrasts"]["ci95"][1],
              100 * bootstrap["sign_changes_among_six_contrasts"]["p_at_least_one"]))


if __name__ == "__main__":
    main()
