#!/usr/bin/env python3
"""Protocol-invariant post-training-quantization noise floor.

Motivation
----------
A post-training-quantization (PTQ) loss reported in dB is not a property of
the network alone. The same INT8 graph loses more dB on content it
reconstructs well than on content it reconstructs badly, so the headline
"FP32 minus INT8 PSNR" of a model depends on the PSNR scale of whatever
evaluation set and protocol produced it. That is exactly the obstacle that
keeps the archived sweeps of this work (PSNR near 33 dB) from being compared
with the locked protocol (PSNR near 29 dB).

Model
-----
We test the simplest hypothesis that can explain this: INT8 conversion adds
an approximately constant mean-squared-error floor on top of the FP32 error,

    MSE_int8(i) = MSE_fp32(i) + eps,

with a single scalar eps per quantized graph. In dB this gives

    drop(i) = 10 log10 ( 1 + eps / MSE_fp32(i) ),

so the per-image PTQ loss is predicted from the per-image FP32 PSNR and one
fitted number. eps is an error power and carries no reference to the
evaluation scale, so it is comparable across datasets and protocols while the
dB drop is not. We report eps both as a power and as the equivalent noise
PSNR  -10 log10(eps).

What this script computes
-------------------------
1. Per-image fit of eps for each of the four fresh configurations on the
   locked DIV2K protocol (n = 100), with R^2, mean and maximum absolute
   residual.
2. A calibration experiment: fit eps on a random subset of k images and
   measure the prediction error on the held-out images.
3. Cross-dataset invariance: eps recovered independently from DIV2K, adapted
   Set5 and adapted Urban100, whose FP32 PSNR scales differ by 5.4 dB.
4. A zero-parameter prediction of the Set5/Urban100 PTQ-loss ratio.
5. eps for the archived single-seed nested-skip sweep, which re-expresses the
   archived C0-C3 result on a scale-free axis and converts each archived drop
   into the drop the same graph would show at the locked FP32 scale.

Usage:
    python3 analysis/ptq_noise_floor.py <project_root> <output_dir>
"""

import os
import sys

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

CALIBRATION_SIZES = (5, 10, 20, 50)
N_CALIBRATION_DRAWS = 500
LOCKED_FP32_REFERENCE_DB = 28.98  # mean fresh locked-protocol FP32 PSNR


def fit_eps_least_squares(fp32_psnr, drop_db):
    """Fit the scalar error floor by least squares on the per-image dB drop."""
    mse_fp32 = io.mse_from_psnr(fp32_psnr)

    def predict(eps):
        return 10.0 * np.log10(1.0 + eps / mse_fp32)

    def objective(log_eps):
        return float(np.sum((predict(np.exp(log_eps)) - drop_db) ** 2))

    result = optimize.minimize_scalar(
        objective, bounds=(np.log(1e-12), np.log(1e-1)), method="bounded")
    eps = float(np.exp(result.x))
    pred = predict(eps)
    resid = drop_db - pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((drop_db - drop_db.mean()) ** 2))
    return {
        "eps": eps,
        "equivalent_noise_psnr_db": float(-10.0 * np.log10(eps)),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
        "mae_db": float(np.abs(resid).mean()),
        "max_abs_err_db": float(np.abs(resid).max()),
        "predicted_drop_db": pred,
    }


def eps_from_means(fp32_psnr_db, drop_db):
    """Closed-form eps from a single (FP32 PSNR, drop) pair, e.g. a set mean."""
    return float(io.mse_from_psnr(fp32_psnr_db) * (10.0 ** (drop_db / 10.0) - 1.0))


def drop_at_scale(eps, fp32_psnr_db):
    """PTQ loss in dB that an error floor eps produces at a given FP32 PSNR."""
    return float(10.0 * np.log10(1.0 + eps * 10.0 ** (fp32_psnr_db / 10.0)))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    result = {
        "model": {
            "equation": "MSE_int8 = MSE_fp32 + eps  =>  drop_dB = 10*log10(1 + eps/MSE_fp32)",
            "estimators": {
                "least_squares": "minimises squared residuals of the per-image dB drop; used for the goodness-of-fit numbers",
                "moment": "eps = MSE(set mean FP32 PSNR) * (10**(set mean drop/10) - 1); the only estimator available when just set means are published, and the one used for every cross-dataset and archived comparison here",
            },
            "psnr_convention": "RGB PSNR on the [0,1] range, MSE = 10**(-PSNR/10)",
            "free_parameters": 1,
            "note": (
                "eps is an error power and is therefore independent of the PSNR "
                "scale of the evaluation protocol; a PTQ loss quoted in dB is not."
            ),
        }
    }

    # ---------------- 1. per-image fit on the locked DIV2K protocol ----------
    data = io.load_div2k_per_image(root)
    per_image = {}
    for label in io.MODEL_ORDER:
        d = data[label]
        fit = fit_eps_least_squares(d["fp32_psnr"], d["psnr_drop"])
        rho, rho_p = stats.spearmanr(d["fp32_psnr"], d["psnr_drop"])
        order = np.argsort(d["psnr_drop"])
        mse_gap = io.mse_from_psnr(d["int8_psnr"]) - io.mse_from_psnr(d["fp32_psnr"])
        per_image[label] = {
            "n_images": 100,
            "estimator": "least squares on the per-image dB drop",
            "eps": fit["eps"],
            "eps_median_mse_gap": float(np.median(mse_gap)),
            "eps_mean_mse_gap": float(np.mean(mse_gap)),
            "equivalent_noise_psnr_db": fit["equivalent_noise_psnr_db"],
            "r2": fit["r2"],
            "mae_db": fit["mae_db"],
            "max_abs_err_db": fit["max_abs_err_db"],
            "mean_fp32_psnr_db": float(d["fp32_psnr"].mean()),
            "mean_drop_db": float(d["psnr_drop"].mean()),
            "min_drop_db": float(d["psnr_drop"].min()),
            "max_drop_db": float(d["psnr_drop"].max()),
            "spearman_fp32_vs_drop": float(rho),
            "spearman_p": float(rho_p),
            "mean_drop_easiest10_db": float(d["psnr_drop"][order[:10]].mean()),
            "mean_fp32_easiest10_db": float(d["fp32_psnr"][order[:10]].mean()),
            "mean_drop_hardest10_db": float(d["psnr_drop"][order[-10:]].mean()),
            "mean_fp32_hardest10_db": float(d["fp32_psnr"][order[-10:]].mean()),
        }
    result["locked_div2k_per_image_fit"] = per_image

    # ---------------- 2. k-image calibration, held-out error ---------------
    rng = np.random.default_rng(20261203)
    calibration = {}
    for label in io.MODEL_ORDER:
        d = data[label]
        mse_fp32 = io.mse_from_psnr(d["fp32_psnr"])
        mse_int8 = io.mse_from_psnr(d["int8_psnr"])
        per_k = {}
        for k in CALIBRATION_SIZES:
            errs = []
            for _ in range(N_CALIBRATION_DRAWS):
                idx = rng.choice(100, k, replace=False)
                mask = np.ones(100, dtype=bool)
                mask[idx] = False
                eps = float(np.median((mse_int8 - mse_fp32)[idx]))
                eps = max(eps, 1e-12)
                pred = 10.0 * np.log10(1.0 + eps / mse_fp32[mask])
                errs.append(float(np.abs(d["psnr_drop"][mask] - pred).mean()))
            per_k[str(k)] = {
                "mean_abs_error_db": float(np.mean(errs)),
                "p95_abs_error_db": float(np.percentile(errs, 95)),
                "n_draws": N_CALIBRATION_DRAWS,
            }
        calibration[label] = per_k
    result["calibration_transfer"] = calibration

    # ---------------- 3. cross-dataset invariance of eps -------------------
    seeds = io.load_per_seed_div2k(root)
    cross = io.load_cross_dataset_summary(root)
    invariance = {}
    for label in io.MODEL_ORDER:
        entry = {}
        s42 = seeds[(label, "42")]
        entry["DIV2K"] = {
            "fp32_psnr_db": s42["fp32_psnr"],
            "drop_db": s42["psnr_drop"],
            "eps": eps_from_means(s42["fp32_psnr"], s42["psnr_drop"]),
            "n_images": 100,
            "note": "seed 42, locked protocol",
        }
        for dataset in ("Set5", "Urban100"):
            row = cross[(dataset, label)]
            fp32 = float(row["fp32_psnr_db_mean"])
            drop = float(row["psnr_drop_db_mean"])
            entry[dataset] = {
                "fp32_psnr_db": fp32,
                "drop_db": drop,
                "eps": eps_from_means(fp32, drop),
                "n_images": 5 if dataset == "Set5" else 100,
                "note": "three-seed mean, adapted fixed-720p protocol",
            }
        entry["eps_ratio_set5_over_urban100"] = entry["Set5"]["eps"] / entry["Urban100"]["eps"]
        entry["drop_ratio_set5_over_urban100"] = entry["Set5"]["drop_db"] / entry["Urban100"]["drop_db"]
        # Zero-parameter prediction of the drop ratio from the FP32 scale gap.
        predicted = 10.0 ** ((entry["Set5"]["fp32_psnr_db"] - entry["Urban100"]["fp32_psnr_db"]) / 10.0)
        entry["predicted_drop_ratio"] = float(predicted)
        entry["drop_ratio_relative_error_pct"] = float(
            100.0 * (entry["drop_ratio_set5_over_urban100"] - predicted) / predicted)
        invariance[label] = entry
    # Ranking stability of eps versus the dB drop across the three datasets.
    ranking = {}
    for dataset in ("DIV2K", "Set5", "Urban100"):
        ranking[dataset] = {
            "by_eps": sorted(io.MODEL_ORDER, key=lambda m: invariance[m][dataset]["eps"]),
            "by_drop_db": sorted(io.MODEL_ORDER, key=lambda m: invariance[m][dataset]["drop_db"]),
        }
    result["cross_dataset_invariance"] = invariance
    result["cross_dataset_ranking"] = ranking
    result["cross_dataset_ranking_identical_by_eps"] = (
        len({tuple(ranking[d]["by_eps"]) for d in ranking}) == 1)

    # ---------------- 4. archived nested-skip sweep on a scale-free axis ----
    sk = io.ARCHIVED_SKIP
    archived = {}
    for i, cfg in enumerate(sk["configs"]):
        fp32 = sk["fp32_psnr"][i]
        drop = fp32 - sk["int8_psnr"][i]
        eps = eps_from_means(fp32, drop)
        archived[cfg] = {
            "n_skips": sk["n_skips"][i],
            "archived_fp32_psnr_db": fp32,
            "archived_drop_db": drop,
            "eps": eps,
            "equivalent_noise_psnr_db": float(-10.0 * np.log10(eps)),
            "implied_drop_at_locked_scale_db": drop_at_scale(eps, LOCKED_FP32_REFERENCE_DB),
        }
    archived["_summary"] = {
        "locked_fp32_reference_db": LOCKED_FP32_REFERENCE_DB,
        "drop_ratio_C3_over_C0": archived["C3"]["archived_drop_db"] / archived["C0"]["archived_drop_db"],
        "eps_ratio_C3_over_C0": archived["C3"]["eps"] / archived["C0"]["eps"],
        "fresh_baseline_locked_eps": invariance["Baseline"]["DIV2K"]["eps"],
        "fresh_baseline_locked_drop_db": invariance["Baseline"]["DIV2K"]["drop_db"],
        "note": (
            "C0 and the fresh Baseline share the 143,744-parameter topology but "
            "were trained and calibrated under different protocols, so their eps "
            "values are not expected to coincide exactly; the comparison shows "
            "the magnitude the scale conversion accounts for."
        ),
    }
    result["archived_nested_skip_scale_free"] = archived

    io.write_json(os.path.join(outdir, "ptq_noise_floor.json"), result)

    io.write_csv(
        os.path.join(outdir, "ptq_noise_floor_fit.csv"),
        ["model", "n_images", "mean_fp32_psnr_db", "mean_drop_db", "min_drop_db",
         "max_drop_db", "eps", "equivalent_noise_psnr_db", "r2", "mae_db",
         "max_abs_err_db", "spearman_fp32_vs_drop",
         "calib10_heldout_mae_db"],
        [[m, 100, f"{per_image[m]['mean_fp32_psnr_db']:.4f}",
          f"{per_image[m]['mean_drop_db']:.4f}", f"{per_image[m]['min_drop_db']:.4f}",
          f"{per_image[m]['max_drop_db']:.4f}", f"{per_image[m]['eps']:.6e}",
          f"{per_image[m]['equivalent_noise_psnr_db']:.2f}", f"{per_image[m]['r2']:.4f}",
          f"{per_image[m]['mae_db']:.4f}", f"{per_image[m]['max_abs_err_db']:.4f}",
          f"{per_image[m]['spearman_fp32_vs_drop']:.4f}",
          f"{calibration[m]['10']['mean_abs_error_db']:.4f}"] for m in io.MODEL_ORDER])

    io.write_csv(
        os.path.join(outdir, "ptq_noise_floor_cross_dataset.csv"),
        ["model", "dataset", "n_images", "fp32_psnr_db", "drop_db", "eps",
         "equivalent_noise_psnr_db"],
        [[m, ds, invariance[m][ds]["n_images"], f"{invariance[m][ds]['fp32_psnr_db']:.4f}",
          f"{invariance[m][ds]['drop_db']:.4f}", f"{invariance[m][ds]['eps']:.6e}",
          f"{-10 * np.log10(invariance[m][ds]['eps']):.2f}"]
         for m in io.MODEL_ORDER for ds in ("DIV2K", "Set5", "Urban100")])

    io.write_csv(
        os.path.join(outdir, "ptq_noise_floor_archived_skip.csv"),
        ["config", "n_skips", "archived_fp32_psnr_db", "archived_drop_db", "eps",
         "equivalent_noise_psnr_db", "implied_drop_at_locked_scale_db"],
        [[c, archived[c]["n_skips"], f"{archived[c]['archived_fp32_psnr_db']:.4f}",
          f"{archived[c]['archived_drop_db']:.4f}", f"{archived[c]['eps']:.6e}",
          f"{archived[c]['equivalent_noise_psnr_db']:.2f}",
          f"{archived[c]['implied_drop_at_locked_scale_db']:.4f}"]
         for c in sk["configs"]])

    # ---------------- console summary --------------------------------------
    print("Per-image error-floor fit, locked DIV2K protocol (n=100, seed 42)")
    for m in io.MODEL_ORDER:
        r = per_image[m]
        print(f"  {m:11s} eps {r['eps']:.4e}  noise PSNR {r['equivalent_noise_psnr_db']:6.2f} dB"
              f"  R2 {r['r2']:.4f}  MAE {r['mae_db']:.4f} dB"
              f"  drop range [{r['min_drop_db']:.4f}, {r['max_drop_db']:.4f}] dB"
              f"  rho(FP32,drop) {r['spearman_fp32_vs_drop']:+.3f}")
    print("\n10-image calibration, mean absolute error on the held-out 90 images")
    for m in io.MODEL_ORDER:
        print(f"  {m:11s} {calibration[m]['10']['mean_abs_error_db']:.4f} dB")
    print("\nCross-dataset invariance (FP32 scales 23.8 to 29.3 dB)")
    for m in io.MODEL_ORDER:
        e = invariance[m]
        print(f"  {m:11s} eps  DIV2K {e['DIV2K']['eps']:.3e}  Set5 {e['Set5']['eps']:.3e}"
              f"  Urban100 {e['Urban100']['eps']:.3e}"
              f"   eps ratio {e['eps_ratio_set5_over_urban100']:.2f}x"
              f"  vs dB-drop ratio {e['drop_ratio_set5_over_urban100']:.2f}x"
              f"  (predicted {e['predicted_drop_ratio']:.2f}x,"
              f" error {e['drop_ratio_relative_error_pct']:+.1f}%)")
    print(f"  identical eps ranking on all three datasets: "
          f"{result['cross_dataset_ranking_identical_by_eps']}"
          f"  -> {ranking['DIV2K']['by_eps']}")
    print("\nArchived nested-skip sweep on the scale-free axis")
    for c in sk["configs"]:
        a = archived[c]
        print(f"  {c}: archived drop {a['archived_drop_db']:.4f} dB -> eps {a['eps']:.3e}"
              f" (noise PSNR {a['equivalent_noise_psnr_db']:.2f} dB);"
              f" implied drop at FP32={LOCKED_FP32_REFERENCE_DB} dB is"
              f" {a['implied_drop_at_locked_scale_db']:.4f} dB")
    s = archived["_summary"]
    print(f"  C3/C0: dB drop {s['drop_ratio_C3_over_C0']:.2f}x,"
          f" error power {s['eps_ratio_C3_over_C0']:.2f}x")


if __name__ == "__main__":
    main()
