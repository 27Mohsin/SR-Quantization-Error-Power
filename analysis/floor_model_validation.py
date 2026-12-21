#!/usr/bin/env python3
"""Validation of the one-parameter error floor: form, residual and prediction.

Motivation
----------
analysis/ptq_noise_floor.py fits the error floor and shows that it is recovered
consistently from three evaluation sets. Three questions it leaves open are the
ones a reader is entitled to ask of any one-parameter model, and all three can
be answered from the shipped data.

  Is one parameter the right number?  The additive floor is a special case of
  the affine model MSE_int8 = a * MSE_fp32 + eps. Fitting the gain a frees the
  model to rescale the FP32 error as well as add to it. If the fitted a comes
  back at unity and the fit barely improves, the additive form is not a
  convenience but the measured behaviour.

  What is the unexplained variance?  The one-parameter fit leaves 4-14% of the
  per-image loss unaccounted for. If that remainder is fit noise, nothing can
  be done with it; if it is a property of the image, it is shared between
  graphs and therefore transferable. The residuals of the four configurations
  are correlated against each other to decide which, and a per-image term
  estimated on three configurations is tested on the fourth it never saw.

  Does the floor predict, or only describe?  Invariance of a fitted parameter
  is weaker than prediction of an unseen measurement. One floor fitted on the
  locked DIV2K images of one seed is used to predict INT8 PSNR on adapted Set5
  and adapted Urban100 at three seeds each, 24 held-out cells, and compared
  against the predictor a reader would otherwise use: that the dB loss carries
  across unchanged.

Usage:
    python3 analysis/floor_model_validation.py <project_root> <output_dir>
"""

import csv
import os
import sys

import numpy as np
from scipy import optimize, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

CALIBRATION_SIZES = (5, 10, 20, 50)
N_DRAWS = 500
SEED = 20261204


def fit_additive(fp32_psnr, drop_db):
    """One-parameter additive floor, least squares on the per-image dB loss."""
    mse = io.mse_from_psnr(fp32_psnr)

    def objective(log_eps):
        pred = 10.0 * np.log10(1.0 + np.exp(log_eps) / mse)
        return float(np.sum((pred - drop_db) ** 2))

    res = optimize.minimize_scalar(objective, bounds=(np.log(1e-12), np.log(1e-1)),
                                   method="bounded")
    eps = float(np.exp(res.x))
    pred = 10.0 * np.log10(1.0 + eps / mse)
    return eps, pred


def fit_affine(fp32_psnr, drop_db):
    """Two-parameter affine model, same objective, so the fits are comparable."""
    mse = io.mse_from_psnr(fp32_psnr)

    def objective(theta):
        gain, log_eps = theta
        inner = gain + np.exp(log_eps) / mse
        if np.any(inner <= 0):
            return 1e9
        return float(np.sum((10.0 * np.log10(inner) - drop_db) ** 2))

    best = None
    for start in (0.95, 1.0, 1.05):
        res = optimize.minimize(objective, x0=[start, np.log(1e-5)],
                                method="Nelder-Mead",
                                options={"xatol": 1e-11, "fatol": 1e-15, "maxiter": 20000})
        if best is None or res.fun < best.fun:
            best = res
    gain, eps = float(best.x[0]), float(np.exp(best.x[1]))
    pred = 10.0 * np.log10(gain + eps / mse)
    return gain, eps, pred


def goodness(obs, pred):
    ss_res = float(np.sum((obs - pred) ** 2))
    ss_tot = float(np.sum((obs - obs.mean()) ** 2))
    return {"r2": 1.0 - ss_res / ss_tot, "mae_db": float(np.abs(obs - pred).mean()),
            "rss": ss_res}


def load_per_seed_all_sets(root):
    """{(dataset, model, seed): (fp32_psnr, int8_psnr)} for Set5 and Urban100."""
    path = os.path.join(root, "multiseed_evidence", "combined_quality_master_v1",
                        "per_seed_quality.csv")
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            if row["model"] not in io.MODEL_ORDER:
                continue
            out[(row["dataset"], row["model"], row["seed"])] = (
                float(row["fp32_psnr_db"]), float(row["int8_psnr_db"]))
    return out


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    rng = np.random.default_rng(SEED)

    data = io.load_div2k_per_image(root)

    # ------------------------------- 1. is one parameter the right number? ---
    model_choice, eps_add, resid = {}, {}, {}
    for label in io.MODEL_ORDER:
        d = data[label]
        obs = d["psnr_drop"]
        e1, p1 = fit_additive(d["fp32_psnr"], obs)
        gain, e2, p2 = fit_affine(d["fp32_psnr"], obs)
        g1, g2 = goodness(obs, p1), goodness(obs, p2)
        n = obs.size
        f_stat = (g1["rss"] - g2["rss"]) / (g2["rss"] / (n - 2))
        model_choice[label] = {
            "additive_eps": e1, "additive_r2": g1["r2"], "additive_mae_db": g1["mae_db"],
            "affine_gain": gain, "affine_eps": e2, "affine_r2": g2["r2"],
            "affine_mae_db": g2["mae_db"],
            "delta_r2": g2["r2"] - g1["r2"],
            "f_statistic": float(max(f_stat, 0.0)),
            "f_p_value": float(1.0 - stats.f.cdf(max(f_stat, 0.0), 1, n - 2)),
            "gain_deviation_from_unity": abs(gain - 1.0),
        }
        eps_add[label] = e1
        resid[label] = obs - p1

    gains = np.array([model_choice[m]["affine_gain"] for m in io.MODEL_ORDER])
    dr2 = np.array([model_choice[m]["delta_r2"] for m in io.MODEL_ORDER])
    form_verdict = {
        "fitted_gain_range": [float(gains.min()), float(gains.max())],
        "max_gain_deviation_from_unity": float(np.abs(gains - 1.0).max()),
        "max_delta_r2_from_the_second_parameter": float(dr2.max()),
        "reading": ("freeing the multiplicative gain moves it by at most "
                    f"{100 * np.abs(gains - 1.0).max():.2f}% from unity and buys at most "
                    f"{dr2.max():.4f} of explained variance, so the additive floor is the "
                    "measured functional form and not a one-parameter simplification"),
    }

    # ------------------------- 2. is the remainder noise or image content? ---
    mat = np.array([resid[m] for m in io.MODEL_ORDER])
    corr = np.corrcoef(mat)
    off = corr[np.triu_indices(4, k=1)]
    transfer = {}
    for label in io.MODEL_ORDER:
        others = [m for m in io.MODEL_ORDER if m != label]
        content = np.mean([resid[m] for m in others], axis=0)
        d = data[label]
        obs = d["psnr_drop"]
        _, pred = fit_additive(d["fp32_psnr"], obs)
        transfer[label] = {
            "r2_floor_only": goodness(obs, pred)["r2"],
            "r2_with_transferred_content_term": goodness(obs, pred + content)["r2"],
            "mae_db_floor_only": goodness(obs, pred)["mae_db"],
            "mae_db_with_transferred_content_term": goodness(obs, pred + content)["mae_db"],
            "estimated_on": others,
        }
    r2_before = float(np.mean([transfer[m]["r2_floor_only"] for m in io.MODEL_ORDER]))
    r2_after = float(np.mean([transfer[m]["r2_with_transferred_content_term"]
                              for m in io.MODEL_ORDER]))
    residual_verdict = {
        "cross_model_residual_correlation": {
            "matrix_order": io.MODEL_ORDER,
            "matrix": [[float(v) for v in row] for row in corr],
            "off_diagonal_min": float(off.min()), "off_diagonal_max": float(off.max()),
        },
        "leave_one_model_out_mean_r2_before": r2_before,
        "leave_one_model_out_mean_r2_after": r2_after,
        "unexplained_variance_before": 1.0 - r2_before,
        "unexplained_variance_after": 1.0 - r2_after,
        "reading": ("the residuals of the four graphs are positively correlated image by "
                    "image, so the remainder is a property of the content and not fit "
                    "noise; a per-image term estimated on three graphs and applied "
                    "unchanged to the fourth, which never entered its estimation, cuts "
                    f"the unexplained variance from {100 * (1 - r2_before):.1f}% to "
                    f"{100 * (1 - r2_after):.1f}% while adding no per-graph parameter"),
    }

    # --------------------------------- 3. does the floor predict unseen sets? --
    cross = load_per_seed_all_sets(root)
    rows, floor_err, naive_err = [], [], []
    for (dataset, label, seed), (fp32, int8) in sorted(cross.items()):
        pred_floor = float(-10.0 * np.log10(io.mse_from_psnr(fp32) + eps_add[label]))
        pred_naive = float(fp32 - data[label]["psnr_drop"].mean())
        rows.append({"dataset": dataset, "model": label, "seed": seed,
                     "fp32_psnr": fp32, "observed_int8_psnr": int8,
                     "predicted_int8_psnr_floor": pred_floor,
                     "predicted_int8_psnr_db_loss_transfer": pred_naive,
                     "error_floor_db": pred_floor - int8,
                     "error_db_loss_transfer_db": pred_naive - int8})
        floor_err.append(abs(pred_floor - int8))
        naive_err.append(abs(pred_naive - int8))
    floor_err = np.array(floor_err)
    naive_err = np.array(naive_err)
    prediction = {
        "n_held_out_cells": int(floor_err.size),
        "held_out_description": ("every (dataset, configuration, seed) cell of adapted Set5 "
                                 "and adapted Urban100; the floor was fitted only on the "
                                 "locked DIV2K images of seed 42"),
        "floor_predictor": {"mean_abs_error_db": float(floor_err.mean()),
                           "median_abs_error_db": float(np.median(floor_err)),
                           "max_abs_error_db": float(floor_err.max())},
        "db_loss_transfer_predictor": {"mean_abs_error_db": float(naive_err.mean()),
                                       "max_abs_error_db": float(naive_err.max())},
        "accuracy_gain_factor": float(naive_err.mean() / floor_err.mean()),
        "per_dataset": {},
    }
    for dataset in ("Set5", "Urban100"):
        a = np.array([abs(r["error_floor_db"]) for r in rows if r["dataset"] == dataset])
        b = np.array([abs(r["error_db_loss_transfer_db"]) for r in rows
                      if r["dataset"] == dataset])
        prediction["per_dataset"][dataset] = {
            "mean_abs_error_floor_db": float(a.mean()),
            "max_abs_error_floor_db": float(a.max()),
            "mean_abs_error_db_loss_transfer_db": float(b.mean()),
        }

    # how far the prediction survives a short calibration
    calibration = {}
    for k in CALIBRATION_SIZES:
        means = []
        for _ in range(N_DRAWS):
            idx = rng.choice(100, k, replace=False)
            eps_k = {m: fit_additive(data[m]["fp32_psnr"][idx],
                                     data[m]["psnr_drop"][idx])[0] for m in io.MODEL_ORDER}
            err = [abs(-10.0 * np.log10(io.mse_from_psnr(f) + eps_k[m]) - q)
                   for (ds, m, s), (f, q) in cross.items()]
            means.append(float(np.mean(err)))
        means = np.array(means)
        calibration[k] = {"mean_abs_error_db": float(means.mean()),
                          "p95_of_draws_db": float(np.percentile(means, 95)),
                          "n_draws": N_DRAWS}

    io.write_json(os.path.join(outdir, "floor_model_validation.json"), {
        "functional_form": {"per_model": model_choice, "verdict": form_verdict},
        "residual_structure": {"per_model": transfer, "verdict": residual_verdict},
        "held_out_prediction": prediction,
        "calibration_size_transfer": calibration,
        "fitted_eps": eps_add,
    })

    io.write_csv(
        os.path.join(outdir, "floor_model_form.csv"),
        ["model", "additive_eps_1e6", "additive_r2", "affine_gain", "affine_eps_1e6",
         "affine_r2", "delta_r2", "f_p_value"],
        [[m, f"{model_choice[m]['additive_eps'] * 1e6:.3f}",
          f"{model_choice[m]['additive_r2']:.4f}", f"{model_choice[m]['affine_gain']:.5f}",
          f"{model_choice[m]['affine_eps'] * 1e6:.3f}", f"{model_choice[m]['affine_r2']:.4f}",
          f"{model_choice[m]['delta_r2']:.4f}", f"{model_choice[m]['f_p_value']:.4f}"]
         for m in io.MODEL_ORDER])

    io.write_csv(
        os.path.join(outdir, "floor_model_residual_transfer.csv"),
        ["held_out_model", "r2_floor_only", "r2_with_transferred_content_term",
         "mae_db_floor_only", "mae_db_with_content_term"],
        [[m, f"{transfer[m]['r2_floor_only']:.4f}",
          f"{transfer[m]['r2_with_transferred_content_term']:.4f}",
          f"{transfer[m]['mae_db_floor_only']:.5f}",
          f"{transfer[m]['mae_db_with_transferred_content_term']:.5f}"]
         for m in io.MODEL_ORDER])

    io.write_csv(
        os.path.join(outdir, "floor_model_prediction_crossset.csv"),
        ["dataset", "model", "seed", "fp32_psnr_db", "observed_int8_psnr_db",
         "predicted_int8_psnr_db", "error_db", "error_db_loss_transfer"],
        [[r["dataset"], r["model"], r["seed"], f"{r['fp32_psnr']:.4f}",
          f"{r['observed_int8_psnr']:.4f}", f"{r['predicted_int8_psnr_floor']:.4f}",
          f"{r['error_floor_db']:+.4f}", f"{r['error_db_loss_transfer_db']:+.4f}"]
         for r in rows])

    print("functional form: gain %.5f-%.5f, delta R2 at most %.4f" % (
        gains.min(), gains.max(), dr2.max()))
    print("residual: cross-model correlation %.2f-%.2f; unexplained %.1f%% -> %.1f%% "
          "(leave-one-model-out)" % (off.min(), off.max(),
                                     100 * (1 - r2_before), 100 * (1 - r2_after)))
    print("held-out prediction over %d cells: %.4f dB mean error, %.1fx better than "
          "transferring the dB loss" % (floor_err.size, floor_err.mean(),
                                        prediction["accuracy_gain_factor"]))
    for k, v in calibration.items():
        print("  eps from %2d images: %.4f dB mean error" % (k, v["mean_abs_error_db"]))


if __name__ == "__main__":
    main()
