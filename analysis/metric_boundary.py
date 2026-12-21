#!/usr/bin/env python3
"""Where the error-floor model stops, measured rather than asserted.

The floor model of Section VI is a statement about squared error: INT8
conversion adds an approximately constant error power. A reader will
immediately ask whether the same structure holds for the other metrics the
study reports, and the honest answer is a measurement, not an extrapolation.
If the floor were a generic "conversion degrades every metric by a constant"
claim it would be weaker, not stronger, because the mechanism it rests on -
additive quantization noise power at the output - predicts squared error
specifically and nothing else.

Two questions, both answerable from shipped data.

First, is there a per-image floor in SSIM? Writing D = 1 - SSIM for the
structural dissimilarity, the two candidate analogues of the MSE model are

    additive:      D_INT8(i) = D_FP32(i) + delta        (a constant loss)
    proportional:  D_INT8(i) = g D_FP32(i)              (a loss scaling with D)

Each is fitted per graph on the 100 locked-protocol images and scored on the
per-image SSIM *loss*, which is the quantity the MSE floor explains to 86-96%.

Second, does eps still order and predict the SSIM loss at graph level even
where no per-image floor exists? The 24 held-out (set, model, seed) cells of
the cross-dataset package answer that, against the alternative a reader would
otherwise use, which is to carry the DIV2K SSIM loss across unchanged.

The result is a boundary: the floor's per-image structure is specific to
squared error, while eps remains a rank predictor of the SSIM loss across sets
and retrainings. Stating that boundary is what lets the floor be used for what
it does carry and not for what it does not.

Usage:  python3 -I analysis/metric_boundary.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402


def r_squared(observed, predicted):
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    ss_res = float(np.sum((observed - predicted) ** 2))
    ss_tot = float(np.sum((observed - observed.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    per_image = cio.load_div2k_per_image(root)

    # ---------------- 1. is there a per-image SSIM floor? ------------------
    ssim_rows = []
    for model in cio.MODEL_ORDER:
        d = per_image[model]
        dis_fp32 = 1.0 - np.asarray(d["fp32_ssim"], dtype=float)
        dis_int8 = 1.0 - np.asarray(d["int8_ssim"], dtype=float)
        loss = dis_int8 - dis_fp32

        delta = float(loss.mean())
        # Least-squares gain through the origin, the proportional model.
        gain = float(np.sum(dis_fp32 * dis_int8) / np.sum(dis_fp32 * dis_fp32))

        r2_additive = r_squared(loss, np.full_like(loss, delta))
        r2_proportional = r_squared(loss, (gain - 1.0) * dis_fp32)
        ssim_rows.append({
            "model": model,
            "delta": delta,
            "gain": gain,
            "r2_additive_model": r2_additive,
            "r2_proportional_model": r2_proportional,
            "mae_additive": float(np.mean(np.abs(loss - delta))),
            "mae_proportional": float(np.mean(np.abs(loss - (gain - 1.0) * dis_fp32))),
            "loss_min": float(loss.min()),
            "loss_max": float(loss.max()),
        })

    # For contrast: what the MSE floor achieves on the same images, which
    # ptq_noise_floor.py reports and is recomputed here so the two sit side by
    # side in one file.
    mse_rows = []
    for model in cio.MODEL_ORDER:
        d = per_image[model]
        fp32 = np.asarray(d["fp32_psnr"], dtype=float)
        int8 = np.asarray(d["int8_psnr"], dtype=float)
        observed = fp32 - int8
        eps = cio.fit_eps_least_squares(fp32, int8)
        predicted = 10.0 * np.log10(1.0 + eps / cio.mse_from_psnr(fp32))
        mse_rows.append({"model": model, "eps": float(eps),
                         "r2_floor_model": r_squared(observed, predicted)})

    # ---------------- 2. does eps still order the SSIM loss? ---------------
    eps_div2k = cio.load_div2k_eps_moment(root)
    ssim_div2k = {r["model"]: r["delta"] for r in ssim_rows}
    x = np.array([eps_div2k[m] for m in cio.MODEL_ORDER])
    y = np.array([ssim_div2k[m] for m in cio.MODEL_ORDER])
    graph_fit = stats.linregress(x, y)

    held_out = []
    for r in cio.load_per_seed_quality(root):
        eps = float(cio.mse_from_psnr(r["int8_psnr"])
                    - cio.mse_from_psnr(r["fp32_psnr"]))
        predicted = graph_fit.slope * eps + graph_fit.intercept
        carried = ssim_div2k[r["model"]]
        held_out.append({
            "dataset": r["dataset"], "model": r["model"], "seed": r["seed"],
            "eps": eps,
            "measured_ssim_loss": r["ssim_drop"],
            "predicted_from_eps": float(predicted),
            "carried_div2k_loss": float(carried),
            "error_eps_law": float(predicted - r["ssim_drop"]),
            "error_carried": float(carried - r["ssim_drop"]),
        })

    def mae(key, rows):
        return float(np.mean([abs(r[key]) for r in rows]))

    by_set = {}
    for dataset in cio.CROSS_SETS:
        sel = [r for r in held_out if r["dataset"] == dataset]
        by_set[dataset] = {
            "n_cells": len(sel),
            "mae_eps_law": mae("error_eps_law", sel),
            "mae_carried": mae("error_carried", sel),
            "mean_signed_error_eps_law": float(
                np.mean([r["error_eps_law"] for r in sel])),
        }
    rho = stats.spearmanr([r["eps"] for r in held_out],
                          [r["measured_ssim_loss"] for r in held_out])

    transfer = {
        "graph_level_fit_div2k": {
            "slope": float(graph_fit.slope),
            "intercept": float(graph_fit.intercept),
            "r2": float(graph_fit.rvalue ** 2),
            "p": float(graph_fit.pvalue),
            "spearman": float(stats.spearmanr(x, y).statistic),
        },
        "n_held_out_cells": len(held_out),
        "mae_eps_law": mae("error_eps_law", held_out),
        "mae_carried_div2k_loss": mae("error_carried", held_out),
        "worst_eps_law": float(max(abs(r["error_eps_law"]) for r in held_out)),
        "spearman_eps_vs_ssim_loss": float(rho.statistic),
        "spearman_p": float(rho.pvalue),
        "per_set": by_set,
    }

    # ---------------- outputs ----------------------------------------------
    cio.write_csv(
        os.path.join(out_dir, "metric_boundary_ssim_floor.csv"),
        ["model", "ssim_delta", "proportional_gain", "r2_additive_ssim",
         "r2_proportional_ssim", "r2_floor_model_psnr"],
        [[a["model"], f"{a['delta']:.6f}", f"{a['gain']:.5f}",
          f"{a['r2_additive_model']:+.4f}", f"{a['r2_proportional_model']:+.4f}",
          f"{b['r2_floor_model']:.4f}"]
         for a, b in zip(ssim_rows, mse_rows)])

    cio.write_csv(
        os.path.join(out_dir, "metric_boundary_transfer.csv"),
        ["dataset", "model", "seed", "eps_1e6", "measured_ssim_loss",
         "predicted_from_eps", "carried_div2k_loss"],
        [[r["dataset"], r["model"], r["seed"], f"{1e6*r['eps']:.2f}",
          f"{r['measured_ssim_loss']:.5f}", f"{r['predicted_from_eps']:.5f}",
          f"{r['carried_div2k_loss']:.5f}"] for r in held_out])

    cio.write_json(os.path.join(out_dir, "metric_boundary.json"), {
        "per_image_ssim_models": ssim_rows,
        "per_image_psnr_floor_for_contrast": mse_rows,
        "graph_level_transfer": transfer,
        "held_out_cells": held_out,
    })

    print("the floor's per-image structure does not carry to SSIM:")
    print(f"  {'model':<11}{'R2 additive':>13}{'R2 proportional':>17}"
          f"{'R2 of the MSE floor':>22}")
    for a, b in zip(ssim_rows, mse_rows):
        print(f"  {a['model']:<11}{a['r2_additive_model']:>13.3f}"
              f"{a['r2_proportional_model']:>17.3f}{b['r2_floor_model']:>22.3f}")
    print("  neither SSIM model explains any of the per-image loss, while the")
    print("  squared-error floor explains most of it: the mechanism is specific")
    print("  to error power, which is what an additive noise model predicts\n")

    g = transfer["graph_level_fit_div2k"]
    print(f"at graph level eps still tracks the SSIM loss on DIV2K: "
          f"loss = {g['slope']:.1f} eps + {g['intercept']:.2e}, "
          f"R2={g['r2']:.4f}, p={g['p']:.4f}, Spearman {g['spearman']:+.2f}")
    print(f"on the {transfer['n_held_out_cells']} held-out (set, model, seed) cells:")
    print(f"  Spearman(eps, SSIM loss) = {transfer['spearman_eps_vs_ssim_loss']:+.3f}, "
          f"p={transfer['spearman_p']:.2g}, so the rank transfers")
    print(f"  but the level does not: MAE {transfer['mae_eps_law']:.5f} SSIM against "
          f"{transfer['mae_carried_div2k_loss']:.5f} for simply carrying the "
          f"DIV2K loss across")
    for dataset, v in by_set.items():
        print(f"    {dataset:<9} MAE {v['mae_eps_law']:.5f} "
              f"(signed {v['mean_signed_error_eps_law']:+.5f}), "
              f"carried {v['mae_carried']:.5f}")
    print("  the intercept is a property of the evaluation set, so eps is a rank")
    print("  predictor of the SSIM loss and not a scale-free one: the invariance")
    print("  claim of Section VI belongs to error power alone")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
