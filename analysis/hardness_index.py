#!/usr/bin/env python3
"""A per-image quantization-hardness index for DIV2K 0801-0900, as a table.

Section VI shows that the one-parameter floor leaves 4-14% of the per-image loss
unexplained, that the residual is shared between graphs rather than being fit
noise, and that one per-image term transferred from other graphs removes most of
it. That term is a hundred numbers, and a reader who wants to use it needs the
numbers rather than the statement, so this script writes them out.

For each of the 100 locked-protocol validation images the table carries

* the mean FP32 PSNR of the four fresh graphs, which is the image's difficulty
  for the network rather than for the quantizer;
* the hardness index h, the mean over the four graphs of the residual of the
  fitted floor in dB, positive where an image loses more than its FP32 quality
  alone predicts;
* the per-graph residuals behind it.

Applying the index to a graph it was not fitted on is a one-line correction,
PTQ loss = 10 log10(1 + eps / MSE_FP32) + h, and the leave-one-model-out figures
printed here are what that correction buys on this evidence. The index is a
property of these 100 images under this converter and calibration procedure, and
was tested on four topologies.

Usage:  python3 -I analysis/hardness_index.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

MODELS = ["B1", "B2", "Baseline", "GlobalSkip"]


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    data = cio.load_div2k_per_image(root)
    image_ids = data["B1"]["image_ids"]

    eps = {}
    residual = {}
    for model in MODELS:
        d = data[model]
        eps[model] = cio.fit_eps_least_squares(d["fp32_psnr"], d["int8_psnr"])
        predicted = 10 * np.log10(1.0 + eps[model] / cio.mse_from_psnr(d["fp32_psnr"]))
        residual[model] = d["psnr_drop"] - predicted

    matrix = np.vstack([residual[m] for m in MODELS])
    index = matrix.mean(axis=0)

    pairwise = []
    for i in range(len(MODELS)):
        for j in range(i + 1, len(MODELS)):
            pairwise.append(float(stats.pearsonr(matrix[i], matrix[j]).statistic))

    # Leave-one-model-out: the index is built from the other three graphs only,
    # so nothing the held-out graph measured enters its own correction.
    loo = []
    for k, model in enumerate(MODELS):
        others = [i for i in range(len(MODELS)) if i != k]
        transferred = matrix[others].mean(axis=0)
        d = data[model]
        observed = d["psnr_drop"]
        base = 10 * np.log10(1.0 + eps[model] / cio.mse_from_psnr(d["fp32_psnr"]))
        corrected = base + transferred
        ss_tot = float(np.sum((observed - observed.mean()) ** 2))
        loo.append({
            "model": model,
            "r2_floor_only": 1 - float(np.sum((observed - base) ** 2)) / ss_tot,
            "r2_with_index": 1 - float(np.sum((observed - corrected) ** 2)) / ss_tot,
            "mae_floor_only_db": float(np.abs(observed - base).mean()),
            "mae_with_index_db": float(np.abs(observed - corrected).mean()),
        })

    mean_fp32 = np.mean([data[m]["fp32_psnr"] for m in MODELS], axis=0)
    rho_fp32 = stats.spearmanr(index, mean_fp32)

    cio.write_csv(
        os.path.join(out_dir, "div2k_quantization_hardness_index.csv"),
        ["image_id", "mean_fp32_psnr_db", "hardness_index_db"]
        + [f"residual_{m}_db" for m in MODELS],
        [[image_ids[i], f"{mean_fp32[i]:.4f}", f"{index[i]:+.6f}"]
         + [f"{residual[m][i]:+.6f}" for m in MODELS]
         for i in range(len(image_ids))],
    )
    cio.write_csv(
        os.path.join(out_dir, "hardness_index_transfer.csv"),
        ["model", "r2_floor_only", "r2_with_index", "mae_floor_only_mdb",
         "mae_with_index_mdb"],
        [[r["model"], f"{r['r2_floor_only']:.4f}", f"{r['r2_with_index']:.4f}",
          f"{r['mae_floor_only_db']*1000:.2f}", f"{r['mae_with_index_db']*1000:.2f}"]
         for r in loo],
    )
    cio.write_json(os.path.join(out_dir, "hardness_index.json"), {
        "n_images": len(image_ids),
        "models": MODELS,
        "eps_least_squares": eps,
        "index_min_db": float(index.min()),
        "index_max_db": float(index.max()),
        "index_sd_db": float(index.std(ddof=1)),
        "pairwise_residual_correlation_range": [min(pairwise), max(pairwise)],
        "pairwise_residual_correlation_mean": float(np.mean(pairwise)),
        "leave_one_model_out": loo,
        "mean_r2_floor_only": float(np.mean([r["r2_floor_only"] for r in loo])),
        "mean_r2_with_index": float(np.mean([r["r2_with_index"] for r in loo])),
        "spearman_index_vs_mean_fp32_psnr": float(rho_fp32.statistic),
        "spearman_p": float(rho_fp32.pvalue),
    })

    print(f"hardness index over {len(image_ids)} locked-protocol images")
    print(f"  range {index.min():+.4f} to {index.max():+.4f} dB, "
          f"sd {index.std(ddof=1):.4f} dB")
    print(f"  per-graph residuals correlate at r = {min(pairwise):.2f}-{max(pairwise):.2f} "
          f"(mean {np.mean(pairwise):.2f}), so the remainder belongs to the image")
    print(f"  Spearman against mean FP32 PSNR = {rho_fp32.statistic:+.3f} "
          f"(p={rho_fp32.pvalue:.1e})")
    print("  leave-one-model-out, index built from the other three graphs:")
    for r in loo:
        print(f"    {r['model']:11s} R2 {r['r2_floor_only']:.4f} -> {r['r2_with_index']:.4f}"
              f"   MAE {r['mae_floor_only_db']*1000:5.2f} -> "
              f"{r['mae_with_index_db']*1000:5.2f} mdB")
    print(f"    mean R2 {np.mean([r['r2_floor_only'] for r in loo]):.4f} -> "
          f"{np.mean([r['r2_with_index'] for r in loo]):.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
