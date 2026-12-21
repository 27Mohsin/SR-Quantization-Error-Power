#!/usr/bin/env python3
"""Does post-training quantization always lose perceptual quality? It does not.

The cross-dataset package records LPIPS-Alex for every image in both precisions,
100 images on adapted Urban100 and 5 on adapted Set5, at three seeds for each of
the four fresh configurations. That makes the perceptual effect of quantization
testable one image at a time rather than only as a set mean, and the direction
of the effect turns out not to be fixed.

Reported here, for each (evaluation set, model, seed) cell:

* the mean paired LPIPS difference, INT8 minus FP32, so a negative value means
  the quantized graph is perceptually preferred to the float graph it came from;
* the number of images on which it is preferred;
* paired t and Wilcoxon signed-rank tests, with Holm-Bonferroni control over the
  twelve cells of each evaluation set;
* the same cells in PSNR and SSIM, taken from the set-level records, so the
  direction of the three metrics can be compared in one table.

Usage:  python3 -I analysis/perceptual_sign_reversal.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

MODELS = ["B1", "B2", "GlobalSkip", "Baseline"]


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    per_image = cio.load_lpips_per_image(root)
    cells = {(c["dataset"], c["model"], c["seed"]): c
             for c in cio.load_per_seed_quality(root)}

    rows = []
    for dataset in cio.CROSS_SETS:
        block = []
        for model in MODELS:
            for seed in cio.SEEDS:
                key = (dataset, model, seed)
                if key not in per_image:
                    continue
                table = per_image[key]
                ids = sorted(table)
                diff = np.array([table[i][1] - table[i][0] for i in ids])
                n = diff.size
                t = stats.ttest_1samp(diff, 0.0)
                # Wilcoxon needs at least one non-zero difference and is only
                # meaningful for the 100-image sets; it is still reported for
                # Set5 with its five images, where the t test is the primary.
                try:
                    w = stats.wilcoxon(diff).pvalue
                except ValueError:
                    w = float("nan")
                cell = cells[key]
                block.append({
                    "dataset": dataset,
                    "model": model,
                    "seed": seed,
                    "n_images": n,
                    "lpips_delta_mean": float(diff.mean()),
                    "lpips_delta_sd": float(diff.std(ddof=1)),
                    "n_images_perceptually_improved": int((diff < 0).sum()),
                    "effect_size_dz": float(diff.mean() / diff.std(ddof=1)),
                    "p_t": float(t.pvalue),
                    "p_wilcoxon": float(w),
                    "psnr_drop_db": cell["psnr_drop"],
                    "ssim_drop": cell["ssim_drop"],
                })
        holm_t = cio.holm([r["p_t"] for r in block])
        holm_w = cio.holm([r["p_wilcoxon"] for r in block])
        for r, a, b in zip(block, holm_t, holm_w):
            r["p_t_holm"] = float(a)
            r["p_wilcoxon_holm"] = float(b)
        rows.extend(block)

    # Per-model summary across the three seeds of each set.
    summary_rows = []
    for dataset in cio.CROSS_SETS:
        for model in MODELS:
            sel = [r for r in rows if r["dataset"] == dataset and r["model"] == model]
            if not sel:
                continue
            means = np.array([r["lpips_delta_mean"] for r in sel])
            st = stats.ttest_1samp(means, 0.0)
            summary_rows.append({
                "dataset": dataset,
                "model": model,
                "n_seeds": len(sel),
                "lpips_delta_mean": float(means.mean()),
                "lpips_delta_sd": float(means.std(ddof=1)),
                "seed_level_p": float(st.pvalue),
                "n_cells_negative": int((means < 0).sum()),
                "images_improved_range":
                    f"{min(r['n_images_perceptually_improved'] for r in sel)}"
                    f"-{max(r['n_images_perceptually_improved'] for r in sel)}",
                "psnr_drop_db": float(np.mean([r["psnr_drop_db"] for r in sel])),
                "ssim_drop": float(np.mean([r["ssim_drop"] for r in sel])),
            })

    urban = [r for r in rows if r["dataset"] == "Urban100"]
    n_neg = sum(1 for r in urban if r["lpips_delta_mean"] < 0)
    n_sig_neg = sum(1 for r in urban
                    if r["lpips_delta_mean"] < 0 and r["p_wilcoxon_holm"] < 0.05)
    n_sig_pos = sum(1 for r in urban
                    if r["lpips_delta_mean"] > 0 and r["p_wilcoxon_holm"] < 0.05)
    all_psnr_lost = all(r["psnr_drop_db"] > 0 for r in rows)
    all_ssim_lost = all(r["ssim_drop"] > 0 for r in rows)

    # The direction of the perceptual effect is ordered by the graph, so the
    # correlation of the cell's LPIPS change with its own error floor is the
    # quantity that links this section to the floor model.
    eps = np.array([cio.mse_from_psnr(cells[(r['dataset'], r['model'], r['seed'])]["int8_psnr"])
                    - cio.mse_from_psnr(cells[(r['dataset'], r['model'], r['seed'])]["fp32_psnr"])
                    for r in urban])
    dlp = np.array([r["lpips_delta_mean"] for r in urban])
    rho = stats.spearmanr(eps, dlp)

    cio.write_csv(
        os.path.join(out_dir, "perceptual_sign_reversal.csv"),
        ["dataset", "model", "seed", "n_images", "lpips_delta_mean",
         "n_images_perceptually_improved", "effect_size_dz", "p_t_holm",
         "p_wilcoxon_holm", "psnr_drop_db", "ssim_drop"],
        [[r["dataset"], r["model"], r["seed"], r["n_images"],
          f"{r['lpips_delta_mean']:+.6f}", r["n_images_perceptually_improved"],
          f"{r['effect_size_dz']:+.4f}", f"{r['p_t_holm']:.3e}",
          f"{r['p_wilcoxon_holm']:.3e}", f"{r['psnr_drop_db']:+.4f}",
          f"{r['ssim_drop']:+.6f}"] for r in rows],
    )
    cio.write_csv(
        os.path.join(out_dir, "perceptual_sign_reversal_summary.csv"),
        ["dataset", "model", "n_seeds", "lpips_delta_mean", "lpips_delta_sd",
         "seed_level_p", "n_cells_negative", "images_improved_range",
         "psnr_drop_db", "ssim_drop"],
        [[r["dataset"], r["model"], r["n_seeds"], f"{r['lpips_delta_mean']:+.6f}",
          f"{r['lpips_delta_sd']:.6f}", f"{r['seed_level_p']:.4f}",
          r["n_cells_negative"], r["images_improved_range"],
          f"{r['psnr_drop_db']:+.4f}", f"{r['ssim_drop']:+.6f}"]
         for r in summary_rows],
    )
    cio.write_json(os.path.join(out_dir, "perceptual_sign_reversal.json"), {
        "cells": rows,
        "per_model_summary": summary_rows,
        "urban100_cells_with_perceptual_improvement": n_neg,
        "urban100_cells_total": len(urban),
        "urban100_cells_improved_and_resolved_after_holm": n_sig_neg,
        "urban100_cells_degraded_and_resolved_after_holm": n_sig_pos,
        "every_cell_loses_psnr": all_psnr_lost,
        "every_cell_loses_ssim": all_ssim_lost,
        "urban100_spearman_eps_vs_lpips_delta": float(rho.statistic),
        "urban100_spearman_p": float(rho.pvalue),
    })

    print("image-level paired LPIPS difference, INT8 minus FP32 "
          "(negative = quantized graph perceptually preferred)")
    for r in rows:
        mark = "*" if r["p_wilcoxon_holm"] < 0.05 else " "
        print(f"  {r['dataset']:9s} {r['model']:11s} seed {r['seed']:4s} "
              f"n={r['n_images']:3d}  dLPIPS={r['lpips_delta_mean']:+.5f}  "
              f"improved {r['n_images_perceptually_improved']:3d}/{r['n_images']:<3d} "
              f"p_Holm={r['p_wilcoxon_holm']:.2e} {mark}")
    print(f"\nUrban100: {n_neg}/{len(urban)} cells perceptually improved by "
          f"quantization; {n_sig_neg} of them resolved after Holm correction, "
          f"{n_sig_pos} cells resolved in the degrading direction")
    print(f"every cell loses PSNR: {all_psnr_lost}; every cell loses SSIM: {all_ssim_lost}")
    print(f"Urban100 Spearman(eps, dLPIPS) = {rho.statistic:+.3f} (p={rho.pvalue:.2e})")
    print("\nper-model seed-level summary:")
    for r in summary_rows:
        print(f"  {r['dataset']:9s} {r['model']:11s} dLPIPS={r['lpips_delta_mean']:+.5f} "
              f"+-{r['lpips_delta_sd']:.5f} (n=3, p={r['seed_level_p']:.4f}) "
              f"improved on {r['images_improved_range']} images")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
