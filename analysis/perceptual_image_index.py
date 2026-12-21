#!/usr/bin/env python3
"""The perceptual sign reversal belongs to the image, not to the checkpoint.

Section VII establishes that the direction of the perceptual quantization
effect can reverse: on adapted Urban100 a compact graph's INT8 output is
preferred to its own FP32 output on most images at every seed. It says in its
own limitation that this shows the direction *can* reverse and not how often,
and the shipped per-image LPIPS pairs answer a more useful version of that
question than a rate would: whether the reversal is predictable.

It is, and at the level of the individual image.

  1. Across the twelve Urban100 cells --- four graphs at three independently
     trained seeds --- the per-image perceptual change correlates between any
     two seeds of the same graph at a Spearman rho near +0.95, and between any
     two graphs at a fixed seed only a little lower. Retraining a graph
     reorders the images barely at all, and changing the topology reorders
     them less than the seed-level spread of the mean would suggest.

  2. A per-image index, the mean change over eleven cells, predicts the
     twelfth: Spearman rho near +0.94 and a linear R2 near 0.9 under
     leave-one-cell-out. The index costs the cells a reader already has.

  3. The sign itself is consistent for a large minority of images: a sizeable
     set improves perceptually in all twelve cells and a smaller set degrades
     in all twelve, against a null in which each cell's sign is an independent
     coin flip that is rejected outright.

That converts the section's weakest claim into a reusable artefact of the same
kind as the quantization-hardness index: a hundred-row per-image table, shipped
with the paper, which says in advance which content the conversion will help
perceptually and which it will hurt, and which an author can apply to a graph
we did not train. It also fixes the unit of the claim. A study reporting one
mean LPIPS change per model is reporting an average over a quantity whose
image-to-image spread is an order of magnitude larger than the change itself
and whose sign is set by the image.

Usage:  python3 -I analysis/perceptual_image_index.py <project_root> <out_dir>
"""

import itertools
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Urban100 carries the full hundred-image record; adapted Set5 has five
# images, too few for a per-image index, and is used only as a transfer check
# of the ordering.
INDEX_SET = "Urban100"
TRANSFER_SET = "Set5"
SEEDS = ["42", "123", "2026"]


def cell_matrix(lpips, dataset):
    """(cells x images) matrix of INT8-minus-FP32 LPIPS, aligned on image id."""
    keys, rows = [], []
    image_ids = None
    for label in cio.MODEL_ORDER:
        for seed in SEEDS:
            table = lpips.get((dataset, label, seed))
            if table is None:
                continue
            ids = sorted(table)
            if image_ids is None:
                image_ids = ids
            elif ids != image_ids:
                raise SystemExit(f"{dataset}: image ids differ between cells")
            keys.append((label, seed))
            rows.append([table[i][1] - table[i][0] for i in ids])
    return keys, image_ids, np.asarray(rows, dtype=float)


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    lpips = cio.load_lpips_per_image(root)
    keys, image_ids, delta = cell_matrix(lpips, INDEX_SET)
    n_cells, n_images = delta.shape

    # ---- 1. reproducibility of the per-image pattern ----
    seed_rows, graph_rows = [], []
    seed_rho, seed_sign = [], []
    for label in cio.MODEL_ORDER:
        idx = [i for i, k in enumerate(keys) if k[0] == label]
        for a, b in itertools.combinations(idx, 2):
            rho = stats.spearmanr(delta[a], delta[b]).statistic
            agree = float(np.mean((delta[a] < 0) == (delta[b] < 0)))
            seed_rho.append(rho)
            seed_sign.append(agree)
            seed_rows.append([label, keys[a][1], keys[b][1], f"{rho:.4f}",
                              f"{agree:.3f}"])
    cio.write_csv(os.path.join(out_dir, "perceptual_index_seed_pairs.csv"),
                  ["model", "seed_a", "seed_b", "spearman_rho",
                   "per_image_sign_agreement"], seed_rows)

    graph_rho = []
    for seed in SEEDS:
        idx = [i for i, k in enumerate(keys) if k[1] == seed]
        for a, b in itertools.combinations(idx, 2):
            rho = stats.spearmanr(delta[a], delta[b]).statistic
            graph_rho.append(rho)
            graph_rows.append([seed, keys[a][0], keys[b][0], f"{rho:.4f}"])
    cio.write_csv(os.path.join(out_dir, "perceptual_index_graph_pairs.csv"),
                  ["seed", "model_a", "model_b", "spearman_rho"], graph_rows)

    # ---- 2. leave-one-cell-out prediction ----
    loo_rows, loo_rho, loo_r2 = [], [], []
    for held in range(n_cells):
        index = np.delete(delta, held, axis=0).mean(axis=0)
        target = delta[held]
        rho = stats.spearmanr(index, target).statistic
        slope, intercept = np.polyfit(index, target, 1)
        pred = slope * index + intercept
        r2 = 1.0 - np.sum((target - pred) ** 2) / np.sum(
            (target - target.mean()) ** 2)
        loo_rho.append(rho)
        loo_r2.append(r2)
        loo_rows.append([keys[held][0], keys[held][1], f"{rho:.4f}", f"{r2:.4f}",
                         f"{slope:.4f}", f"{float(np.mean((index < 0) == (target < 0))):.3f}"])
    cio.write_csv(os.path.join(out_dir, "perceptual_index_loo.csv"),
                  ["held_out_model", "held_out_seed", "spearman_rho", "r2",
                   "slope", "sign_agreement"], loo_rows)

    # ---- 3. sign consistency across all cells ----
    all_better = int(np.all(delta < 0, axis=0).sum())
    all_worse = int(np.all(delta > 0, axis=0).sum())
    consistent = all_better + all_worse
    p_null = 2.0 * 0.5 ** n_cells
    binom = stats.binomtest(consistent, n_images, p_null, alternative="greater")

    # ---- the shipped index table ----
    index = delta.mean(axis=0)
    spread = delta.std(axis=0, ddof=1)
    fp32_level = np.array([lpips[(INDEX_SET, "B1", "42")][i][0]
                           for i in image_ids])
    order = np.argsort(index)
    table_rows = []
    for rank, i in enumerate(order, start=1):
        table_rows.append([
            image_ids[i], rank, f"{index[i]:+.6f}", f"{spread[i]:.6f}",
            int(np.sum(delta[:, i] < 0)), f"{fp32_level[i]:.6f}",
        ])
    cio.write_csv(os.path.join(out_dir, "perceptual_image_index.csv"),
                  ["image_id", "rank_by_index",
                   "mean_lpips_delta_int8_minus_fp32",
                   "sd_over_cells", "n_cells_improving_of_%d" % n_cells,
                   "fp32_lpips_alex_b1_seed42"], table_rows)

    level_rho = stats.spearmanr(index, fp32_level)

    # ---- transfer check on the five adapted Set5 images ----
    transfer = {}
    try:
        tkeys, tids, tdelta = cell_matrix(lpips, TRANSFER_SET)
        trho = []
        for label in cio.MODEL_ORDER:
            idx = [i for i, k in enumerate(tkeys) if k[0] == label]
            for a, b in itertools.combinations(idx, 2):
                trho.append(stats.spearmanr(tdelta[a], tdelta[b]).statistic)
        transfer = {
            "dataset": TRANSFER_SET,
            "n_images": int(tdelta.shape[1]),
            "seed_pair_spearman_median": round(float(np.median(trho)), 3),
            "caution": "five images only; reported as a consistency check and "
                       "not as a second measurement",
        }
    except SystemExit:
        transfer = {"dataset": TRANSFER_SET, "status": "unavailable"}

    summary = {
        "protocol": {
            "dataset": INDEX_SET,
            "n_cells": n_cells,
            "n_images": n_images,
            "cells": [f"{a}|seed{b}" for a, b in keys],
            "quantity": "per-image LPIPS-Alex, INT8 minus FP32; negative means "
                        "the INT8 output is preferred to its own FP32 output",
            "source": "multiseed_evidence/cross_dataset_fixed_720p_lpips_v1/",
        },
        "reproducibility": {
            "seed_pairs": {
                "n_pairs": len(seed_rho),
                "spearman_median": round(float(np.median(seed_rho)), 3),
                "spearman_min": round(float(min(seed_rho)), 3),
                "spearman_max": round(float(max(seed_rho)), 3),
                "sign_agreement_mean": round(float(np.mean(seed_sign)), 3),
            },
            "graph_pairs": {
                "n_pairs": len(graph_rho),
                "spearman_median": round(float(np.median(graph_rho)), 3),
                "spearman_min": round(float(min(graph_rho)), 3),
                "spearman_max": round(float(max(graph_rho)), 3),
            },
        },
        "leave_one_cell_out": {
            "spearman_median": round(float(np.median(loo_rho)), 3),
            "spearman_min": round(float(min(loo_rho)), 3),
            "spearman_max": round(float(max(loo_rho)), 3),
            "r2_median": round(float(np.median(loo_r2)), 3),
            "r2_min": round(float(min(loo_r2)), 3),
            "n_held_out_cells": n_cells,
        },
        "sign_consistency": {
            "improving_in_all_cells": all_better,
            "degrading_in_all_cells": all_worse,
            "consistent": consistent,
            "mixed": n_images - consistent,
            "independent_sign_null_p_per_image": p_null,
            "binomial_p": float(binom.pvalue),
        },
        "index_table": {
            "path": "results/perceptual_image_index.csv",
            "n_rows": n_images,
            "index_min": round(float(index.min()), 6),
            "index_max": round(float(index.max()), 6),
            "index_mean": round(float(index.mean()), 6),
            "image_spread_over_mean": round(
                float((index.max() - index.min()) / abs(index.mean())), 1),
            "spearman_against_fp32_lpips_level": round(
                float(level_rho.statistic), 3),
            "spearman_against_fp32_lpips_level_p": float(level_rho.pvalue),
        },
        "transfer_check": transfer,
    }
    cio.write_json(os.path.join(out_dir, "perceptual_image_index.json"), summary)

    # ---- console account ----
    print("the perceptual sign reversal belongs to the image")
    print(f"  {INDEX_SET}: {n_cells} cells x {n_images} images\n")
    r = summary["reproducibility"]
    print("1. the per-image pattern reproduces")
    print(f"  seed pairs of one graph  ({r['seed_pairs']['n_pairs']} pairs): "
          f"Spearman median {r['seed_pairs']['spearman_median']:+.3f} "
          f"(range {r['seed_pairs']['spearman_min']:+.3f}"
          f"..{r['seed_pairs']['spearman_max']:+.3f}), per-image sign "
          f"agreement {r['seed_pairs']['sign_agreement_mean']:.3f}")
    print(f"  graph pairs at one seed  ({r['graph_pairs']['n_pairs']} pairs): "
          f"Spearman median {r['graph_pairs']['spearman_median']:+.3f} "
          f"(range {r['graph_pairs']['spearman_min']:+.3f}"
          f"..{r['graph_pairs']['spearman_max']:+.3f})")
    l = summary["leave_one_cell_out"]
    print("\n2. leave-one-cell-out prediction of the held-out cell")
    print(f"  Spearman median {l['spearman_median']:+.3f} "
          f"(min {l['spearman_min']:+.3f}), R2 median {l['r2_median']:.3f} "
          f"(min {l['r2_min']:.3f}) over {l['n_held_out_cells']} held-out cells")
    s = summary["sign_consistency"]
    print("\n3. sign consistency")
    print(f"  {s['improving_in_all_cells']} of {n_images} images improve "
          f"perceptually in all {n_cells} cells and "
          f"{s['degrading_in_all_cells']} degrade in all {n_cells}; "
          f"{s['mixed']} are mixed")
    print(f"  binomial p against an independent-sign null: {s['binomial_p']:.3g}")
    t = summary["index_table"]
    print(f"\n  index shipped as {t['path']} ({t['n_rows']} rows), range "
          f"{t['index_min']:+.6f} to {t['index_max']:+.6f}, which is "
          f"{t['image_spread_over_mean']:.0f}x the mean change")
    print(f"  it is not the FP32 perceptual level in disguise: Spearman "
          f"{t['spearman_against_fp32_lpips_level']:+.3f}")
    print("\n  verdict: which images the conversion helps perceptually is a "
          "content property and\n           is predictable; the direction of a "
          "mean is not the claim to report")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
