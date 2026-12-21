#!/usr/bin/env python3
"""Is the error floor a PSNR parameter or a property of the quantized graph?

Three questions are answered from the shipped cross-dataset records, and none
of them needs a measurement the package does not already contain.

1. *Ordering.* The manuscript shows that epsilon orders the four fresh
   configurations identically on three evaluation sets in PSNR. Each of those
   sets also carries SSIM and LPIPS-Alex at three seeds. If epsilon describes
   the graph rather than the PSNR scale, the same ordering should appear in
   every (evaluation set, metric) pair. Eight such orderings are available.

2. *Screening.* A candidate screen is only useful if it predicts the deployed
   ordering of models it was not fitted on. Two screens are compared on exactly
   the same held-out cells: ranking by epsilon measured on the locked DIV2K
   images alone, and ranking by an FP32 evaluation run on the held-out set
   itself. Agreement is reported as Kendall's tau against the measured INT8
   ordering, per set and per metric.

3. *Variance.* "Protocol-invariant" is a claim about variance, so it is
   measured as one. The log of each quantity is decomposed over the
   4 graphs x 3 evaluation sets grid into a graph term, an evaluation-set term
   and a residual, for the dB loss and for epsilon.

Usage:  python3 -I analysis/metric_invariance.py <project_root> <out_dir>
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Metrics of a cell, with the direction in which the quantity is better.
QUALITY_METRICS = [
    ("psnr", "INT8 PSNR", "int8_psnr", "high"),
    ("ssim", "INT8 SSIM", "int8_ssim", "high"),
    ("lpips", "INT8 LPIPS", "int8_lpips", "low"),
]
FP32_METRICS = [
    ("psnr", "FP32 PSNR", "fp32_psnr", "high"),
    ("ssim", "FP32 SSIM", "fp32_ssim", "high"),
    ("lpips", "FP32 LPIPS", "fp32_lpips", "low"),
]
LOSS_METRICS = [
    ("eps", "eps", "eps"),
    ("psnr_drop", "PSNR loss (dB)", "psnr_drop"),
    ("ssim_drop", "SSIM loss", "ssim_drop"),
    ("lpips_drop", "LPIPS loss", "lpips_drop"),
]


def seed_means(cells, dataset, key):
    """Mean over the three seeds of one quantity, per model."""
    out = {}
    for model in cio.MODEL_ORDER:
        vals = [c[key] for c in cells
                if c["dataset"] == dataset and c["model"] == model]
        out[model] = float(np.mean(vals))
    return out


def ordering(means, better):
    """Labels ordered best first for 'high', smallest first for 'low'."""
    return sorted(means, key=means.get, reverse=(better == "high"))


def two_way_log_decomposition(matrix):
    """Share of the variance of log(matrix) carried by rows, columns, residual."""
    logm = np.log(np.asarray(matrix, dtype=float))
    grand = logm.mean()
    row = logm.mean(axis=1, keepdims=True)
    col = logm.mean(axis=0, keepdims=True)
    ss_total = float(np.sum((logm - grand) ** 2))
    ss_row = float(logm.shape[1] * np.sum((row - grand) ** 2))
    ss_col = float(logm.shape[0] * np.sum((col - grand) ** 2))
    ss_res = float(np.sum((logm - row - col + grand) ** 2))
    return {
        "graph_share": ss_row / ss_total,
        "eval_set_share": ss_col / ss_total,
        "residual_share": ss_res / ss_total,
        "ss_total": ss_total,
    }


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cells = cio.load_per_seed_quality(root)
    eps_div2k = cio.load_div2k_eps_moment(root)

    # ---------------- 1. ordering agreement ----------------
    # Reference: the epsilon ordering measured on the locked DIV2K images only,
    # ascending, i.e. least to most quantization-sensitive.
    reference = sorted(eps_div2k, key=eps_div2k.get)

    ordering_rows = []
    n_match = 0
    for dataset in cio.CROSS_SETS:
        for _, label, key in [(a, b, c) for a, b, c in LOSS_METRICS]:
            means = seed_means(cells, dataset, key)
            order = ordering(means, "low")        # less loss is less sensitive
            match = order == reference
            n_match += int(match)
            ordering_rows.append({
                "dataset": dataset,
                "quantity": label,
                "ordering": "|".join(order),
                "matches_div2k_eps_ordering": match,
                "kendall_tau_vs_reference": cio.kendall_tau_of_orderings(order, reference),
                "means": [means[m] for m in order],
            })

    # ---------------- 2. screening ----------------
    screen_rows = []
    for dataset in cio.CROSS_SETS:
        for _, label, key, better in QUALITY_METRICS:
            deployed = ordering(seed_means(cells, dataset, key), better)
            fp32_key = dict((m[0], m[2]) for m in FP32_METRICS)[_]
            fp32_better = dict((m[0], m[3]) for m in FP32_METRICS)[_]
            fp32_order = ordering(seed_means(cells, dataset, fp32_key), fp32_better)
            screen_rows.append({
                "dataset": dataset,
                "metric": label,
                "deployed_ordering": "|".join(deployed),
                "eps_screen_ordering": "|".join(reference),
                "fp32_screen_ordering": "|".join(fp32_order),
                "tau_eps_screen": cio.kendall_tau_of_orderings(reference, deployed),
                "tau_fp32_screen": cio.kendall_tau_of_orderings(fp32_order, deployed),
            })

    # Calibrating the screen on ten images rather than a hundred must not change
    # the ordering it produces, or the screen is not a ten-image screen.
    per_image = cio.load_div2k_per_image(root)
    rng = np.random.default_rng(20261204)
    n_draws = 2000
    agree = 0
    for _ in range(n_draws):
        idx = rng.choice(100, size=10, replace=False)
        eps10 = {}
        for model, d in per_image.items():
            fp32 = d["fp32_psnr"][idx].mean()
            int8 = d["int8_psnr"][idx].mean()
            eps10[model] = float(cio.mse_from_psnr(int8) - cio.mse_from_psnr(fp32))
        agree += int(sorted(eps10, key=eps10.get) == reference)
    calib10_agreement = agree / n_draws

    # ---------------- 3. variance decomposition ----------------
    models = ["B1", "B2", "GlobalSkip", "Baseline"]
    eps_grid = np.zeros((len(models), len(cio.EVAL_SETS)))
    drop_grid = np.zeros_like(eps_grid)
    for i, model in enumerate(models):
        for j, dataset in enumerate(cio.EVAL_SETS):
            if dataset == "DIV2K":
                d = per_image[model]
                fp32 = float(d["fp32_psnr"].mean())
                int8 = float(d["int8_psnr"].mean())
            else:
                means = seed_means(cells, dataset, "fp32_psnr")
                fp32 = means[model]
                int8 = seed_means(cells, dataset, "int8_psnr")[model]
            eps_grid[i, j] = cio.mse_from_psnr(int8) - cio.mse_from_psnr(fp32)
            drop_grid[i, j] = fp32 - int8
    var_eps = two_way_log_decomposition(eps_grid)
    var_drop = two_way_log_decomposition(drop_grid)

    # ---------------- outputs ----------------
    cio.write_csv(
        os.path.join(out_dir, "metric_invariance_orderings.csv"),
        ["dataset", "quantity", "ordering", "matches_div2k_eps_ordering",
         "kendall_tau_vs_reference"],
        [[r["dataset"], r["quantity"], r["ordering"],
          int(r["matches_div2k_eps_ordering"]),
          f"{r['kendall_tau_vs_reference']:.4f}"] for r in ordering_rows],
    )
    cio.write_csv(
        os.path.join(out_dir, "screen_agreement.csv"),
        ["dataset", "metric", "deployed_ordering", "eps_screen_ordering",
         "fp32_screen_ordering", "tau_eps_screen", "tau_fp32_screen"],
        [[r["dataset"], r["metric"], r["deployed_ordering"],
          r["eps_screen_ordering"], r["fp32_screen_ordering"],
          f"{r['tau_eps_screen']:+.4f}", f"{r['tau_fp32_screen']:+.4f}"]
         for r in screen_rows],
    )
    cio.write_csv(
        os.path.join(out_dir, "eps_variance_components.csv"),
        ["quantity", "graph_share", "eval_set_share", "residual_share",
         "decomposition"],
        [["log eps", f"{var_eps['graph_share']:.4f}",
          f"{var_eps['eval_set_share']:.4f}", f"{var_eps['residual_share']:.4f}",
          "two-way, seeds pooled; the paper reports eps_variance_three_way.csv"],
         ["log PTQ loss (dB)", f"{var_drop['graph_share']:.4f}",
          f"{var_drop['eval_set_share']:.4f}", f"{var_drop['residual_share']:.4f}",
          "two-way, seeds pooled; the paper reports eps_variance_three_way.csv"]],
    )

    n_tau1 = sum(1 for r in screen_rows if r["tau_eps_screen"] == 1.0)
    summary = {
        "reference_eps_ordering_div2k": reference,
        "div2k_eps": eps_div2k,
        "n_orderings_tested": len(ordering_rows),
        "n_orderings_matching_reference": n_match,
        "chance_probability_of_further_exact_matches":
            (1.0 / 24.0) ** max(0, n_match - 1),
        "orderings": ordering_rows,
        "screen": screen_rows,
        "n_screen_cells": len(screen_rows),
        "n_eps_screen_tau_equals_one": n_tau1,
        "mean_tau_eps_screen": float(np.mean([r["tau_eps_screen"] for r in screen_rows])),
        "mean_tau_fp32_screen": float(np.mean([r["tau_fp32_screen"] for r in screen_rows])),
        "worst_tau_fp32_screen": float(np.min([r["tau_fp32_screen"] for r in screen_rows])),
        "ten_image_calibration_ordering_agreement": calib10_agreement,
        "ten_image_calibration_draws": n_draws,
        # A TWO-way decomposition (graph, evaluation set), computed on set-level
        # means with the seeds pooled. It is a by-product of the ordering work
        # here and is NOT the decomposition the paper reports: Table II of the
        # paper and the abstract read the THREE-way decomposition (graph,
        # evaluation set, seed) over all 36 cells with nothing averaged, in
        # results/eps_reproducibility.json :: variance_three_way and
        # results/eps_variance_three_way.csv. Pooling the seeds moves variance
        # that belongs to the retraining into the graph term, so the graph
        # shares below are the larger of the two and must not be quoted beside
        # or in place of the paper's.
        "variance_components": {
            "decomposition": "two-way (graph, evaluation set), seeds pooled",
            "not_the_paper_s_decomposition":
                "Table II of the paper reports the three-way decomposition in "
                "eps_reproducibility.json :: variance_three_way (log eps 64.8% "
                "on the graph, log dB loss 17.2%); do not compare these shares "
                "with those",
            "log_eps": var_eps,
            "log_drop_db": var_drop,
        },
    }
    cio.write_json(os.path.join(out_dir, "metric_invariance.json"), summary)

    print(f"reference epsilon ordering (DIV2K, least sensitive first): {reference}")
    print(f"orderings identical to it: {n_match}/{len(ordering_rows)} "
          f"(chance {summary['chance_probability_of_further_exact_matches']:.2e})")
    for r in ordering_rows:
        print(f"  {r['dataset']:9s} {r['quantity']:15s} -> {r['ordering']}")
    print(f"\nscreening, {len(screen_rows)} held-out (set, metric) cells:")
    for r in screen_rows:
        print(f"  {r['dataset']:9s} {r['metric']:10s} "
              f"tau(eps)={r['tau_eps_screen']:+.2f}  tau(FP32)={r['tau_fp32_screen']:+.2f}")
    print(f"  eps screen at tau=+1.00 in {n_tau1}/{len(screen_rows)}; "
          f"mean tau {summary['mean_tau_eps_screen']:+.3f} against "
          f"{summary['mean_tau_fp32_screen']:+.3f} for the FP32 screen")
    print(f"  ten-image calibration reproduces the ordering in "
          f"{calib10_agreement*100:.1f}% of {n_draws} random draws")
    print("\ntwo-way variance of the log quantity over 4 graphs x 3 evaluation "
          "sets, seeds pooled\n(NOT the paper's Table II, which is the "
          "three-way decomposition in eps_reproducibility.json):")
    for name, v in (("eps", var_eps), ("PTQ loss (dB)", var_drop)):
        print(f"  {name:14s} graph {v['graph_share']*100:5.1f}%  "
              f"eval set {v['eval_set_share']*100:5.1f}%  "
              f"residual {v['residual_share']*100:5.1f}%")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
