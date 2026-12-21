#!/usr/bin/env python3
"""How much of an FP32 architecture ranking survives INT8 conversion.

The central claim of the manuscript is that an architecture ranking obtained
in FP32 is not a safe basis for a mobile design decision. This script measures
that directly on the four fresh configurations under the locked protocol,
where FP32 and INT8 per-image quality are both available for the same
checkpoints, so nothing is confounded by protocol or training differences.

Three measurements are reported.

1. Rank agreement. Kendall tau and Spearman rho between the FP32 and the INT8
   ordering of the four configurations, computed on the 100-image set means.

2. Contrast survival. All six pairwise contrasts are tested twice, once in
   FP32 and once in INT8, as paired tests over the same 100 images, with
   Holm-Bonferroni control over the whole family of twelve tests. A contrast
   is classified as preserved, attenuated, annihilated or reversed by
   comparing the sign and the significance of its FP32 and INT8 forms.

3. Per-image preference flips. For each pair, the fraction of individual
   images whose preferred model changes between FP32 and INT8. This separates
   a mean-level reversal driven by a few images from one that reflects a broad
   change of preference across content.

Usage:
    python3 analysis/ranking_inversion.py <project_root> <output_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

ALPHA = 0.05
PAIRS = [
    ("B1", "B2"),
    ("B1", "Baseline"),
    ("B1", "GlobalSkip"),
    ("B2", "Baseline"),
    ("B2", "GlobalSkip"),
    ("GlobalSkip", "Baseline"),
]


def paired(a_vals, b_vals):
    diff = a_vals - b_vals
    n = diff.size
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(1.0 - ALPHA / 2.0, n - 1)
    t_p = float(stats.ttest_rel(a_vals, b_vals).pvalue)
    w_p = 1.0 if np.allclose(diff, 0) else float(stats.wilcoxon(diff).pvalue)
    return {
        "n_images": int(n),
        "mean_difference_db": float(diff.mean()),
        "sd_db": sd,
        "ci95_low_db": float(diff.mean() - tcrit * se),
        "ci95_high_db": float(diff.mean() + tcrit * se),
        "cohens_dz": float(diff.mean() / sd) if sd else float("nan"),
        "paired_t_p_raw": t_p,
        "wilcoxon_p_raw": w_p,
        "images_favouring_a": int((diff > 0).sum()),
    }


def classify(fp32, int8):
    """Label what INT8 conversion did to one FP32 contrast."""
    sig_fp = fp32["paired_t_p_holm"] < ALPHA
    sig_i8 = int8["paired_t_p_holm"] < ALPHA
    same_sign = np.sign(fp32["mean_difference_db"]) == np.sign(int8["mean_difference_db"])
    if not sig_fp and not sig_i8:
        return "unresolved in both"
    if sig_fp and not sig_i8:
        return "reversed in sign, lost significance" if not same_sign else "annihilated"
    if not sig_fp and sig_i8:
        return "created by quantization"
    if not same_sign:
        return "reversed and significant both ways"
    ratio = abs(int8["mean_difference_db"]) / abs(fp32["mean_difference_db"])
    return "amplified" if ratio > 1.0 else "preserved, attenuated"


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    data = io.load_div2k_per_image(root)

    # ---------------- 1. rank agreement of the four-model ordering ----------
    fp32_mean = {m: float(data[m]["fp32_psnr"].mean()) for m in io.MODEL_ORDER}
    int8_mean = {m: float(data[m]["int8_psnr"].mean()) for m in io.MODEL_ORDER}
    fv = [fp32_mean[m] for m in io.MODEL_ORDER]
    iv = [int8_mean[m] for m in io.MODEL_ORDER]
    tau = float(stats.kendalltau(fv, iv).statistic)
    rho = float(stats.spearmanr(fv, iv).statistic)
    fp32_order = sorted(io.MODEL_ORDER, key=lambda m: -fp32_mean[m])
    int8_order = sorted(io.MODEL_ORDER, key=lambda m: -int8_mean[m])
    rank_change = {m: (fp32_order.index(m) + 1, int8_order.index(m) + 1)
                   for m in io.MODEL_ORDER}

    # ---------------- 2. contrast survival ---------------------------------
    rows = []
    for a, b in PAIRS:
        for precision, key in (("FP32", "fp32_psnr"), ("INT8", "int8_psnr")):
            rec = paired(data[a][key], data[b][key])
            rec.update({"pair": f"{a}-{b}", "model_a": a, "model_b": b,
                        "precision": precision})
            rows.append(rec)
    adj_t = io.holm([r["paired_t_p_raw"] for r in rows])
    adj_w = io.holm([r["wilcoxon_p_raw"] for r in rows])
    for r, at, aw in zip(rows, adj_t, adj_w):
        r["paired_t_p_holm"] = float(at)
        r["wilcoxon_p_holm"] = float(aw)

    contrasts = {}
    for a, b in PAIRS:
        fp32 = next(r for r in rows if r["pair"] == f"{a}-{b}" and r["precision"] == "FP32")
        int8 = next(r for r in rows if r["pair"] == f"{a}-{b}" and r["precision"] == "INT8")
        dfp = data[a]["fp32_psnr"] - data[b]["fp32_psnr"]
        dip = data[a]["int8_psnr"] - data[b]["int8_psnr"]
        flips = int(np.sum(np.sign(dfp) != np.sign(dip)))
        retained = (int8["mean_difference_db"] / fp32["mean_difference_db"]
                    if fp32["mean_difference_db"] else float("nan"))
        contrasts[f"{a}-{b}"] = {
            "fp32": fp32,
            "int8": int8,
            "signed_retention": float(retained),
            "image_preference_flips": flips,
            "image_preference_flip_rate": flips / dfp.size,
            "per_image_corr_fp32_vs_int8_difference": float(stats.pearsonr(dfp, dip).statistic),
            "verdict": classify(fp32, int8),
        }

    n_sig_fp32 = sum(1 for p in PAIRS
                     if contrasts[f"{p[0]}-{p[1]}"]["fp32"]["paired_t_p_holm"] < ALPHA)
    n_sig_int8 = sum(1 for p in PAIRS
                     if contrasts[f"{p[0]}-{p[1]}"]["int8"]["paired_t_p_holm"] < ALPHA)
    n_sign_change = sum(1 for p in PAIRS
                        if np.sign(contrasts[f"{p[0]}-{p[1]}"]["fp32"]["mean_difference_db"])
                        != np.sign(contrasts[f"{p[0]}-{p[1]}"]["int8"]["mean_difference_db"]))
    n_lost = sum(1 for p in PAIRS
                 if contrasts[f"{p[0]}-{p[1]}"]["fp32"]["paired_t_p_holm"] < ALPHA
                 and contrasts[f"{p[0]}-{p[1]}"]["int8"]["paired_t_p_holm"] >= ALPHA)

    result = {
        "protocol": {
            "dataset": "DIV2K validation 0801-0900, locked RGB fixed-720p protocol",
            "n_images": 100,
            "seed": 42,
            "multiplicity": "Holm-Bonferroni across all 12 tests (6 pairs x 2 precisions)",
            "alpha": ALPHA,
            "note": (
                "FP32 and INT8 values are the same checkpoints evaluated with the "
                "same quality code, so the comparison isolates the effect of "
                "post-training quantization."
            ),
        },
        "set_means": {"fp32_psnr_db": fp32_mean, "int8_psnr_db": int8_mean},
        "rank_agreement": {
            "kendall_tau": tau,
            "spearman_rho": rho,
            "fp32_order_best_first": fp32_order,
            "int8_order_best_first": int8_order,
            "rank_fp32_then_int8": rank_change,
        },
        "pairwise_contrasts": contrasts,
        "summary": {
            "pairs_tested": len(PAIRS),
            "significant_in_fp32": n_sig_fp32,
            "significant_in_int8": n_sig_int8,
            "sign_changes": n_sign_change,
            "significant_in_fp32_but_not_int8": n_lost,
            "max_image_preference_flip_rate": max(
                contrasts[f"{a}-{b}"]["image_preference_flip_rate"] for a, b in PAIRS),
        },
    }
    io.write_json(os.path.join(outdir, "ranking_inversion.json"), result)

    io.write_csv(
        os.path.join(outdir, "ranking_inversion.csv"),
        ["pair", "fp32_mean_db", "fp32_ci95_low", "fp32_ci95_high", "fp32_p_holm",
         "int8_mean_db", "int8_ci95_low", "int8_ci95_high", "int8_p_holm",
         "signed_retention", "image_flips_of_100", "verdict"],
        [[f"{a}-{b}",
          f"{contrasts[f'{a}-{b}']['fp32']['mean_difference_db']:+.4f}",
          f"{contrasts[f'{a}-{b}']['fp32']['ci95_low_db']:+.4f}",
          f"{contrasts[f'{a}-{b}']['fp32']['ci95_high_db']:+.4f}",
          f"{contrasts[f'{a}-{b}']['fp32']['paired_t_p_holm']:.3g}",
          f"{contrasts[f'{a}-{b}']['int8']['mean_difference_db']:+.4f}",
          f"{contrasts[f'{a}-{b}']['int8']['ci95_low_db']:+.4f}",
          f"{contrasts[f'{a}-{b}']['int8']['ci95_high_db']:+.4f}",
          f"{contrasts[f'{a}-{b}']['int8']['paired_t_p_holm']:.3g}",
          f"{contrasts[f'{a}-{b}']['signed_retention']:+.3f}",
          contrasts[f"{a}-{b}"]["image_preference_flips"],
          contrasts[f"{a}-{b}"]["verdict"]] for a, b in PAIRS])

    print("Four-model ordering under the locked protocol (n=100 images)")
    print(f"  FP32 best->worst: {fp32_order}")
    print(f"  INT8 best->worst: {int8_order}")
    print(f"  Kendall tau {tau:+.3f}   Spearman rho {rho:+.3f}")
    print("\nPairwise contrast survival (Holm over 12 tests)")
    for a, b in PAIRS:
        c = contrasts[f"{a}-{b}"]
        print(f"  {a}-{b:11s} FP32 {c['fp32']['mean_difference_db']:+.4f} dB "
              f"(p={c['fp32']['paired_t_p_holm']:.2g})  ->  "
              f"INT8 {c['int8']['mean_difference_db']:+.4f} dB "
              f"(p={c['int8']['paired_t_p_holm']:.2g})  "
              f"retention {c['signed_retention']:+.2f}  "
              f"flips {c['image_preference_flips']}/100  [{c['verdict']}]")
    s = result["summary"]
    print(f"\n  {s['significant_in_fp32']}/6 pairs significant in FP32, "
          f"{s['significant_in_int8']}/6 in INT8; {s['sign_changes']} sign changes; "
          f"{s['significant_in_fp32_but_not_int8']} lost significance; "
          f"max per-image flip rate {100 * s['max_image_preference_flip_rate']:.0f}%")


if __name__ == "__main__":
    main()
