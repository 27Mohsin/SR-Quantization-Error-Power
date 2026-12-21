#!/usr/bin/env python3
"""Image-level paired significance tests for the fresh controlled comparisons.

Complements the seed-level (n=3) intervals reported in the manuscripts by
testing the same contrasts across the 100 DIV2K validation images
(0801-0900) of the locked RGB protocol, where n=100 paired observations.

Seed-level and image-level uncertainties answer different questions:
  * seed-level  -> would a retrained model reproduce this difference?
  * image-level -> is the difference consistent across the evaluation content?
Both are reported; neither replaces the other.

Both quality metrics that the locked protocol records are tested, PSNR and
SSIM, for the two primary contrasts and for their quantization loss, giving
eight contrasts in one family. Family-wise error is controlled with
Holm-Bonferroni across all eight. Paired t-tests and Wilcoxon signed-rank
tests are both reported because the per-image differences are not guaranteed
to be normal.

Usage:
    python3 -I image_level_paired_tests.py <project_root> <output_dir>
"""

import csv
import json
import os
import sys

import numpy as np
from scipy import stats

# (label, directory, file stem) for each model in the two fresh pairs.
MODELS = {
    "B1": ("01_fresh_depth_b1_vs_b2", "B1"),
    "B2": ("01_fresh_depth_b1_vs_b2", "B2"),
    "Baseline": ("02_fresh_global_skip_vs_baseline", "baseline"),
    "GlobalSkip": ("02_fresh_global_skip_vs_baseline", "skip"),
}

# Primary contrasts: (name, model A, model B, metric, unit)
CONTRASTS = [
    ("B1-B2 INT8 PSNR", "B1", "B2", "int8_psnr", "dB"),
    ("GlobalSkip-Baseline INT8 PSNR", "GlobalSkip", "Baseline", "int8_psnr", "dB"),
    ("B1-B2 PTQ drop", "B1", "B2", "ptq_drop", "dB"),
    ("GlobalSkip-Baseline PTQ drop", "GlobalSkip", "Baseline", "ptq_drop", "dB"),
    ("B1-B2 INT8 SSIM", "B1", "B2", "int8_ssim", "SSIM"),
    ("GlobalSkip-Baseline INT8 SSIM", "GlobalSkip", "Baseline", "int8_ssim", "SSIM"),
    ("B1-B2 SSIM PTQ drop", "B1", "B2", "ssim_ptq_drop", "SSIM"),
    ("GlobalSkip-Baseline SSIM PTQ drop", "GlobalSkip", "Baseline", "ssim_ptq_drop", "SSIM"),
]


# The archived evaluation CSVs use two different column spellings.
PSNR_KEYS = ("rgb_psnr_db", "psnr_rgb", "psnr_db", "psnr")
SSIM_KEYS = ("rgb_ssim", "ssim_rgb", "ssim")


def _pick(fieldnames, candidates, path):
    for key in candidates:
        if key in fieldnames:
            return key
    raise SystemExit(f"{path}: no column among {candidates} in {fieldnames}")


def read_eval_csv(path):
    """Return {image_id: (psnr, ssim)} from one evaluation CSV."""
    out = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        pk = _pick(reader.fieldnames, PSNR_KEYS, path)
        sk = _pick(reader.fieldnames, SSIM_KEYS, path)
        for row in reader:
            out[row["image_id"]] = (float(row[pk]), float(row[sk]))
    return out


def load_models(root):
    """Load aligned per-image FP32/INT8 PSNR for every model."""
    data = {}
    for label, (subdir, stem) in MODELS.items():
        base = os.path.join(root, "reproducibility_package", subdir, "evaluation")
        fp32 = read_eval_csv(os.path.join(base, f"{stem}_eval_div2k_100_fp32.csv"))
        int8 = read_eval_csv(os.path.join(base, f"{stem}_eval_div2k_100_int8.csv"))
        ids = sorted(set(fp32) & set(int8))
        if len(ids) != 100:
            raise SystemExit(f"{label}: expected 100 paired images, got {len(ids)}")
        data[label] = {
            "image_ids": ids,
            "fp32_psnr": np.array([fp32[i][0] for i in ids]),
            "int8_psnr": np.array([int8[i][0] for i in ids]),
            "fp32_ssim": np.array([fp32[i][1] for i in ids]),
            "int8_ssim": np.array([int8[i][1] for i in ids]),
        }
        data[label]["ptq_drop"] = data[label]["fp32_psnr"] - data[label]["int8_psnr"]
        data[label]["ssim_ptq_drop"] = data[label]["fp32_ssim"] - data[label]["int8_ssim"]
    return data


def paired_report(diff):
    """Paired statistics for one vector of per-image differences."""
    n = diff.size
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    t_stat, t_p = stats.ttest_rel(diff, np.zeros(n))
    # Wilcoxon is undefined when every difference is zero.
    if np.allclose(diff, 0):
        w_stat, w_p = float("nan"), 1.0
    else:
        w_stat, w_p = stats.wilcoxon(diff)
    return {
        "n_images": int(n),
        "mean_difference_db": mean,
        "sd_db": sd,
        "se_db": float(se),
        "ci95_low_db": float(mean - tcrit * se),
        "ci95_high_db": float(mean + tcrit * se),
        "cohens_dz": float(mean / sd) if sd else float("nan"),
        "paired_t_stat": float(t_stat),
        "paired_t_p_raw": float(t_p),
        "wilcoxon_stat": float(w_stat),
        "wilcoxon_p_raw": float(w_p),
        "n_images_favouring_a": int((diff > 0).sum()),
        "n_images_favouring_b": int((diff < 0).sum()),
    }


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, order preserved."""
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running = max(running, val)
        adjusted[idx] = min(1.0, running)
    return adjusted


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    data = load_models(root)

    # Per-model PTQ drop, tested against zero.
    per_model = {}
    for label, d in data.items():
        rep = paired_report(d["ptq_drop"])
        rep["mean_fp32_psnr_db"] = float(d["fp32_psnr"].mean())
        rep["mean_int8_psnr_db"] = float(d["int8_psnr"].mean())
        per_model[label] = rep

    # Primary between-model contrasts.
    contrasts = {}
    for name, a, b, metric, unit in CONTRASTS:
        diff = data[a][metric] - data[b][metric]
        contrasts[name] = paired_report(diff)
        contrasts[name]["model_a"] = a
        contrasts[name]["model_b"] = b
        contrasts[name]["metric"] = metric
        contrasts[name]["unit"] = unit

    names = [c[0] for c in CONTRASTS]
    for key in ("paired_t_p_raw", "wilcoxon_p_raw"):
        adj = holm(np.array([contrasts[n][key] for n in names]))
        tag = "paired_t_p_holm" if key == "paired_t_p_raw" else "wilcoxon_p_holm"
        for n, v in zip(names, adj):
            contrasts[n][tag] = float(v)

    result = {
        "protocol": {
            "dataset": "DIV2K validation 0801-0900, locked RGB full-frame 3x protocol",
            "n_images": 100,
            "seed": 42,
            "unit_of_analysis": "image",
            "note": (
                "Image-level tests describe consistency across evaluation "
                "content for the seed-42 checkpoints. They do not describe "
                "variability across independently trained seeds, which is "
                "reported separately as seed-level intervals (n=3)."
            ),
            "multiplicity": "Holm-Bonferroni across the eight primary contrasts (PSNR and SSIM)",
            "alpha": 0.05,
        },
        "per_model_ptq_drop": per_model,
        "primary_contrasts": contrasts,
    }

    with open(os.path.join(outdir, "image_level_paired_tests.json"), "w") as fh:
        json.dump(result, fh, indent=2)

    with open(os.path.join(outdir, "image_level_paired_tests.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "contrast", "unit", "n_images", "mean_difference", "ci95_low",
            "ci95_high", "cohens_dz", "paired_t_p_raw", "paired_t_p_holm",
            "wilcoxon_p_raw", "wilcoxon_p_holm", "images_favouring_a",
            "images_favouring_b",
        ])
        for n in names:
            c = contrasts[n]
            w.writerow([
                n, c["unit"], c["n_images"], f"{c['mean_difference_db']:.6g}",
                f"{c['ci95_low_db']:.6g}", f"{c['ci95_high_db']:.6g}",
                f"{c['cohens_dz']:.4f}", f"{c['paired_t_p_raw']:.6g}",
                f"{c['paired_t_p_holm']:.6g}", f"{c['wilcoxon_p_raw']:.6g}",
                f"{c['wilcoxon_p_holm']:.6g}", c["n_images_favouring_a"],
                c["n_images_favouring_b"],
            ])

    # Console summary.
    print("Per-model INT8 quantization drop (FP32 - INT8), per-image, n=100")
    for label in ("B1", "B2", "Baseline", "GlobalSkip"):
        r = per_model[label]
        print(f"  {label:11s} mean {r['mean_difference_db']:+.4f} dB  "
              f"95% CI [{r['ci95_low_db']:+.4f}, {r['ci95_high_db']:+.4f}]  "
              f"d_z {r['cohens_dz']:+.2f}  t p={r['paired_t_p_raw']:.3g}")
    print("\nPrimary contrasts (A - B), Holm-adjusted across eight tests")
    for n in names:
        c = contrasts[n]
        print(f"  {n:34s} {c['mean_difference_db']:+.6f} {c['unit']:4s} "
              f"95% CI [{c['ci95_low_db']:+.6f}, {c['ci95_high_db']:+.6f}]  "
              f"d_z {c['cohens_dz']:+.2f}  "
              f"t p_holm={c['paired_t_p_holm']:.3g}  "
              f"W p_holm={c['wilcoxon_p_holm']:.3g}  "
              f"({c['n_images_favouring_a']}/{c['n_images_favouring_b']} images)")


if __name__ == "__main__":
    main()
