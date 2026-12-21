#!/usr/bin/env python3
"""Perceptual cost of post-training quantization, from the shipped LPIPS files.

The cross-dataset package carries per-image LPIPS-Alex values in FP32 and in
INT8 for all four fresh configurations on adapted Set5 and Urban100, at three
seeds. The manuscript previously used only the INT8 means. This script uses
the paired FP32/INT8 structure, which supports three measurements that PSNR
cannot deliver at the magnitudes involved.

1. Seed-level resolution. The perceptual quantization loss
   dLPIPS = LPIPS_int8 - LPIPS_fp32 separates the configurations by far more
   than its seed-to-seed spread, so paired seed-level tests at n = 3 resolve
   contrasts that the same tests on INT8 PSNR cannot.

2. Discriminative power. The spread of FP32 LPIPS across the four
   configurations is compared with the spread of INT8 LPIPS. On Set5 the FP32
   spread is within the seed noise while the INT8 spread is two orders of
   magnitude larger, so an FP32 perceptual evaluation cannot rank these
   topologies at all while an INT8 one separates them decisively.

3. Rank agreement. Kendall tau between the FP32 and the INT8 perceptual
   ordering of the four configurations, per dataset.

Image-level paired tests over the 100 Urban100 images are also reported, with
Holm-Bonferroni control over the family of contrasts. Set5 has five images, so
no image-level test is attempted there; its evidence is the seed-level one.

Usage:
    python3 analysis/perceptual_ptq.py <project_root> <output_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

SEEDS = ["42", "123", "2026"]
ALPHA = 0.05
CONTRASTS = [("B1", "B2"), ("GlobalSkip", "Baseline"), ("B1", "Baseline"),
             ("B2", "Baseline")]


def arrays(lpips, dataset, label, seed):
    rows = lpips[(dataset, label, seed)]
    ids = sorted(rows)
    fp32 = np.array([rows[i][0] for i in ids])
    int8 = np.array([rows[i][1] for i in ids])
    return ids, fp32, int8


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    lpips = io.load_lpips_per_image(root)
    result = {
        "protocol": {
            "metric": "LPIPS-Alex v0.1, lower is better",
            "datasets": {"Set5": 5, "Urban100": 100},
            "seeds": SEEDS,
            "note": (
                "Adapted fixed-720p inputs, not native-resolution benchmark "
                "measurements. dLPIPS = INT8 minus FP32, so positive means "
                "quantization made the output perceptually worse."
            ),
            "alpha": ALPHA,
        }
    }

    # ---------------- per-seed means and seed-level tests -------------------
    per_dataset = {}
    for dataset in ("Set5", "Urban100"):
        per_seed_dl = {}
        per_seed_fp = {}
        per_seed_i8 = {}
        for label in io.MODEL_ORDER:
            dl, fp, i8 = [], [], []
            for seed in SEEDS:
                _, f, i = arrays(lpips, dataset, label, seed)
                dl.append(float((i - f).mean()))
                fp.append(float(f.mean()))
                i8.append(float(i.mean()))
            per_seed_dl[label] = np.array(dl)
            per_seed_fp[label] = np.array(fp)
            per_seed_i8[label] = np.array(i8)

        seed_tests = {}
        raw_p = []
        names = []
        for a, b in CONTRASTS:
            d = per_seed_dl[a] - per_seed_dl[b]
            sd = float(d.std(ddof=1))
            se = sd / np.sqrt(len(SEEDS))
            tcrit = stats.t.ppf(1 - ALPHA / 2, len(SEEDS) - 1)
            p = float(stats.ttest_rel(per_seed_dl[a], per_seed_dl[b]).pvalue)
            seed_tests[f"{a}-{b}"] = {
                "n_seeds": len(SEEDS),
                "mean_difference": float(d.mean()),
                "sd": sd,
                "ci95_low": float(d.mean() - tcrit * se),
                "ci95_high": float(d.mean() + tcrit * se),
                "paired_t_p_raw": p,
                "seeds_favouring_a": int((d < 0).sum()),
            }
            raw_p.append(p)
            names.append(f"{a}-{b}")
        for name, adj in zip(names, io.holm(raw_p)):
            seed_tests[name]["paired_t_p_holm"] = float(adj)
            seed_tests[name]["resolved_at_n3"] = bool(adj < ALPHA)

        fp_mean = {m: float(per_seed_fp[m].mean()) for m in io.MODEL_ORDER}
        i8_mean = {m: float(per_seed_i8[m].mean()) for m in io.MODEL_ORDER}
        fp_spread = max(fp_mean.values()) - min(fp_mean.values())
        i8_spread = max(i8_mean.values()) - min(i8_mean.values())
        fp_seed_sd = float(np.mean([per_seed_fp[m].std(ddof=1) for m in io.MODEL_ORDER]))
        i8_seed_sd = float(np.mean([per_seed_i8[m].std(ddof=1) for m in io.MODEL_ORDER]))
        keys = io.MODEL_ORDER
        tau = float(stats.kendalltau([fp_mean[m] for m in keys],
                                     [i8_mean[m] for m in keys]).statistic)

        per_dataset[dataset] = {
            "per_seed_dlpips": {m: per_seed_dl[m].tolist() for m in io.MODEL_ORDER},
            "mean_dlpips": {m: float(per_seed_dl[m].mean()) for m in io.MODEL_ORDER},
            "sd_dlpips": {m: float(per_seed_dl[m].std(ddof=1)) for m in io.MODEL_ORDER},
            "fp32_lpips_mean": fp_mean,
            "int8_lpips_mean": i8_mean,
            "fp32_spread": float(fp_spread),
            "int8_spread": float(i8_spread),
            "spread_amplification": float(i8_spread / fp_spread),
            "mean_seed_sd_fp32": fp_seed_sd,
            "mean_seed_sd_int8": i8_seed_sd,
            "fp32_spread_over_seed_sd": float(fp_spread / fp_seed_sd) if fp_seed_sd else None,
            "int8_spread_over_seed_sd": float(i8_spread / i8_seed_sd) if i8_seed_sd else None,
            "fp32_order_best_first": sorted(io.MODEL_ORDER, key=lambda m: fp_mean[m]),
            "int8_order_best_first": sorted(io.MODEL_ORDER, key=lambda m: i8_mean[m]),
            "kendall_tau_fp32_vs_int8": tau,
            "seed_level_tests": seed_tests,
        }
    result["per_dataset"] = per_dataset

    # ---------------- image-level tests on Urban100 ------------------------
    image_tests = {}
    raw_p, names = [], []
    for a, b in CONTRASTS:
        _, fa, ia = arrays(lpips, "Urban100", a, "42")
        _, fb, ib = arrays(lpips, "Urban100", b, "42")
        da, db = ia - fa, ib - fb
        diff = da - db
        n = diff.size
        sd = float(diff.std(ddof=1))
        se = sd / np.sqrt(n)
        tcrit = stats.t.ppf(1 - ALPHA / 2, n - 1)
        p = float(stats.ttest_rel(da, db).pvalue)
        w = float(stats.wilcoxon(diff).pvalue)
        image_tests[f"{a}-{b}"] = {
            "n_images": int(n),
            "mean_difference": float(diff.mean()),
            "ci95_low": float(diff.mean() - tcrit * se),
            "ci95_high": float(diff.mean() + tcrit * se),
            "cohens_dz": float(diff.mean() / sd),
            "paired_t_p_raw": p,
            "wilcoxon_p_raw": w,
            "images_favouring_a": int((diff < 0).sum()),
        }
        raw_p.append(p)
        names.append(f"{a}-{b}")
    for name, adj in zip(names, io.holm(raw_p)):
        image_tests[name]["paired_t_p_holm"] = float(adj)
    result["urban100_image_level_tests"] = {
        "seed": 42, "multiplicity": "Holm-Bonferroni across the four contrasts",
        "contrasts": image_tests}

    io.write_json(os.path.join(outdir, "perceptual_ptq.json"), result)

    io.write_csv(
        os.path.join(outdir, "perceptual_ptq_seed_level.csv"),
        ["dataset", "model", "fp32_lpips", "int8_lpips", "dlpips_mean", "dlpips_sd",
         "seed42", "seed123", "seed2026"],
        [[ds, m, f"{per_dataset[ds]['fp32_lpips_mean'][m]:.5f}",
          f"{per_dataset[ds]['int8_lpips_mean'][m]:.5f}",
          f"{per_dataset[ds]['mean_dlpips'][m]:+.5f}",
          f"{per_dataset[ds]['sd_dlpips'][m]:.5f}"] +
         [f"{v:+.5f}" for v in per_dataset[ds]["per_seed_dlpips"][m]]
         for ds in ("Set5", "Urban100") for m in io.MODEL_ORDER])

    io.write_csv(
        os.path.join(outdir, "perceptual_ptq_tests.csv"),
        ["dataset", "level", "contrast", "n", "mean_difference", "ci95_low",
         "ci95_high", "p_holm", "resolved"],
        [[ds, "seed", c, 3,
          f"{per_dataset[ds]['seed_level_tests'][c]['mean_difference']:+.5f}",
          f"{per_dataset[ds]['seed_level_tests'][c]['ci95_low']:+.5f}",
          f"{per_dataset[ds]['seed_level_tests'][c]['ci95_high']:+.5f}",
          f"{per_dataset[ds]['seed_level_tests'][c]['paired_t_p_holm']:.3g}",
          per_dataset[ds]['seed_level_tests'][c]['resolved_at_n3']]
         for ds in ("Set5", "Urban100") for c in [f"{a}-{b}" for a, b in CONTRASTS]] +
        [["Urban100", "image", c, image_tests[c]["n_images"],
          f"{image_tests[c]['mean_difference']:+.5f}",
          f"{image_tests[c]['ci95_low']:+.5f}", f"{image_tests[c]['ci95_high']:+.5f}",
          f"{image_tests[c]['paired_t_p_holm']:.3g}",
          image_tests[c]["paired_t_p_holm"] < ALPHA]
         for c in [f"{a}-{b}" for a, b in CONTRASTS]])

    for ds in ("Set5", "Urban100"):
        d = per_dataset[ds]
        print(f"\n{ds}: perceptual quantization loss dLPIPS (INT8 - FP32)")
        for m in io.MODEL_ORDER:
            print(f"  {m:11s} {d['mean_dlpips'][m]:+.5f} +- {d['sd_dlpips'][m]:.5f}"
                  f"   per seed {['%+.5f' % v for v in d['per_seed_dlpips'][m]]}")
        print(f"  FP32 LPIPS spread {d['fp32_spread']:.5f} "
              f"({d['fp32_spread_over_seed_sd']:.1f} seed SD)   "
              f"INT8 LPIPS spread {d['int8_spread']:.5f} "
              f"({d['int8_spread_over_seed_sd']:.1f} seed SD)   "
              f"amplification {d['spread_amplification']:.0f}x")
        print(f"  FP32 order {d['fp32_order_best_first']}")
        print(f"  INT8 order {d['int8_order_best_first']}   "
              f"Kendall tau {d['kendall_tau_fp32_vs_int8']:+.3f}")
        print("  seed-level paired tests (n=3, Holm over four contrasts)")
        for c, v in d["seed_level_tests"].items():
            print(f"    {c:22s} {v['mean_difference']:+.5f} "
                  f"CI [{v['ci95_low']:+.5f}, {v['ci95_high']:+.5f}] "
                  f"p_holm {v['paired_t_p_holm']:.3g} "
                  f"{'RESOLVED' if v['resolved_at_n3'] else 'not resolved'}")
    print("\nUrban100 image-level tests (n=100, seed 42, Holm over four contrasts)")
    for c, v in image_tests.items():
        print(f"  {c:22s} {v['mean_difference']:+.5f} "
              f"CI [{v['ci95_low']:+.5f}, {v['ci95_high']:+.5f}] "
              f"d_z {v['cohens_dz']:+.2f} p_holm {v['paired_t_p_holm']:.2g} "
              f"{v['images_favouring_a']}/100 images favour A")


if __name__ == "__main__":
    main()
