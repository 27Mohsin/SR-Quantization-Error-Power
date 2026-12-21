#!/usr/bin/env python3
"""How much evidence each kind of uncertainty actually needs.

The manuscript reports seed-level intervals (n = 3 retrained models) and
image-level intervals (n = 100 paired images) and keeps them separate because
they answer different questions. This script makes that separation
prescriptive: from the variability measured in the shipped evidence it
computes, for every primary contrast, the number of retrained seeds and the
number of evaluation images that a two-sided paired test would need to detect
the observed effect with 80% power at alpha = 0.05,

    n = ((z_{1-alpha/2} + z_{power}) * sd / effect)^2,

using the normal approximation. The two numbers differ by about two orders of
magnitude in compute cost, because a seed costs a full retraining and
quantization run while an image costs one forward pass of an existing
checkpoint. They are reported for PSNR, for quantization loss and for the
perceptual quantization loss, which is the metric whose effect-to-noise ratio
is large enough to be resolved by three seeds.

The script also reports the observed power of the tests that were actually run,
so that a null result in the manuscript can be read as "underpowered" or as
"powered and null" rather than as an ambiguity.

Usage:
    python3 analysis/evaluation_budget.py <project_root> <output_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

ALPHA = 0.05
POWER = 0.80
SEEDS = ["42", "123", "2026"]
CONTRASTS = [("B1", "B2"), ("GlobalSkip", "Baseline")]


def required_n(effect, sd):
    if effect == 0 or not np.isfinite(sd) or sd == 0:
        return None
    z = stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER)
    return max(2, int(np.ceil((z * sd / abs(effect)) ** 2)))


def achieved_power(effect, sd, n):
    """Two-sided power of a paired test with the observed effect and spread."""
    if sd == 0:
        return 1.0
    ncp = abs(effect) / (sd / np.sqrt(n))
    crit = stats.norm.ppf(1 - ALPHA / 2)
    return float(stats.norm.sf(crit - ncp) + stats.norm.cdf(-crit - ncp))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    img = io.load_div2k_per_image(root)
    seeds = io.load_per_seed_div2k(root)
    lpips = io.load_lpips_per_image(root)

    rows = []

    # ---- seed level, DIV2K locked protocol, INT8 PSNR and quantization loss
    for a, b in CONTRASTS:
        for key, name in (("int8_psnr", "INT8 PSNR"), ("psnr_drop", "PTQ loss")):
            d = np.array([seeds[(a, s)][key] - seeds[(b, s)][key] for s in SEEDS])
            sd = float(d.std(ddof=1))
            rows.append({
                "unit": "seed", "dataset": "DIV2K", "metric": name,
                "contrast": f"{a}-{b}", "n_used": len(SEEDS),
                "effect": float(d.mean()), "sd": sd,
                "required_n": required_n(d.mean(), sd),
                "achieved_power": achieved_power(d.mean(), sd, len(SEEDS)),
            })

    # ---- image level, DIV2K locked protocol, seed-42 checkpoints
    for a, b in CONTRASTS:
        for key, name in (("int8_psnr", "INT8 PSNR"), ("psnr_drop", "PTQ loss"),
                          ("int8_ssim", "INT8 SSIM"), ("ssim_drop", "SSIM PTQ loss")):
            d = img[a][key] - img[b][key]
            sd = float(d.std(ddof=1))
            rows.append({
                "unit": "image", "dataset": "DIV2K", "metric": name,
                "contrast": f"{a}-{b}", "n_used": int(d.size),
                "effect": float(d.mean()), "sd": sd,
                "required_n": required_n(d.mean(), sd),
                "achieved_power": achieved_power(d.mean(), sd, d.size),
            })

    # ---- seed level, perceptual quantization loss
    for dataset in ("Set5", "Urban100"):
        per_seed = {}
        for label in io.MODEL_ORDER:
            vals = []
            for s in SEEDS:
                r = lpips[(dataset, label, s)]
                ids = sorted(r)
                f = np.array([r[i][0] for i in ids])
                i8 = np.array([r[i][1] for i in ids])
                vals.append(float((i8 - f).mean()))
            per_seed[label] = np.array(vals)
        for a, b in CONTRASTS:
            d = per_seed[a] - per_seed[b]
            sd = float(d.std(ddof=1))
            rows.append({
                "unit": "seed", "dataset": dataset, "metric": "LPIPS PTQ loss",
                "contrast": f"{a}-{b}", "n_used": len(SEEDS),
                "effect": float(d.mean()), "sd": sd,
                "required_n": required_n(d.mean(), sd),
                "achieved_power": achieved_power(d.mean(), sd, len(SEEDS)),
            })

    seed_psnr = [r for r in rows if r["unit"] == "seed" and r["metric"] == "INT8 PSNR"]
    image_psnr = [r for r in rows if r["unit"] == "image" and r["metric"] == "INT8 PSNR"]
    lp = [r for r in rows if r["metric"] == "LPIPS PTQ loss"]

    result = {
        "method": {
            "power": POWER, "alpha": ALPHA,
            "formula": "n = ((z_{1-alpha/2} + z_power) * sd / effect)^2, normal approximation",
            "caution": (
                "Effect and spread are estimated from the same small samples, so "
                "the required sizes are order-of-magnitude guidance rather than "
                "precise sample-size prescriptions, and the seed-level spreads in "
                "particular come from only three observations."
            ),
        },
        "rows": rows,
        "headline": {
            "seeds_needed_for_int8_psnr": [r["required_n"] for r in seed_psnr],
            "images_needed_for_int8_psnr": [r["required_n"] for r in image_psnr],
            "seeds_needed_for_lpips_ptq_loss": [r["required_n"] for r in lp],
            "reading": (
                "Resolving the INT8 PSNR contrasts of this study needs roughly an "
                "order of magnitude more retrained seeds than the three available, "
                "or a few tens of evaluation images at a fixed seed; the perceptual "
                "quantization loss is resolved by the three seeds already run."
            ),
        },
    }
    io.write_json(os.path.join(outdir, "evaluation_budget.json"), result)

    io.write_csv(
        os.path.join(outdir, "evaluation_budget.csv"),
        ["unit", "dataset", "metric", "contrast", "n_used", "effect", "sd",
         "required_n_for_80pct_power", "achieved_power_at_n_used"],
        [[r["unit"], r["dataset"], r["metric"], r["contrast"], r["n_used"],
          f"{r['effect']:+.6f}", f"{r['sd']:.6f}",
          r["required_n"] if r["required_n"] is not None else "n/a",
          f"{r['achieved_power']:.3f}"] for r in rows])

    print(f"Required sample size for {int(POWER*100)}% power at alpha={ALPHA}")
    print(f"{'unit':6s}{'dataset':10s}{'metric':16s}{'contrast':22s}"
          f"{'n used':>7s}{'effect':>11s}{'sd':>10s}{'need n':>8s}{'power now':>11s}")
    for r in rows:
        print(f"{r['unit']:6s}{r['dataset']:10s}{r['metric']:16s}{r['contrast']:22s}"
              f"{r['n_used']:7d}{r['effect']:+11.6f}{r['sd']:10.6f}"
              f"{str(r['required_n']):>8s}{r['achieved_power']:11.3f}")


if __name__ == "__main__":
    main()
