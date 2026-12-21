#!/usr/bin/env python3
"""Turning the seed-level nulls into bounds, and the budget into a formula.

Two seed-level contrasts of this work are not resolved at n = 3: both 95%
intervals include zero. "Not resolved" is a statement about the test, not about
the quantity, and it is weaker than the data allow. Two-one-sided-tests (TOST)
equivalence inverts the question and asks instead how large a difference the
three seeds already exclude. The smallest margin for which TOST rejects
non-equivalence at alpha is

    delta_min = |mean| + t_{1-alpha, n-1} * se,

so every contrast can be reported as "equivalent within delta_min" rather than
as a failure to reject.

The companion sizing calculation generalizes the same measured noise. For a
two-sided paired test at alpha with power 1-beta, the required number of units
is approximately n = (z_{1-alpha/2} + z_{1-beta})^2 * (sigma/delta)^2, which at
alpha = 0.05 and 80% power is 7.849 (sigma/delta)^2. With the seed-level and
image-level sigma measured here, that gives any later study a direct answer to
"how many seeds, or how many images, do I need to resolve a difference of
delta dB", without re-deriving it.

Usage:  python3 -I analysis/equivalence_bounds.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

ALPHA = 0.05
POWER = 0.80
CONTRASTS = [("B1", "B2"), ("GlobalSkip", "Baseline")]
# Target differences, in dB, at which a later study might want to size itself.
TARGET_DELTAS_DB = [0.005, 0.010, 0.020, 0.050, 0.100, 0.200, 0.500]


def tost_bound(diff, alpha=ALPHA):
    """Smallest equivalence margin TOST rejects non-equivalence for."""
    diff = np.asarray(diff, dtype=float)
    n = diff.size
    mean = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(1 - alpha, n - 1))
    return {
        "n": int(n),
        "mean": mean,
        "sd": float(diff.std(ddof=1)),
        "se": se,
        "ci_low": mean - float(stats.t.ppf(1 - alpha / 2, n - 1)) * se,
        "ci_high": mean + float(stats.t.ppf(1 - alpha / 2, n - 1)) * se,
        "equivalence_margin": abs(mean) + t_crit * se,
    }


def required_n(sigma, delta, alpha=ALPHA, power=POWER):
    z_a = float(stats.norm.ppf(1 - alpha / 2))
    z_b = float(stats.norm.ppf(power))
    return (z_a + z_b) ** 2 * (sigma / delta) ** 2


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    per_seed = cio.load_per_seed_div2k(root)
    per_image = cio.load_div2k_per_image(root)

    rows = []
    for a, b in CONTRASTS:
        for metric, key in (("INT8 PSNR", "int8_psnr"), ("PTQ loss", "psnr_drop")):
            diff = np.array([per_seed[(a, s)][key] - per_seed[(b, s)][key]
                             for s in cio.SEEDS])
            res = tost_bound(diff)
            res.update({"unit": "seed", "contrast": f"{a}-{b}", "metric": metric})
            rows.append(res)
        for metric, key in (("INT8 PSNR", "int8_psnr"), ("PTQ loss", "psnr_drop"),
                            ("INT8 SSIM", "int8_ssim"), ("SSIM loss", "ssim_drop")):
            diff = per_image[a][key] - per_image[b][key]
            res = tost_bound(diff)
            res.update({"unit": "image", "contrast": f"{a}-{b}", "metric": metric})
            rows.append(res)

    # Noise levels that a later study would plug into the sizing formula.
    sigmas = []
    for unit in ("seed", "image"):
        for metric in ("INT8 PSNR", "PTQ loss"):
            sel = [r for r in rows if r["unit"] == unit and r["metric"] == metric]
            sigmas.append({
                "unit": unit,
                "metric": metric,
                "sd_min": float(min(r["sd"] for r in sel)),
                "sd_max": float(max(r["sd"] for r in sel)),
                "sd_median": float(np.median([r["sd"] for r in sel])),
            })

    z_a = float(stats.norm.ppf(1 - ALPHA / 2))
    z_b = float(stats.norm.ppf(POWER))
    constant = (z_a + z_b) ** 2

    nomogram = []
    for delta in TARGET_DELTAS_DB:
        row = {"delta_db": delta}
        for s in sigmas:
            if s["metric"] != "INT8 PSNR":
                continue
            lo = required_n(s["sd_min"], delta)
            hi = required_n(s["sd_max"], delta)
            row[f"n_{s['unit']}s_min"] = int(np.ceil(lo))
            row[f"n_{s['unit']}s_max"] = int(np.ceil(hi))
        nomogram.append(row)

    cio.write_csv(
        os.path.join(out_dir, "equivalence_bounds.csv"),
        ["unit", "contrast", "metric", "n", "mean", "sd", "ci_low", "ci_high",
         "equivalence_margin"],
        [[r["unit"], r["contrast"], r["metric"], r["n"], f"{r['mean']:+.6f}",
          f"{r['sd']:.6f}", f"{r['ci_low']:+.6f}", f"{r['ci_high']:+.6f}",
          f"{r['equivalence_margin']:.6f}"] for r in rows],
    )
    cio.write_csv(
        os.path.join(out_dir, "sample_size_nomogram.csv"),
        ["delta_db", "n_seeds_min", "n_seeds_max", "n_images_min", "n_images_max"],
        [[f"{r['delta_db']:.3f}", r["n_seeds_min"], r["n_seeds_max"],
          r["n_images_min"], r["n_images_max"]] for r in nomogram],
    )
    cio.write_json(os.path.join(out_dir, "equivalence_bounds.json"), {
        "alpha": ALPHA,
        "power": POWER,
        "sizing_constant": constant,
        "sizing_formula": "n = 7.849 * (sigma/delta)^2 at alpha=0.05, power=0.80",
        "contrasts": rows,
        "measured_noise": sigmas,
        "nomogram": nomogram,
    })

    print(f"TOST equivalence bounds at alpha={ALPHA} "
          f"(a contrast is equivalent within the margin shown)")
    for r in rows:
        print(f"  {r['unit']:5s} n={r['n']:3d} {r['contrast']:19s} {r['metric']:10s} "
              f"mean={r['mean']:+.6f}  95% CI [{r['ci_low']:+.6f},{r['ci_high']:+.6f}]  "
              f"equivalent within +-{r['equivalence_margin']:.6f}")
    print(f"\nmeasured paired noise, for sizing a later study:")
    for s in sigmas:
        print(f"  {s['unit']:5s} {s['metric']:10s} sigma = "
              f"{s['sd_min']:.6f}-{s['sd_max']:.6f} dB")
    print(f"\nrequired n for 80% power at alpha=0.05, n = {constant:.3f}*(sigma/delta)^2:")
    print(f"  {'delta (dB)':>10s} {'seeds':>12s} {'images':>12s}")
    for r in nomogram:
        print(f"  {r['delta_db']:10.3f} {r['n_seeds_min']:5d}-{r['n_seeds_max']:<6d} "
              f"{r['n_images_min']:5d}-{r['n_images_max']:<6d}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
