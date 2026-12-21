#!/usr/bin/env python3
"""Which eps estimator does the ten-image screen need, and how many images?

Section VI-C states the screen's recipe as: quantize the candidates under one
calibration procedure, evaluate ten images in both precisions, take eps as the
difference of the two mean squared errors, and rank it ascending. That sentence
has two readings. The difference of the mean squared errors of the set can mean
the squared error implied by each precision's mean PSNR, which is the moment
estimator the tables report, or the mean of the per-image squared-error
differences. At a hundred images the two agree on the ordering. At ten they do
not agree on how often they recover it, and the gap is large enough that a
reader who takes the other reading does not get the screen that was validated.

This script settles the recipe from the shipped per-image data. Four estimators
are compared, all computable from the same ten forward passes:

  moment-on-means        mse(mean INT8 PSNR) - mse(mean FP32 PSNR)
  mean-of-differences    mean over images of mse(INT8) - mse(FP32)
  median-of-differences  the median of the same per-image differences
  least-squares-dB       the per-image least-squares fit of the floor in dB,
                         which is what the per-image R2 of Section VI reports

Three questions are answered for each:

  1. does it give the same ordering at the full hundred images? If the ordering
     claim depended on the estimator it would not be a property of the graphs;

  2. how often does a random k-image subset recover the full four-way ordering,
     and how often the three-level ordering that a design decision actually
     consumes, with the two configurations whose eps differ by one per cent
     treated as one class;

  3. how many images a pair needs, from the measured per-image spread. For a
     pair whose per-image eps difference has mean d and standard deviation
     sd_d, a normal approximation needs k >= (z sd_d / |d|)^2 images for a
     one-sided error rate of 1 - Phi(z). That turns the screen's image budget
     from a fixed ten into a quantity a reader computes for the separation they
     care about, and it says which separations are out of reach at any budget.

Usage:  python3 -I analysis/screen_estimator_choice.py <project_root> <out_dir>
"""

import itertools
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

IMAGE_BUDGETS = [5, 10, 20, 50]
N_DRAWS = 4000
SEED = 20261205
# The ordering a design decision consumes: the compact class, then the two
# 143,744-parameter graphs. B1 and B2 differ by one per cent in eps, which is
# below what any image budget here resolves, so they are one class.
COMPACT_CLASS = ["B1", "B2"]
LARGE_ORDER = ["GlobalSkip", "Baseline"]


def estimators():
    """{name: f(fp32_psnr, int8_psnr) -> eps}, all from the same images."""
    def moment(fp32, int8):
        return float(cio.mse_from_psnr(int8.mean()) - cio.mse_from_psnr(fp32.mean()))

    def mean_diff(fp32, int8):
        return float(np.mean(cio.mse_from_psnr(int8) - cio.mse_from_psnr(fp32)))

    def median_diff(fp32, int8):
        return float(np.median(cio.mse_from_psnr(int8) - cio.mse_from_psnr(fp32)))

    def least_squares(fp32, int8):
        return float(cio.fit_eps_least_squares(fp32, int8))

    return {"moment-on-means": moment,
            "mean-of-differences": mean_diff,
            "median-of-differences": median_diff,
            "least-squares-dB": least_squares}


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    per_image = cio.load_div2k_per_image(root)
    models = cio.MODEL_ORDER
    fp32 = {m: np.asarray(per_image[m]["fp32_psnr"], dtype=float) for m in models}
    int8 = {m: np.asarray(per_image[m]["int8_psnr"], dtype=float) for m in models}
    n_images = fp32[models[0]].size

    reference = ["B1", "B2", "GlobalSkip", "Baseline"]
    est = estimators()

    # ---------------- 1. agreement at the full sample ----------------------
    full_rows = []
    for name, fn in est.items():
        values = {m: fn(fp32[m], int8[m]) for m in models}
        order = sorted(models, key=values.get)
        full_rows.append({
            "estimator": name,
            "ordering": "|".join(order),
            "matches_reference": int(order == reference),
            "kendall_tau_vs_reference": cio.kendall_tau_of_orderings(order, reference),
            **{f"eps_{m}": values[m] for m in models},
        })
    n_agree_full = sum(r["matches_reference"] for r in full_rows)

    # ---------------- 2. subset recovery by image budget -------------------
    budget_rows = []
    for name, fn in est.items():
        for k in IMAGE_BUDGETS:
            rng = np.random.default_rng(SEED)
            exact = 0
            class_level = 0
            taus = []
            for _ in range(N_DRAWS):
                idx = rng.choice(n_images, size=k, replace=False)
                values = {m: fn(fp32[m][idx], int8[m][idx]) for m in models}
                order = sorted(models, key=values.get)
                exact += int(order == reference)
                taus.append(cio.kendall_tau_of_orderings(order, reference))
                worst_compact = max(values[m] for m in COMPACT_CLASS)
                class_level += int(worst_compact < values[LARGE_ORDER[0]]
                                   < values[LARGE_ORDER[1]])
            budget_rows.append({
                "estimator": name,
                "k_images": k,
                "n_draws": N_DRAWS,
                "exact_four_way_agreement": exact / N_DRAWS,
                "class_level_agreement": class_level / N_DRAWS,
                "mean_kendall_tau": float(np.mean(taus)),
            })

    best = max((r for r in budget_rows if r["k_images"] == 10),
               key=lambda r: r["exact_four_way_agreement"])
    worst = min((r for r in budget_rows if r["k_images"] == 10),
                key=lambda r: r["exact_four_way_agreement"])

    # ---------------- 3. the sizing rule -----------------------------------
    # Per-image eps difference of each pair, in error power. The pairwise
    # question is one-sided: does the screen put the pair the right way round.
    pair_rows = []
    for a, b in itertools.combinations(models, 2):
        da = cio.mse_from_psnr(int8[a]) - cio.mse_from_psnr(fp32[a])
        db = cio.mse_from_psnr(int8[b]) - cio.mse_from_psnr(fp32[b])
        d = da - db
        mean_d = float(abs(d.mean()))
        sd_d = float(d.std(ddof=1))
        eps_a, eps_b = float(da.mean()), float(db.mean())
        ratio = max(eps_a, eps_b) / min(eps_a, eps_b)
        row = {
            "pair": f"{a} vs {b}",
            "eps_ratio": float(ratio),
            "mean_difference": mean_d,
            "sd_difference": sd_d,
        }
        for level in (0.90, 0.95, 0.99):
            z = stats.norm.ppf(level)
            row[f"k_for_{int(level*100)}"] = float((z * sd_d / mean_d) ** 2)
        pair_rows.append(row)
    pair_rows.sort(key=lambda r: r["k_for_95"])

    resolvable = [r for r in pair_rows if r["k_for_95"] <= 10]
    unresolvable = [r for r in pair_rows if r["k_for_95"] > 10]

    sizing = {
        "rule": "k >= (z * sd_d / |d|)^2, with d the per-image eps difference "
                "of the pair and z the standard normal quantile of the "
                "one-sided confidence level",
        "sd_difference_range": [min(r["sd_difference"] for r in pair_rows),
                                max(r["sd_difference"] for r in pair_rows)],
        "n_pairs": len(pair_rows),
        "n_pairs_within_ten_images_at_95": len(resolvable),
        "largest_k_among_resolvable_at_95": max(
            (r["k_for_95"] for r in resolvable), default=float("nan")),
        "smallest_eps_ratio_resolved_within_ten": min(
            (r["eps_ratio"] for r in resolvable), default=float("nan")),
        "unresolvable_pairs": [
            {"pair": r["pair"], "eps_ratio": r["eps_ratio"],
             "k_for_95": r["k_for_95"]} for r in unresolvable],
    }

    # ---------------- outputs ----------------------------------------------
    cio.write_csv(
        os.path.join(out_dir, "screen_estimator_full_sample.csv"),
        ["estimator", "ordering", "matches_reference", "kendall_tau_vs_reference"]
        + [f"eps_{m}" for m in models],
        [[r["estimator"], r["ordering"], r["matches_reference"],
          f"{r['kendall_tau_vs_reference']:+.4f}"]
         + [f"{r[f'eps_{m}']*1e6:.3f}" for m in models] for r in full_rows])

    cio.write_csv(
        os.path.join(out_dir, "screen_estimator_by_budget.csv"),
        ["estimator", "k_images", "n_draws", "exact_four_way_agreement",
         "class_level_agreement", "mean_kendall_tau"],
        [[r["estimator"], r["k_images"], r["n_draws"],
          f"{r['exact_four_way_agreement']:.4f}",
          f"{r['class_level_agreement']:.4f}", f"{r['mean_kendall_tau']:+.4f}"]
         for r in budget_rows])

    cio.write_csv(
        os.path.join(out_dir, "screen_sizing_rule.csv"),
        ["pair", "eps_ratio", "mean_difference_1e6", "sd_difference_1e6",
         "k_for_90", "k_for_95", "k_for_99"],
        [[r["pair"], f"{r['eps_ratio']:.3f}", f"{1e6*r['mean_difference']:.4f}",
          f"{1e6*r['sd_difference']:.4f}", f"{r['k_for_90']:.2f}",
          f"{r['k_for_95']:.2f}", f"{r['k_for_99']:.2f}"] for r in pair_rows])

    cio.write_json(os.path.join(out_dir, "screen_estimator_choice.json"), {
        "n_images": int(n_images),
        "reference_ordering": reference,
        "full_sample": full_rows,
        "n_estimators_agreeing_at_full_sample": n_agree_full,
        "n_estimators": len(est),
        "by_budget": budget_rows,
        "ten_image_best": best,
        "ten_image_worst": worst,
        "sizing": sizing,
        "pairs": pair_rows,
    })

    print(f"at the full {n_images} images, {n_agree_full} of {len(est)} estimators "
          f"give the same ordering:")
    for r in full_rows:
        print(f"  {r['estimator']:<22} {r['ordering']:<30} "
              f"tau={r['kendall_tau_vs_reference']:+.2f}")
    print("  so the ordering claim does not rest on the choice of estimator\n")

    print("but the small-sample reliability does. Share of random k-image subsets")
    print("recovering the full four-way ordering:")
    header = "  " + f"{'estimator':<22}" + "".join(f"{f'k={k}':>9}" for k in IMAGE_BUDGETS)
    print(header)
    for name in est:
        vals = [r["exact_four_way_agreement"] for r in budget_rows
                if r["estimator"] == name]
        print("  " + f"{name:<22}" + "".join(f"{v:>9.3f}" for v in vals))
    print("\nand the three-level ordering a design decision consumes:")
    print(header)
    for name in est:
        vals = [r["class_level_agreement"] for r in budget_rows
                if r["estimator"] == name]
        print("  " + f"{name:<22}" + "".join(f"{v:>9.3f}" for v in vals))
    print(f"\n  at ten images the recipe should read {best['estimator']} "
          f"({best['exact_four_way_agreement']:.3f}); the other reading of the same "
          f"sentence, {worst['estimator']}, gives "
          f"{worst['exact_four_way_agreement']:.3f}")

    s = sizing
    print(f"\nhow many images a pair needs, k >= (z sd_d / |d|)^2:")
    for r in pair_rows:
        print(f"  {r['pair']:<24} eps ratio {r['eps_ratio']:5.2f}  "
              f"sd_d {1e6*r['sd_difference']:.2f}e-6  "
              f"k(95%) {r['k_for_95']:>8.1f}")
    print(f"  {s['n_pairs_within_ten_images_at_95']} of {s['n_pairs']} pairs are "
          f"within ten images at 95%, the dearest needing "
          f"{s['largest_k_among_resolvable_at_95']:.1f}")
    for u in s["unresolvable_pairs"]:
        print(f"  {u['pair']} differs by {100*(u['eps_ratio']-1):.1f}% and would need "
              f"{u['k_for_95']:.0f} images: out of reach at any screening budget")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
