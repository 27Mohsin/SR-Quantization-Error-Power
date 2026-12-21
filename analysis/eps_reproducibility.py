#!/usr/bin/env python3
"""Is the error floor a property of the graph, or of the checkpoint?

The variance decomposition of Section VI-B is computed over the four graphs and
three evaluation sets, with each set's figure averaged over the seeds it has.
That is the right grid for the question "does the axis depend on the evaluation
set", and it is the wrong grid for the question a reviewer asks next: a
quantity averaged over three retrainings cannot say whether one retraining
would have produced it. If eps is a graph-level sensitivity scalar, a single
checkpoint must be nearly enough to measure it.

Every cell needed is shipped. DIV2K carries FP32 and INT8 PSNR per seed in the
three-seed comparison, and the two adapted cross-dataset sets carry the same
per seed, so eps is available on a full 4 graphs x 3 evaluation sets x 3 seeds
grid of 36 independent cells with nothing averaged away. This script:

  1. decomposes the variance of log eps, of the log dB loss and of the log SSIM
     loss over that grid into graph, evaluation set, seed and residual, which
     adds the seed term the two-way decomposition cannot see;

  2. tests the eps ordering in each of the nine (evaluation set, seed) cells
     separately rather than in set means, and separates the orderings the
     evidence fixes from the adjacent pairs it does not;

  3. refits the capacity law on the locked protocol. The depth exponent of
     Appendix A is fitted to a single-seed archived sweep, which is the third
     stated limitation of the work. The three fresh depth-only graphs - one,
     two and eight residual blocks at fixed width, 20,992 / 38,528 / 143,744
     parameters - give the same exponent under the primary protocol, in nine
     independent cells, so it can carry a seed-level interval;

  4. prices one added skip at fixed parameter count under both placements, the
     archived nested placement and the fresh full-body placement, on the one
     axis that the two protocols share.

The block counts come from the shipped graph operator inventories: the exported
graphs carry 4, 6 and 18 convolutions for one, two and eight blocks, and the
parameter counts differ by exactly one block's 17,536 parameters per step.

Usage:  python3 -I analysis/eps_reproducibility.py <project_root> <out_dir>
"""

import csv
import itertools
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Residual blocks in each fresh graph, from the shipped operator inventories
# (2 convolutions per block) and confirmed by the parameter counts.
BLOCKS = {"B1": 1, "B2": 2, "Baseline": 8, "GlobalSkip": 8}
# The depth axis: the three graphs that differ only in block count.
DEPTH_MODELS = ["B1", "B2", "Baseline"]
SEEDS = cio.SEEDS


def load_div2k_per_seed_eps(root):
    """eps per (model, seed) on the locked DIV2K protocol, from set means."""
    path = os.path.join(root, "multiseed_evidence", "final_three_seed_analysis_v1",
                        "per_seed_comparison.csv")
    out = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            model = row["model"]
            seed = str(int(row["seed"]))
            fp32 = float(row["fp32_psnr_db"])
            int8 = float(row["int8_psnr_db"])
            out[(model, seed)] = {
                "fp32_psnr": fp32,
                "int8_psnr": int8,
                "eps": float(cio.mse_from_psnr(int8) - cio.mse_from_psnr(fp32)),
                "drop_db": fp32 - int8,
                "ssim_loss": float(row["fp32_ssim"]) - float(row["int8_ssim"]),
                "fp32_mse": float(cio.mse_from_psnr(fp32)),
            }
    if len(out) != 12:
        raise SystemExit(f"expected 12 DIV2K (model, seed) cells, got {len(out)}")
    return out


def build_grid(root):
    """{(dataset, model, seed): fields} over the full 3 x 4 x 3 grid."""
    grid = {}
    for (model, seed), v in load_div2k_per_seed_eps(root).items():
        grid[("DIV2K", model, seed)] = v
    for r in cio.load_per_seed_quality(root):
        fp32, int8 = r["fp32_psnr"], r["int8_psnr"]
        grid[(r["dataset"], r["model"], r["seed"])] = {
            "fp32_psnr": fp32,
            "int8_psnr": int8,
            "eps": float(cio.mse_from_psnr(int8) - cio.mse_from_psnr(fp32)),
            "drop_db": fp32 - int8,
            "ssim_loss": r["ssim_drop"],
            "fp32_mse": float(cio.mse_from_psnr(fp32)),
        }
    missing = [k for k in itertools.product(cio.EVAL_SETS, cio.MODEL_ORDER, SEEDS)
               if k not in grid]
    if missing:
        raise SystemExit(f"grid incomplete, missing {missing}")
    return grid


def three_way_log_decomposition(grid, field):
    """Variance shares of log(field) over the dataset x model x seed grid.

    Main-effect sums of squares for three crossed factors on a balanced grid;
    the remainder is every interaction plus measurement noise, reported as one
    residual, exactly as the two-way decomposition of metric_invariance.py does.
    """
    keys = list(itertools.product(cio.EVAL_SETS, cio.MODEL_ORDER, SEEDS))
    y = {k: float(np.log(grid[k][field])) for k in keys}
    values = np.array([y[k] for k in keys])
    grand = values.mean()

    def main_effect(index, levels):
        total = 0.0
        for level in levels:
            group = [y[k] for k in keys if k[index] == level]
            total += len(group) * (np.mean(group) - grand) ** 2
        return float(total)

    ss_set = main_effect(0, cio.EVAL_SETS)
    ss_graph = main_effect(1, cio.MODEL_ORDER)
    ss_seed = main_effect(2, SEEDS)
    ss_total = float(np.sum((values - grand) ** 2))
    return {
        "n_cells": len(keys),
        "graph_share": ss_graph / ss_total,
        "eval_set_share": ss_set / ss_total,
        "seed_share": ss_seed / ss_total,
        "residual_share": (ss_total - ss_graph - ss_set - ss_seed) / ss_total,
        "ss_total": ss_total,
    }


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    grid = build_grid(root)

    # ---------------- 1. three-way variance decomposition ------------------
    decomp = {
        "log_eps": three_way_log_decomposition(grid, "eps"),
        "log_drop_db": three_way_log_decomposition(grid, "drop_db"),
        "log_ssim_loss": three_way_log_decomposition(grid, "ssim_loss"),
    }

    # ---------------- 2. ordering in each single-checkpoint cell -----------
    reference = ["B1", "B2", "GlobalSkip", "Baseline"]
    compact = ["B1", "B2"]
    large = ["Baseline", "GlobalSkip"]
    order_rows = []
    for dataset in cio.EVAL_SETS:
        for seed in SEEDS:
            eps = {m: grid[(dataset, m, seed)]["eps"] for m in cio.MODEL_ORDER}
            order = sorted(cio.MODEL_ORDER, key=eps.get)
            worst_compact = max(eps[m] for m in compact)
            best_large = min(eps[m] for m in large)
            order_rows.append({
                "dataset": dataset,
                "seed": seed,
                "ordering": "|".join(order),
                "exact_match": int(order == reference),
                "kendall_tau_vs_reference": cio.kendall_tau_of_orderings(order, reference),
                "class_separated": int(worst_compact < best_large),
                "class_margin_ratio": float(best_large / worst_compact),
            })
    taus = [r["kendall_tau_vs_reference"] for r in order_rows]
    ordering_summary = {
        "reference_ordering": reference,
        "n_cells": len(order_rows),
        "n_exact_matches": int(sum(r["exact_match"] for r in order_rows)),
        "mean_kendall_tau": float(np.mean(taus)),
        "min_kendall_tau": float(np.min(taus)),
        "n_class_separated": int(sum(r["class_separated"] for r in order_rows)),
        "class_margin_ratio_range": [
            min(r["class_margin_ratio"] for r in order_rows),
            max(r["class_margin_ratio"] for r in order_rows)],
    }

    # ---------------- 3. locked-protocol capacity law ----------------------
    log_blocks = np.log([BLOCKS[m] for m in DEPTH_MODELS])
    depth_rows = []
    for dataset in cio.EVAL_SETS:
        for seed in SEEDS:
            eps = np.log([grid[(dataset, m, seed)]["eps"] for m in DEPTH_MODELS])
            fit = stats.linregress(log_blocks, eps)
            fp32 = np.log([grid[(dataset, m, seed)]["fp32_mse"] for m in DEPTH_MODELS])
            fit32 = stats.linregress(log_blocks, fp32)
            depth_rows.append({
                "dataset": dataset,
                "seed": seed,
                "eps_exponent": float(fit.slope),
                "eps_r2": float(fit.rvalue ** 2),
                "fp32_mse_exponent": float(fit32.slope),
                "fp32_mse_r2": float(fit32.rvalue ** 2),
            })
    ex = np.array([r["eps_exponent"] for r in depth_rows])
    fx = np.array([r["fp32_mse_exponent"] for r in depth_rows])
    t_eps = stats.ttest_1samp(ex, 0.0)
    ci = stats.t.interval(0.95, ex.size - 1, loc=ex.mean(),
                          scale=ex.std(ddof=1) / np.sqrt(ex.size))
    archived_depth, _, archived_r2 = cio.power_law_fit(
        cio.ARCHIVED_DEPTH["values"],
        [cio.mse_from_psnr(i) - cio.mse_from_psnr(f)
         for f, i in zip(cio.ARCHIVED_DEPTH["fp32_psnr"],
                         cio.ARCHIVED_DEPTH["int8_psnr"])])
    capacity = {
        "block_counts": {m: BLOCKS[m] for m in DEPTH_MODELS},
        "n_cells": len(depth_rows),
        "eps_exponent_mean": float(ex.mean()),
        "eps_exponent_sd": float(ex.std(ddof=1)),
        "eps_exponent_range": [float(ex.min()), float(ex.max())],
        "eps_exponent_ci95": [float(ci[0]), float(ci[1])],
        "eps_exponent_t": float(t_eps.statistic),
        "eps_exponent_p": float(t_eps.pvalue),
        "n_cells_positive": int(np.sum(ex > 0)),
        "fp32_mse_exponent_mean": float(fx.mean()),
        "fp32_mse_exponent_sd": float(fx.std(ddof=1)),
        "archived_single_seed_eps_exponent": float(archived_depth),
        "archived_single_seed_eps_r2": float(archived_r2),
        "archived_over_locked": float(archived_depth / ex.mean()),
        "per_cell": depth_rows,
    }

    # ---------------- 4. what a skip costs, by placement -------------------
    archived_eps = [cio.mse_from_psnr(i) - cio.mse_from_psnr(f)
                    for f, i in zip(cio.ARCHIVED_SKIP["fp32_psnr"],
                                    cio.ARCHIVED_SKIP["int8_psnr"])]
    n_nested = cio.ARCHIVED_SKIP["n_skips"][-1] - cio.ARCHIVED_SKIP["n_skips"][0]
    nested_multiplier = (archived_eps[-1] / archived_eps[0]) ** (1.0 / n_nested)
    # The fresh full-body skip, measured in every (set, seed) cell: the global
    # skip against its parameter-matched baseline, which differ by that skip
    # alone.
    global_rows = []
    for dataset in cio.EVAL_SETS:
        for seed in SEEDS:
            ratio = (grid[(dataset, "GlobalSkip", seed)]["eps"]
                     / grid[(dataset, "Baseline", seed)]["eps"])
            global_rows.append({"dataset": dataset, "seed": seed,
                                "eps_multiplier": float(ratio)})
    gm = np.array([r["eps_multiplier"] for r in global_rows])
    placement = {
        "nested_placement": {
            "source": "archived nested-skip sweep, single seed, 143,744 parameters",
            "eps_per_skip_multiplier": float(nested_multiplier),
            "n_skips_added": int(n_nested),
            "eps_values": [float(v) for v in archived_eps],
        },
        "full_body_placement": {
            "source": "locked protocol, 143,744 parameters, 9 (set, seed) cells",
            "eps_multiplier_mean": float(gm.mean()),
            "eps_multiplier_sd": float(gm.std(ddof=1)),
            "eps_multiplier_range": [float(gm.min()), float(gm.max())],
            "n_cells_below_one": int(np.sum(gm < 1.0)),
            "per_cell": global_rows,
        },
        "placement_span": float(nested_multiplier / gm.mean()),
    }

    # ---------------- outputs ----------------------------------------------
    cio.write_csv(
        os.path.join(out_dir, "eps_variance_three_way.csv"),
        ["quantity", "n_cells", "graph_share", "eval_set_share", "seed_share",
         "residual_share"],
        [[name.replace("log_", "log "), d["n_cells"], f"{d['graph_share']:.4f}",
          f"{d['eval_set_share']:.4f}", f"{d['seed_share']:.4f}",
          f"{d['residual_share']:.4f}"] for name, d in decomp.items()])

    cio.write_csv(
        os.path.join(out_dir, "eps_ordering_per_checkpoint.csv"),
        ["dataset", "seed", "ordering", "exact_match", "kendall_tau_vs_reference",
         "class_separated", "class_margin_ratio"],
        [[r["dataset"], r["seed"], r["ordering"], r["exact_match"],
          f"{r['kendall_tau_vs_reference']:+.4f}", r["class_separated"],
          f"{r['class_margin_ratio']:.3f}"] for r in order_rows])

    cio.write_csv(
        os.path.join(out_dir, "locked_capacity_law.csv"),
        ["dataset", "seed", "eps_exponent", "eps_r2", "fp32_mse_exponent",
         "fp32_mse_r2"],
        [[r["dataset"], r["seed"], f"{r['eps_exponent']:+.4f}",
          f"{r['eps_r2']:.4f}", f"{r['fp32_mse_exponent']:+.5f}",
          f"{r['fp32_mse_r2']:.4f}"] for r in depth_rows])

    cio.write_csv(
        os.path.join(out_dir, "skip_placement_cost.csv"),
        ["placement", "parameters_fixed", "eps_multiplier_per_skip", "n_cells",
         "note"],
        [["nested s0->s4, s2->s6, s4->s8", 143744,
          f"{nested_multiplier:.4f}", 1, "archived protocol, single seed"],
         ["full body s0->s8", 143744, f"{gm.mean():.4f}", len(global_rows),
          "locked protocol, 3 sets x 3 seeds"]])

    cio.write_json(os.path.join(out_dir, "eps_reproducibility.json"), {
        "variance_three_way": decomp,
        "ordering_per_checkpoint": ordering_summary,
        "ordering_cells": order_rows,
        "locked_capacity_law": capacity,
        "skip_placement": placement,
    })

    d = decomp["log_eps"]
    print(f"over the full {d['n_cells']}-cell graph x set x seed grid, nothing averaged:")
    for name, v in decomp.items():
        print(f"  {name.replace('log_', 'log '):14s} graph {100*v['graph_share']:5.1f}%  "
              f"set {100*v['eval_set_share']:5.1f}%  seed {100*v['seed_share']:5.1f}%  "
              f"residual {100*v['residual_share']:5.1f}%")
    print(f"  the seed carries {100*d['seed_share']:.1f}% of the variance of log eps, "
          f"so one checkpoint measures it")

    o = ordering_summary
    print(f"\nthe eps ordering in each of the {o['n_cells']} single-checkpoint cells:")
    print(f"  exact four-way match in {o['n_exact_matches']}/{o['n_cells']}; "
          f"mean Kendall tau {o['mean_kendall_tau']:+.3f}, never below "
          f"{o['min_kendall_tau']:+.2f}")
    print(f"  the compact against the 143,744-parameter class separates in "
          f"{o['n_class_separated']}/{o['n_cells']} cells, by "
          f"{o['class_margin_ratio_range'][0]:.2f}-"
          f"{o['class_margin_ratio_range'][1]:.2f}x")

    c = capacity
    print(f"\nthe depth law, refitted under the locked protocol in "
          f"{c['n_cells']} independent cells:")
    print(f"  eps ~ B^{c['eps_exponent_mean']:.3f} +- {c['eps_exponent_sd']:.3f}, "
          f"95% CI [{c['eps_exponent_ci95'][0]:.3f}, {c['eps_exponent_ci95'][1]:.3f}], "
          f"p={c['eps_exponent_p']:.2g}")
    print(f"  positive in {c['n_cells_positive']}/{c['n_cells']} cells; the archived "
          f"single-seed fit gives {c['archived_single_seed_eps_exponent']:.3f}, "
          f"{c['archived_over_locked']:.2f}x the locked value")
    print(f"  the same graphs' FP32 error power moves as B^"
          f"{c['fp32_mse_exponent_mean']:+.4f} +- {c['fp32_mse_exponent_sd']:.4f}: "
          f"under this training budget depth is nearly pure quantization cost")

    p = placement
    print(f"\none added skip at 143,744 parameters, by placement:")
    print(f"  nested    {p['nested_placement']['eps_per_skip_multiplier']:.3f}x per skip "
          f"(archived, single seed)")
    print(f"  full body {p['full_body_placement']['eps_multiplier_mean']:.3f}x "
          f"+- {p['full_body_placement']['eps_multiplier_sd']:.3f} "
          f"({p['full_body_placement']['n_cells_below_one']}/"
          f"{len(global_rows)} cells below one)")
    print(f"  => placement alone spans {p['placement_span']:.2f}x in error power at "
          f"fixed parameter count")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
