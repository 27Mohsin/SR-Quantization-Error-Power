#!/usr/bin/env python3
"""Can the error floor be read off the compiled graph, before any image?

Section VI-C costs the screen at ten images in both precisions per candidate.
The natural next question is whether it can be made free. The exported INT8
graph is available before any evaluation image is seen, and this project ships
its audit for all four fresh configurations: operator counts by type and tensor
counts by dtype. If eps were a function of how many requantization stages a
signal passes through, a count would predict it at no cost at all.

It half works, and the half that fails is the informative half.

  1. On the four fresh configurations eps is a power law in the compiled
     operator count with a high R2 and a few per cent of error, holding under
     leave-one-out, and the structural count separates the compact class from
     the 143,744-parameter class correctly. That is a free pre-screen: it costs
     one graph inspection and no forward pass.

  2. Out of sample it fails decisively, and on the axis the manuscript's own
     claim is about. The archived nested-skip sweep holds the parameter count
     at 143,744 and adds one Add operation per nested skip, so the operator
     count rises by under six per cent from C0 to C3 while the measured error
     power rises by an order of magnitude. The law fitted on the fresh graphs
     underpredicts that ratio by roughly an order of magnitude. On the one
     parameter-matched fresh pair it does worse than miss the magnitude: it
     gets the sign wrong, because the global-skip graph has one more operator
     than its baseline and a lower floor.

Taken together the two give the mechanism behind "placement, not the presence
of a skip, governs the effect": placement is invisible to any count. A reader
can have the scale term of eps for free and cannot have the placement term at
any structural price, which is exactly what the ten-image measurement buys. It
also bounds the free proxy's use: it screens across candidates that differ in
size and must not be used to choose between candidates of equal size.

Usage:  python3 -I analysis/structural_eps_proxy.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Structural counts tested, all readable from the compiled graph alone, plus
# the parameter count a reader would otherwise reach for.
FEATURES = ["total_operators", "int8_tensors", "arithmetic_operators",
            "convolutions", "parameters"]
# The law is reported on the compiled operator count. Several counts fit the
# four fresh graphs equally well --- the INT8 tensor count is marginally ahead
# in sample --- but the operator count is the only one the archived nested-skip
# sweep also records, so it is the only one that can be falsified out of sample.
# A proxy chosen on in-sample R2 over four points and never tested elsewhere
# would be the thing this file exists to warn against.
HEADLINE_FEATURE = "total_operators"
# The class a design decision consumes, as Section VI-C defines it.
COMPACT_CLASS = ["B1", "B2"]
LARGE_CLASS = ["Baseline", "GlobalSkip"]


def feature_table(root):
    audits = cio.load_graph_audits(root)
    table = {}
    for label in cio.MODEL_ORDER:
        feats = cio.graph_features(audits[label])
        feats["parameters"] = cio.PARAMS[label]
        table[label] = feats
    return table, audits


def fit_power_laws(table, eps):
    y = np.log(np.array([eps[m] for m in cio.MODEL_ORDER]))
    rows = []
    for name in FEATURES:
        x = np.log(np.array([table[m][name] for m in cio.MODEL_ORDER], dtype=float))
        res = stats.linregress(x, y)
        predicted = np.exp(res.slope * x + res.intercept)
        measured = np.exp(y)
        err = 100.0 * np.abs(predicted - measured) / measured
        rows.append({
            "feature": name,
            "falsifiable_out_of_sample": name == HEADLINE_FEATURE,
            "exponent": float(res.slope),
            "exponent_stderr": float(res.stderr),
            "intercept": float(res.intercept),
            "r2": float(res.rvalue ** 2),
            "p_value": float(res.pvalue),
            "mean_abs_error_pct": float(err.mean()),
            "max_abs_error_pct": float(err.max()),
            "feature_range_factor": float(
                max(table[m][name] for m in cio.MODEL_ORDER)
                / min(table[m][name] for m in cio.MODEL_ORDER)),
        })
    rows.sort(key=lambda r: -r["r2"])
    return rows


def leave_one_out(table, eps, feature):
    y = np.log(np.array([eps[m] for m in cio.MODEL_ORDER]))
    x = np.log(np.array([table[m][feature] for m in cio.MODEL_ORDER], dtype=float))
    rows = []
    for i, label in enumerate(cio.MODEL_ORDER):
        keep = [j for j in range(len(cio.MODEL_ORDER)) if j != i]
        res = stats.linregress(x[keep], y[keep])
        predicted = float(np.exp(res.slope * x[i] + res.intercept))
        measured = float(np.exp(y[i]))
        rows.append({
            "held_out": label,
            "exponent_from_other_three": float(res.slope),
            "predicted_eps": predicted,
            "measured_eps": measured,
            "abs_error_pct": 100.0 * abs(predicted - measured) / measured,
        })
    return rows


def class_separation(table, eps, feature):
    return {
        "feature": feature,
        "eps_max_compact": max(eps[m] for m in COMPACT_CLASS),
        "eps_min_large": min(eps[m] for m in LARGE_CLASS),
        "eps_separates": bool(max(eps[m] for m in COMPACT_CLASS)
                              < min(eps[m] for m in LARGE_CLASS)),
        "eps_separation_factor": float(min(eps[m] for m in LARGE_CLASS)
                                       / max(eps[m] for m in COMPACT_CLASS)),
        "count_max_compact": max(table[m][feature] for m in COMPACT_CLASS),
        "count_min_large": min(table[m][feature] for m in LARGE_CLASS),
        "count_separates": bool(max(table[m][feature] for m in COMPACT_CLASS)
                                < min(table[m][feature] for m in LARGE_CLASS)),
    }


def archived_falsification(exponent):
    """Apply the fitted law to the one sweep that holds parameter count fixed."""
    sweep = cio.ARCHIVED_SKIP
    eps = np.array([cio.mse_from_psnr(i) - cio.mse_from_psnr(f)
                    for f, i in zip(sweep["fp32_psnr"], sweep["int8_psnr"])])
    ops = np.asarray(cio.ARCHIVED_SKIP_OPERATORS, dtype=float)
    predicted = eps[0] * (ops / ops[0]) ** exponent
    err = 100.0 * np.abs(predicted - eps) / eps
    rows = [{
        "config": c, "n_skips": n, "total_operators": int(o),
        "measured_eps": float(e), "predicted_eps": float(p),
        "abs_error_pct": float(x),
    } for c, n, o, e, p, x in zip(sweep["configs"], sweep["n_skips"], ops,
                                  eps, predicted, err)]
    summary = {
        "parameters_held_fixed": 143744,
        "operator_count_ratio_c0_to_c3": float(ops[-1] / ops[0]),
        "predicted_eps_ratio_c0_to_c3": float(predicted[-1] / predicted[0]),
        "measured_eps_ratio_c0_to_c3": float(eps[-1] / eps[0]),
        "underprediction_factor": float((eps[-1] / eps[0])
                                        / (predicted[-1] / predicted[0])),
        "mean_abs_error_pct": float(err.mean()),
        "max_abs_error_pct": float(err.max()),
    }
    return rows, summary


def placement_sign(table, eps, feature, exponent):
    ratio_counts = (table["GlobalSkip"][feature] / table["Baseline"][feature])
    return {
        "feature": feature,
        "parameters_equal": bool(cio.PARAMS["GlobalSkip"] == cio.PARAMS["Baseline"]),
        "count_global_skip": table["GlobalSkip"][feature],
        "count_baseline": table["Baseline"][feature],
        "predicted_eps_ratio": float(ratio_counts ** exponent),
        "measured_eps_ratio": float(eps["GlobalSkip"] / eps["Baseline"]),
        "predicted_sign": int(np.sign(ratio_counts ** exponent - 1.0)),
        "measured_sign": int(np.sign(eps["GlobalSkip"] / eps["Baseline"] - 1.0)),
    }


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    table, audits = feature_table(root)
    eps = cio.load_div2k_eps_moment(root)

    laws = fit_power_laws(table, eps)
    best = next(r for r in laws if r["feature"] == HEADLINE_FEATURE)
    best_in_sample = laws[0]
    loo = leave_one_out(table, eps, best["feature"])
    separation = class_separation(table, eps, best["feature"])
    archived_rows, archived = archived_falsification(best["exponent"])
    placement = placement_sign(table, eps, best["feature"], best["exponent"])

    cio.write_csv(os.path.join(out_dir, "graph_structure_features.csv"),
                  ["model"] + FEATURES + ["eps_div2k"],
                  [[m] + [table[m][f] for f in FEATURES] + [f"{eps[m]:.6e}"]
                   for m in cio.MODEL_ORDER])

    cio.write_csv(os.path.join(out_dir, "structural_eps_proxy_fits.csv"),
                  ["feature", "exponent", "exponent_stderr", "r2", "p_value",
                   "mean_abs_error_pct", "max_abs_error_pct",
                   "feature_range_factor"],
                  [[r["feature"], f"{r['exponent']:.4f}",
                    f"{r['exponent_stderr']:.4f}", f"{r['r2']:.4f}",
                    f"{r['p_value']:.4f}", f"{r['mean_abs_error_pct']:.2f}",
                    f"{r['max_abs_error_pct']:.2f}",
                    f"{r['feature_range_factor']:.2f}"] for r in laws])

    cio.write_csv(os.path.join(out_dir, "structural_eps_proxy_loo.csv"),
                  ["held_out", "exponent_from_other_three", "predicted_eps",
                   "measured_eps", "abs_error_pct"],
                  [[r["held_out"], f"{r['exponent_from_other_three']:.4f}",
                    f"{r['predicted_eps']:.6e}", f"{r['measured_eps']:.6e}",
                    f"{r['abs_error_pct']:.2f}"] for r in loo])

    cio.write_csv(os.path.join(out_dir, "structural_eps_proxy_archived.csv"),
                  ["config", "n_skips", "total_operators", "measured_eps",
                   "predicted_eps", "abs_error_pct"],
                  [[r["config"], r["n_skips"], r["total_operators"],
                    f"{r['measured_eps']:.6e}", f"{r['predicted_eps']:.6e}",
                    f"{r['abs_error_pct']:.2f}"] for r in archived_rows])

    cio.write_json(os.path.join(out_dir, "structural_eps_proxy.json"), {
        "inputs": {
            "graph_audits": "reproducibility_package/*/checkpoints_metadata",
            "eps_estimator": "moment estimator on locked-protocol DIV2K set means",
            "n_configurations": len(cio.MODEL_ORDER),
            "cost": "one graph inspection per candidate; no evaluation image, "
                    "no forward pass",
        },
        "features": table,
        "fits": laws,
        "headline_feature": best,
        "best_in_sample_feature": best_in_sample,
        "headline_feature_choice": "the compiled operator count, because it is "
                                   "the only structural count the archived sweep "
                                   "also records and so the only one falsifiable "
                                   "out of sample",
        "leave_one_out": loo,
        "class_separation": separation,
        "archived_falsification": archived,
        "archived_rows": archived_rows,
        "placement_sign": placement,
        "verdict": {
            "free_proxy_recovers_scale": bool(best["r2"] > 0.95
                                              and best["mean_abs_error_pct"] < 10),
            "free_proxy_recovers_placement": bool(
                placement["predicted_sign"] == placement["measured_sign"]),
            "statement": "the compiled operator count buys the scale term of eps "
                         "for free and is blind to placement",
        },
    })

    print("compiled-graph features, available before any evaluation image:")
    header = f"  {'model':<11}" + "".join(f"{f:>22}" for f in FEATURES) + f"{'eps(1e-6)':>12}"
    print(header)
    for m in cio.MODEL_ORDER:
        print(f"  {m:<11}" + "".join(f"{table[m][f]:>22,d}" for f in FEATURES)
              + f"{1e6*eps[m]:>12.3f}")

    print("\n1. eps as a power law in a structural count (n=4 configurations)")
    for r in laws:
        print(f"  {r['feature']:<22} exponent {r['exponent']:+.4f} "
              f"+- {r['exponent_stderr']:.4f}  R2 {r['r2']:.4f}  p {r['p_value']:.4f}  "
              f"mean |error| {r['mean_abs_error_pct']:5.2f}%  max "
              f"{r['max_abs_error_pct']:5.2f}%  over a "
              f"{r['feature_range_factor']:.2f}x range")
    print(f"  reported: {best['feature']}, eps ~ N^{best['exponent']:.3f} "
          f"(the only count the archived sweep also records, so the only one "
          f"testable out of sample; {best_in_sample['feature']} is marginally "
          f"ahead in sample at R2 {best_in_sample['r2']:.4f} and is not)")
    print("  leave-one-out:")
    for r in loo:
        print(f"    hold out {r['held_out']:<11} predicted "
              f"{1e6*r['predicted_eps']:6.3f} measured "
              f"{1e6*r['measured_eps']:6.3f}  error {r['abs_error_pct']:5.1f}%")
    s = separation
    print(f"  class separation: measured max compact {1e6*s['eps_max_compact']:.3f} "
          f"< min large {1e6*s['eps_min_large']:.3f} "
          f"({s['eps_separation_factor']:.2f}x); the count separates them too: "
          f"{s['count_separates']}")

    a = archived
    print("\n2. out of sample, where the parameter count is held fixed")
    for r in archived_rows:
        print(f"  {r['config']}: {r['n_skips']} skips, {r['total_operators']} "
              f"operators, measured eps {r['measured_eps']:.4e}, predicted "
              f"{r['predicted_eps']:.4e}, error {r['abs_error_pct']:5.1f}%")
    print(f"  C0 to C3: the count rises {a['operator_count_ratio_c0_to_c3']:.3f}x "
          f"and the proxy predicts {a['predicted_eps_ratio_c0_to_c3']:.3f}x where "
          f"{a['measured_eps_ratio_c0_to_c3']:.3f}x is measured: an "
          f"underprediction of {a['underprediction_factor']:.1f}x")
    p = placement
    print(f"  on the one parameter-matched fresh pair the proxy predicts "
          f"{p['predicted_eps_ratio']:.4f}x and {p['measured_eps_ratio']:.4f}x is "
          f"measured, so it gets the sign of the placement contrast "
          f"{'right' if p['predicted_sign'] == p['measured_sign'] else 'wrong'}")
    print("\n  verdict: the compiled operator count buys the scale term of eps for "
          "free\n           and is blind to placement, which is what the "
          "ten-image screen buys")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
