#!/usr/bin/env python3
"""Where the profiled operator time of a compact mobile SR graph actually goes.

The manuscript already quantifies the three CPU-delegated operators. This
script decomposes the whole exported graph instead, over every shipped AI Hub
profile (four fresh configurations x five Snapdragon targets x two seeds),
grouping operators into classes:

    convolution   CONV_2D, DEPTHWISE_CONV_2D       (the learned weights)
    resize        RESIZE_BILINEAR                  (the image-residual path)
    elementwise   ADD, MUL, RELU, MINIMUM, ...     (fusion and residual merges)
    layout        TRANSPOSE, RESHAPE               (NPU and CPU together)
    cpu_island    every operator not on the NPU

For each class we report the share of total profiled operator time and the
Amdahl ceiling that follows from it: the best possible end-to-end speedup if
that class were made free. Shares are the comparable quantity because the
profiler's per-operator times are internal operator accounting and do not sum
to end-to-end job latency; the ratio of the two is reported so the reader can
see the size of that gap.

Usage:
    python3 analysis/operator_cost_decomposition.py <project_root> <output_dir>
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

CONV_TYPES = {"CONV_2D", "DEPTHWISE_CONV_2D", "TRANSPOSE_CONV", "FULLY_CONNECTED"}
RESIZE_TYPES = {"RESIZE_BILINEAR", "RESIZE_NEAREST_NEIGHBOR"}
LAYOUT_TYPES = {"TRANSPOSE", "RESHAPE", "PAD", "SPACE_TO_DEPTH", "DEPTH_TO_SPACE"}
CLASSES = ["convolution", "resize", "elementwise", "layout", "cpu_island"]


def classify_record(rec):
    total = rec["total_profiled_us"]
    out = {c: 0 for c in CLASSES}
    counts = {c: 0 for c in CLASSES}
    for (op_type, unit), slot in rec["by_op"].items():
        if op_type in CONV_TYPES:
            cls = "convolution"
        elif op_type in RESIZE_TYPES:
            cls = "resize"
        elif op_type in LAYOUT_TYPES:
            cls = "layout"
        else:
            cls = "elementwise"
        out[cls] += slot["us"]
        counts[cls] += slot["n"]
        if unit != "NPU":
            out["cpu_island"] += slot["us"]
            counts["cpu_island"] += slot["n"]
    shares = {c: 100.0 * out[c] / total for c in CLASSES}
    return out, counts, shares, total


def amdahl(share_pct):
    """Best achievable end-to-end speedup if a fraction of the work became free."""
    return 100.0 / (100.0 - share_pct)


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    records = io.load_profiler_records(root)
    per_profile = []
    for rec in records:
        us, counts, shares, total = classify_record(rec)
        per_profile.append({
            "model": rec["model"], "soc": rec["soc"], "seed": rec["seed"],
            "n_operators": rec["n_operators"],
            "total_profiled_us": total,
            "estimated_inference_us": rec["estimated_inference_us"],
            "profiled_over_estimated": total / rec["estimated_inference_us"],
            "us": us, "counts": counts, "share_pct": shares,
            "source": rec["relative_path"],
        })

    # Per-model, per-SoC means over the available seeds.
    grid = {}
    for model in io.MODEL_ORDER:
        for soc in io.SOCS:
            sel = [p for p in per_profile if p["model"] == model and p["soc"] == soc]
            if not sel:
                continue
            grid[(model, soc)] = {
                c: float(np.mean([p["share_pct"][c] for p in sel])) for c in CLASSES}
            grid[(model, soc)]["n_profiles"] = len(sel)

    overall = {}
    for c in CLASSES:
        vals = [p["share_pct"][c] for p in per_profile]
        overall[c] = {
            "mean_share_pct": float(np.mean(vals)),
            "min_share_pct": float(np.min(vals)),
            "max_share_pct": float(np.max(vals)),
            "amdahl_ceiling_mean": float(amdahl(np.mean(vals))),
        }

    # Per-model class means, which is where the compact/large contrast shows.
    by_model = {}
    for model in io.MODEL_ORDER:
        sel = [p for p in per_profile if p["model"] == model]
        by_model[model] = {c: float(np.mean([p["share_pct"][c] for p in sel]))
                           for c in CLASSES}
        by_model[model]["params"] = io.PARAMS[model]
        by_model[model]["resize_over_convolution"] = (
            by_model[model]["resize"] / by_model[model]["convolution"])

    combined = overall["resize"]["mean_share_pct"] + overall["cpu_island"]["mean_share_pct"]
    ceilings = {
        "remove_cpu_island": float(amdahl(overall["cpu_island"]["mean_share_pct"])),
        "free_all_convolutions": float(amdahl(overall["convolution"]["mean_share_pct"])),
        "free_resize": float(amdahl(overall["resize"]["mean_share_pct"])),
        "free_resize_and_cpu_island": float(amdahl(combined)),
    }

    result = {
        "protocol": {
            "n_profiles": len(per_profile),
            "models": io.MODEL_ORDER,
            "socs": io.SOCS,
            "proxy_socs": sorted(io.PROXY_SOCS),
            "classes": {
                "convolution": sorted(CONV_TYPES),
                "resize": sorted(RESIZE_TYPES),
                "layout": sorted(LAYOUT_TYPES),
                "elementwise": "all remaining operator types",
                "cpu_island": "every operator whose compute unit is not NPU",
            },
            "caution": (
                "Profiler per-operator times are internal operator accounting and "
                "do not sum to end-to-end job latency. Shares, not microseconds, "
                "are the comparable quantity, and the Amdahl ceilings below are "
                "upper bounds on operator-time removal, not predicted speedups."
            ),
            "mean_profiled_over_estimated": float(
                np.mean([p["profiled_over_estimated"] for p in per_profile])),
        },
        "overall_class_shares": overall,
        "per_model_class_shares": by_model,
        "per_model_per_soc_class_shares": {
            f"{m}|{s}": grid[(m, s)] for (m, s) in grid},
        "amdahl_ceilings": ceilings,
    }
    io.write_json(os.path.join(outdir, "operator_cost_decomposition.json"), result)

    io.write_csv(
        os.path.join(outdir, "operator_cost_decomposition.csv"),
        ["model", "soc", "n_profiles", "convolution_pct", "resize_pct",
         "elementwise_pct", "layout_pct", "cpu_island_pct"],
        [[m, s, grid[(m, s)]["n_profiles"]] +
         [f"{grid[(m, s)][c]:.2f}" for c in CLASSES]
         for m in io.MODEL_ORDER for s in io.SOCS if (m, s) in grid])

    io.write_csv(
        os.path.join(outdir, "operator_cost_per_profile.csv"),
        ["model", "soc", "seed", "n_operators", "total_profiled_us",
         "estimated_inference_us"] + [f"{c}_pct" for c in CLASSES] + ["source"],
        [[p["model"], p["soc"], p["seed"], p["n_operators"], p["total_profiled_us"],
          p["estimated_inference_us"]] + [f"{p['share_pct'][c]:.3f}" for c in CLASSES]
         + [p["source"]] for p in per_profile])

    print(f"Operator-class share of profiled operator time, {len(per_profile)} profiles")
    header = f"{'model':11s}{'soc':9s}" + "".join(f"{c[:9]:>11s}" for c in CLASSES)
    print(header)
    for m in io.MODEL_ORDER:
        for s in io.SOCS:
            if (m, s) not in grid:
                continue
            print(f"{m:11s}{s:9s}" + "".join(f"{grid[(m, s)][c]:11.2f}" for c in CLASSES))
    print("\nOverall (all profiles)")
    for c in CLASSES:
        o = overall[c]
        print(f"  {c:12s} mean {o['mean_share_pct']:6.2f}%  "
              f"range [{o['min_share_pct']:5.2f}, {o['max_share_pct']:5.2f}]%")
    print("\nPer model: resize share divided by convolution share")
    for m in io.MODEL_ORDER:
        print(f"  {m:11s} params {io.PARAMS[m]:7d}  resize {by_model[m]['resize']:5.2f}%  "
              f"convolution {by_model[m]['convolution']:5.2f}%  "
              f"ratio {by_model[m]['resize_over_convolution']:5.1f}x")
    print("\nAmdahl ceilings on end-to-end speedup")
    for k, v in ceilings.items():
        print(f"  {k:28s} {v:.3f}x")


if __name__ == "__main__":
    main()
