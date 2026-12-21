#!/usr/bin/env python3
"""Per-operator cost of the CPU fallback in the exported INT8 graphs.

The validated INT8 graphs keep three operators on CPU. Reviewers reasonably
ask what those operators cost. This script reads the archived Qualcomm AI Hub
graph-partition summaries and reports, per device:

  * the identity and type of every CPU-delegated operator,
  * its profiler-reported operator time in microseconds,
  * the CPU share of total profiler-reported operator time.

Important scope note: the profiler's per-operator times are an internal
accounting of operator execution and do not sum to the end-to-end inference
latency reported by the same jobs. The CPU *share* is therefore the
meaningful quantity here and is reported as a ratio; absolute microsecond
values are reproduced only as profiler-reported figures.

Usage:
    python3 -I cpu_fallback_cost.py <project_root> <output_dir>
"""

import csv
import glob
import json
import os
import sys

MODEL_LABELS = {
    "TitanV12NoKD_FreshSkipControl": "Baseline",
    "TitanV12_GlobalSkip_FreshControl": "GlobalSkip",
    "TitanV12_DepthB1_FreshControl": "B1",
    "TitanV12_DepthB2_FreshControl": "B2",
}

DEVICE_ORDER = ["sm8850", "sm8750", "sm8650", "sm8550", "sm8450"]


def model_from_path(path):
    for key, label in MODEL_LABELS.items():
        if key in path:
            return label, key
    return os.path.basename(os.path.dirname(os.path.dirname(path))), ""


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    files = sorted(glob.glob(
        os.path.join(root, "**", "graph_partition_summary.json"), recursive=True))
    if not files:
        raise SystemExit("no graph_partition_summary.json found under " + root)

    records = []
    for path in files:
        label, model_id = model_from_path(path)
        summary = json.load(open(path))
        for dev_key, v in summary.items():
            if not isinstance(v, dict) or "partitions" not in v:
                continue
            # Prefer the "_family" aggregate entries, which match the
            # repeated-job device families reported in the manuscripts.
            scope = "family" if dev_key.endswith("_family") else "individual"
            fb = v.get("cpu_fallback_operators", [])
            fb_us = sum(o.get("time_us", 0) for o in fb)
            total_us = sum(p.get("total_time_us", 0) for p in v.get("partitions", []))
            by_type = {}
            for o in fb:
                by_type.setdefault(o.get("type", "?"), 0)
                by_type[o.get("type", "?")] += o.get("time_us", 0)
            records.append({
                "model": label,
                "model_id": model_id,
                "device_key": dev_key,
                "soc": v.get("soc"),
                "classification": v.get("classification"),
                "scope": scope,
                "total_operators": v.get("total_operators"),
                "npu_operators": v.get("npu_operators"),
                "cpu_operators": v.get("cpu_operators"),
                "npu_percentage": v.get("npu_percentage"),
                "n_partitions": len(v.get("partitions", [])),
                "cpu_fallback_us": fb_us,
                "total_profiled_us": total_us,
                "cpu_share_percent": (100.0 * fb_us / total_us) if total_us else None,
                "cpu_us_by_type": by_type,
                "cpu_operator_names": [o.get("name") for o in fb],
                "cpu_operator_types": [o.get("type") for o in fb],
            })

    fam = [r for r in records if r["scope"] == "family"]

    def dev_sort(rec):
        soc = (rec["soc"] or "").lower()
        return (rec["model"], DEVICE_ORDER.index(soc) if soc in DEVICE_ORDER else 99)

    fam.sort(key=dev_sort)

    shares = [r["cpu_share_percent"] for r in fam if r["cpu_share_percent"] is not None]
    transpose_us = [r["cpu_us_by_type"].get("TRANSPOSE", 0) for r in fam]
    reshape_us = [
        r["cpu_us_by_type"].get("RESHAPE", 0) for r in fam
    ]

    result = {
        "scope_note": (
            "Profiler per-operator times are internal operator accounting and "
            "do not sum to end-to-end job latency. The CPU share of profiled "
            "operator time is the comparable quantity."
        ),
        "fallback_pattern": (
            "RESHAPE -> TRANSPOSE -> RESHAPE, the lowered depth-to-space "
            "(pixel-shuffle) reconstruction path."
        ),
        "cpu_share_percent_min": min(shares) if shares else None,
        "cpu_share_percent_max": max(shares) if shares else None,
        "transpose_fraction_of_fallback_min": (
            min(t / r["cpu_fallback_us"] for t, r in zip(transpose_us, fam)
                if r["cpu_fallback_us"]) if fam else None),
        "transpose_fraction_of_fallback_max": (
            max(t / r["cpu_fallback_us"] for t, r in zip(transpose_us, fam)
                if r["cpu_fallback_us"]) if fam else None),
        "records_family_scope": fam,
        "records_all_scopes": records,
    }

    with open(os.path.join(outdir, "cpu_fallback_cost.json"), "w") as fh:
        json.dump(result, fh, indent=2)

    with open(os.path.join(outdir, "cpu_fallback_cost.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "model", "soc", "classification", "total_operators",
            "npu_operators", "cpu_operators", "n_partitions",
            "reshape_us", "transpose_us", "cpu_fallback_us",
            "total_profiled_us", "cpu_share_percent",
        ])
        for r in fam:
            w.writerow([
                r["model"], r["soc"], r["classification"], r["total_operators"],
                r["npu_operators"], r["cpu_operators"], r["n_partitions"],
                r["cpu_us_by_type"].get("RESHAPE", 0),
                r["cpu_us_by_type"].get("TRANSPOSE", 0),
                r["cpu_fallback_us"], r["total_profiled_us"],
                f"{r['cpu_share_percent']:.2f}" if r["cpu_share_percent"] else "",
            ])

    print(f"{'model':11s} {'soc':8s} {'cls':10s} ops  npu cpu  "
          f"{'reshape_us':>10s} {'transpose_us':>12s} {'cpu_us':>7s} "
          f"{'cpu_share%':>10s}")
    for r in fam:
        print(f"{r['model']:11s} {r['soc']:8s} {r['classification']:10s} "
              f"{r['total_operators']:>3d}  {r['npu_operators']:>3d} "
              f"{r['cpu_operators']:>3d}  "
              f"{r['cpu_us_by_type'].get('RESHAPE', 0):>10d} "
              f"{r['cpu_us_by_type'].get('TRANSPOSE', 0):>12d} "
              f"{r['cpu_fallback_us']:>7d} {r['cpu_share_percent']:>9.2f}%")
    if shares:
        print(f"\nCPU share of profiled operator time: "
              f"{min(shares):.2f}%-{max(shares):.2f}% across devices and models")


if __name__ == "__main__":
    main()
