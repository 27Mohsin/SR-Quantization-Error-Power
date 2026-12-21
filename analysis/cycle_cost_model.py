#!/usr/bin/env python3
"""Accelerator cycles, execution overlap and what the generational speedup is.

Motivation
----------
The operator budget reports shares of profiled operator time and notes that
those times sum to more than the job latency, so they bound removable work
rather than predicting speedups. The shipped profiles also carry a cycle count
for every accelerator operator, which turns that caveat into an account: a
cycle count is a property of the compiled graph, a clock is a property of the
silicon, and the gap between their product and the measured latency is how much
work the runtime overlaps. Separating the three says which of them a
conclusion measured on one device generation can be carried to the next.

What this script computes
-------------------------
1. The profiler's accounting identity. For every accelerator operator the
   reported time is tested against cycles divided by one clock per target. The
   clock is recovered from the data, not assumed, and the residual is reported.
   Operators left on CPU carry no cycle count, and their share is reported too.
2. Three multiplicative factors behind each target's latency: the compiled
   cycle count, the nominal clock, and the execution-overlap factor, defined as
   total operator time divided by measured mean latency.
3. The oldest-to-newest speedup of every configuration decomposed into those
   three factors, which answers whether newer silicon favours the larger graph
   because of its clock, its compilation or its scheduling.
4. Whether the two controlled contrasts whose latency ordering changes across
   the target set change it in the compiled cycle count as well. If they do,
   the reversal is a compilation effect and not a runtime one.
5. Operator-class shares recomputed in cycles beside the shares in time, with
   the cross-device dispersion of each, which says how far the operator budget
   is a property of the graph rather than of the target.

Usage:
    python3 analysis/cycle_cost_model.py <project_root> <output_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

CLASSES = ("Bilinear resize", "Element-wise", "Layout", "Convolution")
CONTRASTS = (("B1", "B2"), ("GlobalSkip", "Baseline"))


def recover_clocks(jobs):
    """Recover one clock per target from cycles / reported operator time."""
    out = {}
    for soc in io.SOCS:
        ratios = [o["cycles"] / o["us"] / 1000.0
                  for j in jobs if j["soc"] == soc
                  for o in j["operators"]
                  if o["unit"] == "NPU" and o["cycles"] > 0 and o["us"] > 0]
        r = np.asarray(ratios)
        out[soc] = {"clock_ghz": float(np.median(r)), "n_operators": int(r.size),
                    "sd_ghz": float(r.std(ddof=1)),
                    "min_ghz": float(r.min()), "max_ghz": float(r.max())}
    return out


def identity_residual(jobs, clocks):
    """Relative deviation of reported operator time from cycles / clock."""
    rel, n_cpu, cpu_us, npu_us = [], 0, 0.0, 0.0
    for j in jobs:
        clk = clocks[j["soc"]]["clock_ghz"] * 1000.0  # cycles per microsecond
        for o in j["operators"]:
            if o["unit"] == "NPU":
                npu_us += o["us"]
                if o["cycles"] > 0 and o["us"] > 0:
                    rel.append(abs(o["us"] - o["cycles"] / clk) / o["us"])
            else:
                n_cpu += 1
                cpu_us += o["us"]
    rel = np.asarray(rel)
    return {
        "n_accelerator_operators_with_cycles": int(rel.size),
        "max_relative_deviation": float(rel.max()),
        "mean_relative_deviation": float(rel.mean()),
        "n_cpu_operators": int(n_cpu),
        "cpu_share_of_profiled_operator_time": float(cpu_us / (cpu_us + npu_us)),
        "reading": ("accelerator operator time equals cycles divided by a single "
                    "nominal clock per target to within integer rounding, so the "
                    "per-operator table is a cycle budget at nominal clock and not an "
                    "independent wall-clock measurement; the CPU operators carry no "
                    "cycle count and are timed separately"),
    }


def cell_aggregates(jobs, clocks):
    """Per (configuration, target): cycles, operator time, latency, overlap."""
    agg = {}
    for (model, soc), group in io.jobs_by_cell(jobs).items():
        cycles = float(np.mean([j["operator_cycles"] for j in group]))
        op_us = float(np.mean([j["operator_us"] for j in group]))
        lat_ms = float(np.mean([j["samples_ms"].mean() for j in group]))
        agg[(model, soc)] = {
            "n_jobs": len(group),
            "operator_cycles": cycles,
            "operator_time_ms": op_us / 1000.0,
            "clock_ghz": clocks[soc]["clock_ghz"],
            "cycle_budget_ms": cycles / (clocks[soc]["clock_ghz"] * 1e6),
            "latency_ms": lat_ms,
            "overlap_factor": (op_us / 1000.0) / lat_ms,
        }
    return agg


def generational_decomposition(agg):
    """Oldest-to-newest speedup split into clock, cycle-count and overlap."""
    old, new = io.SOCS[0], io.SOCS[-1]
    rows = []
    for model in io.MODEL_ORDER:
        a, b = agg[(model, old)], agg[(model, new)]
        total = a["latency_ms"] / b["latency_ms"]
        clock = b["clock_ghz"] / a["clock_ghz"]
        cycles = a["operator_cycles"] / b["operator_cycles"]
        overlap = b["overlap_factor"] / a["overlap_factor"]
        rows.append({
            "model": model, "from": old, "to": new,
            "total_speedup": total, "clock_factor": clock,
            "cycle_count_factor": cycles, "overlap_factor_ratio": overlap,
            "product_check": clock * cycles * overlap,
        })
    return rows


def ordering_attribution(agg):
    """Does a latency ordering that changes across targets change in cycles too?"""
    out = []
    for a, b in CONTRASTS:
        lat_winner, cyc_winner, per_soc = [], [], []
        for soc in io.SOCS:
            x, y = agg[(a, soc)], agg[(b, soc)]
            lw = a if x["latency_ms"] < y["latency_ms"] else b
            cw = a if x["operator_cycles"] < y["operator_cycles"] else b
            lat_winner.append(lw)
            cyc_winner.append(cw)
            per_soc.append({
                "soc": soc,
                "latency_ratio": x["latency_ms"] / y["latency_ms"],
                "cycle_ratio": x["operator_cycles"] / y["operator_cycles"],
                "overlap_ratio": x["overlap_factor"] / y["overlap_factor"],
                "latency_winner": lw, "cycle_winner": cw,
            })
        out.append({
            "contrast": f"{a} vs {b}",
            "latency_ordering_constant": len(set(lat_winner)) == 1,
            "cycle_ordering_constant": len(set(cyc_winner)) == 1,
            "orderings_agree_on_every_target": lat_winner == cyc_winner,
            "latency_winner_by_target": dict(zip(io.SOCS, lat_winner)),
            "cycle_winner_by_target": dict(zip(io.SOCS, cyc_winner)),
            "per_target": per_soc,
        })
    return out


def kendall_w(matrix):
    """Kendall's W of the configuration ordering across targets."""
    ranks = np.apply_along_axis(stats.rankdata, 1, np.asarray(matrix, dtype=float))
    k, n = ranks.shape
    s = float(np.sum((ranks.sum(axis=0) - k * (n + 1) / 2.0) ** 2))
    return 12.0 * s / (k ** 2 * (n ** 3 - n))


def class_shares(jobs, use_cycles):
    """Operator-class share per job, in cycles or in reported time."""
    rows = []
    for j in jobs:
        totals = {}
        for o in j["operators"]:
            totals[o["cls"]] = totals.get(o["cls"], 0.0) + (o["cycles"] if use_cycles else o["us"])
        denom = sum(totals.values())
        rows.append({"model": j["model"], "soc": j["soc"],
                     **{c: totals.get(c, 0.0) / denom for c in CLASSES}})
    return rows


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    jobs = io.load_profiler_jobs(root)
    clocks = recover_clocks(jobs)
    identity = identity_residual(jobs, clocks)
    agg = cell_aggregates(jobs, clocks)
    gen = generational_decomposition(agg)
    orders = ordering_attribution(agg)

    overlaps = np.array([v["overlap_factor"] for v in agg.values()])
    cyc_spread = {}
    for model in io.MODEL_ORDER:
        v = np.array([agg[(model, s)]["operator_cycles"] for s in io.SOCS])
        lat = np.array([agg[(model, s)]["latency_ms"] for s in io.SOCS])
        cyc_spread[model] = {"cycle_max_over_min": float(v.max() / v.min()),
                             "latency_max_over_min": float(lat.max() / lat.min())}

    w_lat = kendall_w([[agg[(m, s)]["latency_ms"] for m in io.MODEL_ORDER] for s in io.SOCS])
    w_cyc = kendall_w([[agg[(m, s)]["operator_cycles"] for m in io.MODEL_ORDER] for s in io.SOCS])

    shares = {}
    for use_cycles, name in ((False, "time"), (True, "cycles")):
        rows = class_shares(jobs, use_cycles)
        entry = {}
        for c in CLASSES:
            allv = np.array([r[c] for r in rows])
            per_soc = np.array([np.mean([r[c] for r in rows if r["soc"] == s]) for s in io.SOCS])
            entry[c] = {
                "mean": float(allv.mean()),
                "min": float(allv.min()), "max": float(allv.max()),
                "cross_device_cv_percent": float(100.0 * per_soc.std(ddof=1) / allv.mean()),
                "per_model": {m: float(np.mean([r[c] for r in rows if r["model"] == m]))
                              for m in io.MODEL_ORDER},
            }
        shares[name] = entry

    io.write_json(os.path.join(outdir, "cycle_cost_model.json"), {
        "recovered_clocks_ghz": clocks,
        "profiler_accounting_identity": identity,
        "per_cell": {f"{m}|{s}": agg[(m, s)] for m in io.MODEL_ORDER for s in io.SOCS},
        "overlap_factor": {"min": float(overlaps.min()), "max": float(overlaps.max()),
                           "mean": float(overlaps.mean()),
                           "definition": "profiled operator time divided by measured mean latency"},
        "cycle_versus_latency_spread": cyc_spread,
        "generational_decomposition": gen,
        "ordering_attribution": orders,
        "kendall_w_over_targets": {"latency": w_lat, "operator_cycles": w_cyc},
        "operator_class_shares": shares,
        "sources": [j["relative_path"] for j in jobs],
    })

    io.write_csv(
        os.path.join(outdir, "cycle_cost_model.csv"),
        ["model", "soc", "operator_cycles_M", "clock_ghz", "cycle_budget_ms",
         "operator_time_ms", "latency_ms", "overlap_factor"],
        [[m, s, f"{agg[(m, s)]['operator_cycles'] / 1e6:.2f}",
          f"{agg[(m, s)]['clock_ghz']:.4f}", f"{agg[(m, s)]['cycle_budget_ms']:.2f}",
          f"{agg[(m, s)]['operator_time_ms']:.2f}", f"{agg[(m, s)]['latency_ms']:.2f}",
          f"{agg[(m, s)]['overlap_factor']:.3f}"]
         for m in io.MODEL_ORDER for s in io.SOCS])

    io.write_csv(
        os.path.join(outdir, "generational_decomposition.csv"),
        ["model", "from", "to", "total_speedup", "clock_factor",
         "cycle_count_factor", "overlap_factor_ratio"],
        [[r["model"], r["from"], r["to"], f"{r['total_speedup']:.3f}",
          f"{r['clock_factor']:.3f}", f"{r['cycle_count_factor']:.3f}",
          f"{r['overlap_factor_ratio']:.3f}"] for r in gen])

    print("clocks recovered from the profiles:",
          ", ".join(f"{s} {clocks[s]['clock_ghz']:.4f} GHz" for s in io.SOCS))
    print("accounting identity: max relative deviation %.2e over %d operators" % (
        identity["max_relative_deviation"], identity["n_accelerator_operators_with_cycles"]))
    print("overlap factor %.2f-%.2f" % (overlaps.min(), overlaps.max()))
    for r in gen:
        print("  %-11s %.3fx = clock %.3fx x cycles %.3fx x overlap %.3fx" % (
            r["model"], r["total_speedup"], r["clock_factor"],
            r["cycle_count_factor"], r["overlap_factor_ratio"]))
    for o in orders:
        print("  %-20s latency ordering constant %s; cycle ordering constant %s; agree %s" % (
            o["contrast"], o["latency_ordering_constant"],
            o["cycle_ordering_constant"], o["orderings_agree_on_every_target"]))
    print("Kendall W over targets: latency %.3f, cycles %.3f" % (w_lat, w_cyc))


if __name__ == "__main__":
    main()
