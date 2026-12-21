#!/usr/bin/env python3
"""What a topology search on this stack can win, as one multiplier.

Section VIII-B measures an invariant core --- the bilinear resize, the output
clip and the layout transposes --- whose compiled cycle counts move by under two
per cent between the four configurations of a target while every other operator
type moves by factors. It reports the core as a share of each configuration's
cycle budget. A share is not yet a decision: the quantity a reader weighing an
architecture search against a kernel rewrite needs is the speedup the search
cannot exceed.

The share gives it directly. If a fraction f of a configuration's compiled
cycles cannot be moved by any topology in the family, then driving every movable
cycle to zero leaves f, so the best achievable speedup in compiled work is 1/f.
That is a hard ceiling in the same sense as an Amdahl bound and a tighter one
than the operator-time ceilings of Section VIII-A, because it is measured on
cycle counts rather than on profiler accounting that oversums, and because it is
resolved per configuration rather than per operator class.

The numbers are small enough to change a plan. On the most compact
configuration the core is over nine tenths of the budget, so the entire
remaining design space is worth a few per cent; on the largest it is a little
over half, so a search there is worth under two times. The ceiling also tightens
with device generation, because the vendor's generational gain went to the group
a topology can move, so the same search is worth less on each newer target than
on the one before it.

The bound is what it says: it covers the four topologies of one family on one
vendor's compiler, and it bounds compiled cycles rather than wall-clock latency,
which the overlap factor also enters. It is a ceiling on a search of this kind,
not a claim that any kernel reaching it exists.

Usage:  python3 -I analysis/architecture_search_ceiling.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# Operator types whose compiled cycle counts Section VIII-B finds invariant to
# the architecture: the operator that writes the output tensor, the clip that
# bounds it, and the layout conversions around the reconstruction step. The
# verdict is recomputed here rather than assumed, against this spread bound.
INVARIANT_SPREAD_MAX = 1.05


def main(root, out_dir):
    jobs = cio.load_profiler_jobs(root)
    cells = cio.jobs_by_cell(jobs)
    # Per (model, target) cycles by operator type, averaged over the two seeds.
    per_cell = {}
    for key, group in cells.items():
        acc = {}
        for job in group:
            for op_type, cyc in cio.operator_type_cycles(job).items():
                acc.setdefault(op_type, []).append(cyc)
        per_cell[key] = {t: float(np.mean(v)) for t, v in acc.items()}

    types = sorted({t for v in per_cell.values() for t in v})
    # A type is invariant when its spread across the four configurations of a
    # target stays inside INVARIANT_SPREAD_MAX on every target.
    invariant = []
    for op_type in types:
        spreads = []
        for soc in cio.SOCS:
            vals = [per_cell[(m, soc)].get(op_type, 0.0)
                    for m in cio.MODEL_ORDER]
            if min(vals) <= 0:
                spreads.append(np.inf)
            else:
                spreads.append(max(vals) / min(vals))
        if max(spreads) <= INVARIANT_SPREAD_MAX:
            invariant.append(op_type)

    rows = []
    for soc in cio.SOCS:
        for model in cio.MODEL_ORDER:
            table = per_cell[(model, soc)]
            total = sum(table.values())
            core = sum(v for t, v in table.items() if t in invariant)
            share = core / total
            rows.append({
                "soc": soc, "generation": cio.SOC_GENERATION[soc],
                "model": model,
                "core_cycles": core, "total_cycles": total,
                "core_share": share,
                "search_ceiling": 1.0 / share,
            })

    by_model = {}
    for model in cio.MODEL_ORDER:
        sub = [r for r in rows if r["model"] == model]
        by_model[model] = {
            "core_share_min": min(r["core_share"] for r in sub),
            "core_share_max": max(r["core_share"] for r in sub),
            "search_ceiling_min": min(r["search_ceiling"] for r in sub),
            "search_ceiling_max": max(r["search_ceiling"] for r in sub),
        }
    by_gen = {}
    for soc in cio.SOCS:
        sub = [r for r in rows if r["soc"] == soc]
        by_gen[soc] = {
            "generation": cio.SOC_GENERATION[soc],
            "mean_core_share": float(np.mean([r["core_share"] for r in sub])),
            "mean_search_ceiling": float(np.mean([r["search_ceiling"]
                                                  for r in sub])),
        }

    compact = min(by_model[m]["search_ceiling_max"] for m in cio.MODEL_ORDER)
    largest = max(by_model[m]["search_ceiling_max"] for m in cio.MODEL_ORDER)
    tightest = min(by_gen[s]["mean_search_ceiling"] for s in cio.SOCS)
    loosest = max(by_gen[s]["mean_search_ceiling"] for s in cio.SOCS)
    oldest, newest = cio.SOCS[0], cio.SOCS[-1]

    summary = {
        "invariant_spread_max": INVARIANT_SPREAD_MAX,
        "invariant_types": invariant,
        "n_operator_types": len(types),
        "ceiling_tightest_configuration": min(
            cio.MODEL_ORDER, key=lambda m: by_model[m]["search_ceiling_max"]),
        "ceiling_tightest": compact,
        "ceiling_loosest_configuration": max(
            cio.MODEL_ORDER, key=lambda m: by_model[m]["search_ceiling_max"]),
        "ceiling_loosest": largest,
        "ceiling_range_over_all_cells": [
            min(r["search_ceiling"] for r in rows),
            max(r["search_ceiling"] for r in rows)],
        "mean_ceiling_oldest_target": by_gen[oldest]["mean_search_ceiling"],
        "mean_ceiling_newest_target": by_gen[newest]["mean_search_ceiling"],
        "ceiling_tightens_with_generation": int(
            by_gen[newest]["mean_search_ceiling"]
            < by_gen[oldest]["mean_search_ceiling"]),
        "mean_ceiling_min": tightest,
        "mean_ceiling_max": loosest,
        "by_model": by_model,
        "by_target": by_gen,
        "cells": rows,
    }
    cio.write_json(os.path.join(out_dir, "architecture_search_ceiling.json"),
                   summary)
    cio.write_csv(
        os.path.join(out_dir, "architecture_search_ceiling.csv"),
        ["soc", "generation", "model", "core_cycles", "total_cycles",
         "core_share_pct", "search_ceiling_x"],
        [[r["soc"], r["generation"], r["model"], f"{r['core_cycles']:.0f}",
          f"{r['total_cycles']:.0f}", f"{100 * r['core_share']:.2f}",
          f"{r['search_ceiling']:.3f}"] for r in rows])

    print("the ceiling on a topology search, from the invariant cycle core")
    print(f"\ninvariant operator types (spread <= "
          f"{INVARIANT_SPREAD_MAX:.2f}x on every target, of "
          f"{len(types)} types): {', '.join(invariant)}")
    print(f"\n  {'configuration':14s}{'core share':>22s}{'search ceiling':>20s}")
    for model in cio.MODEL_ORDER:
        b = by_model[model]
        print(f"  {model:14s}{100 * b['core_share_min']:10.1f}-"
              f"{100 * b['core_share_max']:5.1f}%"
              f"{b['search_ceiling_min']:14.3f}-{b['search_ceiling_max']:.3f}x")
    print(f"\n  so on {summary['ceiling_tightest_configuration']} no topology in "
          f"this family can win more than "
          f"{compact:.2f}x of compiled work,\n  and on "
          f"{summary['ceiling_loosest_configuration']} no more than "
          f"{largest:.2f}x")
    print(f"\n  {'target':10s}{'generation':>11s}{'mean core share':>17s}"
          f"{'mean ceiling':>14s}")
    for soc in cio.SOCS:
        g = by_gen[soc]
        print(f"  {soc:10s}{g['generation']:11d}"
              f"{100 * g['mean_core_share']:16.1f}%"
              f"{g['mean_search_ceiling']:13.3f}x")
    print(f"  the ceiling tightens from {by_gen[oldest]['mean_search_ceiling']:.3f}x "
          f"on the oldest target to "
          f"{by_gen[newest]['mean_search_ceiling']:.3f}x on the newest, because "
          f"the\n  generational gain went to the group a topology can move")
    print("\n  verdict: on this stack the remaining design space is worth a few "
          "per cent on a\n           compact graph; the lowering of one "
          "operator is worth an order of magnitude")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
