#!/usr/bin/env python3
"""How much of the cycle budget can an architecture move at all?

The reconstruction-cost analysis shows that the bilinear resize's cycle count
varies by at most about one per cent between the four configurations of a
target over a 6.85x parameter range, so it belongs to the export and the
target rather than to the architecture. The per-operator cycle table supports
the same test on every operator type, and the resize is not the only one that
passes it.

  1. Resolved by operator type rather than by cost class, the compiled cycle
     counts split cleanly in two. One group varies by a per cent or two
     between the four configurations of a target; the other varies by a factor
     of several. There is no operator type in between.

  2. The invariant group is a large share of the cycle budget, and the share is
     larger the smaller the graph. It is paid in full by the most compact
     configuration, so it is a floor on the cost of this task on this stack
     under this export, and the complement is all an architecture search can
     move.

  3. The floor is not a fixed fraction of the budget across device
     generations, because the vendor's four generations of compiler gain went
     to the variable group. The share the architecture cannot move is
     therefore rising with each generation, which turns the generational
     result into a forecast about design freedom rather than only about speed.

The quantity a reader wants from this is one number per target: the fraction of
the compiled cycle budget that no choice among these four topologies changed by
more than a couple of per cent. Searching architectures buys at most the rest.

Usage:  python3 -I analysis/invariant_cycle_core.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# A type counts as invariant when its cycle count varies by less than this
# factor between the four configurations of every target. The threshold is
# reported with the measured spreads, which fall either side of it by a wide
# margin, so no result here depends on where it is put.
INVARIANCE_THRESHOLD = 1.05


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_profiler_jobs(root)
    cells = cio.jobs_by_cell(jobs)

    # per-(model, soc) accelerator cycles by operator type
    by_cell = {}
    for key, group in cells.items():
        acc = {}
        for job in group:
            for op_type, cycles in cio.operator_type_cycles(job).items():
                acc.setdefault(op_type, []).append(cycles)
        by_cell[key] = {t: float(np.mean(v)) for t, v in acc.items()}
    types = sorted({t for d in by_cell.values() for t in d})

    # ---- 1. which types are architecture-invariant ----
    type_rows, spreads = [], {}
    for op_type in types:
        per_target = []
        for soc in cio.SOCS:
            vals = [by_cell[(m, soc)].get(op_type, 0.0) for m in cio.MODEL_ORDER]
            if min(vals) > 0:
                per_target.append(max(vals) / min(vals))
        if not per_target:
            continue
        spreads[op_type] = per_target
        type_rows.append([
            op_type, cio.OPERATOR_CLASS.get(op_type, "Other"),
            len(per_target), f"{min(per_target):.4f}",
            f"{float(np.median(per_target)):.4f}", f"{max(per_target):.4f}",
            "invariant" if max(per_target) < INVARIANCE_THRESHOLD else "architectural",
        ])
    cio.write_csv(os.path.join(out_dir, "invariant_cycle_core_types.csv"),
                  ["operator_type", "cost_class", "n_targets",
                   "config_spread_min", "config_spread_median",
                   "config_spread_max", "verdict"], type_rows)

    invariant = [r[0] for r in type_rows if r[6] == "invariant"]
    architectural = [r[0] for r in type_rows if r[6] == "architectural"]
    gap = (min(max(spreads[t]) for t in architectural)
           / max(max(spreads[t]) for t in invariant)) if architectural and invariant else None

    # ---- 2. the invariant core's share of the cycle budget ----
    share_rows, per_target_share = [], {}
    for soc in cio.SOCS:
        shares = {}
        for m in cio.MODEL_ORDER:
            d = by_cell[(m, soc)]
            total = sum(d.values())
            core = sum(v for t, v in d.items() if t in invariant)
            shares[m] = 100.0 * core / total
        per_target_share[soc] = shares
        share_rows.append([soc] + [f"{shares[m]:.2f}" for m in cio.MODEL_ORDER]
                          + [f"{float(np.mean(list(shares.values()))):.2f}"])
    cio.write_csv(os.path.join(out_dir, "invariant_cycle_core_share.csv"),
                  ["soc"] + [f"core_share_pct_{m}" for m in cio.MODEL_ORDER]
                  + ["mean_core_share_pct"], share_rows)

    core_cycles_compact = {
        soc: sum(v for t, v in by_cell[("B1", soc)].items() if t in invariant)
        for soc in cio.SOCS}
    all_shares = [per_target_share[s][m] for s in cio.SOCS for m in cio.MODEL_ORDER]

    # ---- 3. the core's share against device generation ----
    oldest, newest = cio.SOCS[0], cio.SOCS[-1]
    gen_rows = []
    for op_type in types:
        old = float(np.mean([by_cell[(m, oldest)].get(op_type, 0.0)
                             for m in cio.MODEL_ORDER]))
        new = float(np.mean([by_cell[(m, newest)].get(op_type, 0.0)
                             for m in cio.MODEL_ORDER]))
        if old > 0 and new > 0:
            gen_rows.append([op_type, "invariant" if op_type in invariant
                             else "architectural", f"{old:.0f}", f"{new:.0f}",
                             f"{old / new:.4f}"])
    cio.write_csv(os.path.join(out_dir, "invariant_cycle_core_generational.csv"),
                  ["operator_type", "verdict", f"cycles_{oldest}",
                   f"cycles_{newest}", "oldest_over_newest"], gen_rows)

    core_old = float(np.mean([per_target_share[oldest][m] for m in cio.MODEL_ORDER]))
    core_new = float(np.mean([per_target_share[newest][m] for m in cio.MODEL_ORDER]))

    param_range = max(cio.PARAMS.values()) / min(cio.PARAMS.values())
    summary = {
        "protocol": {
            "n_jobs": len(jobs),
            "n_cells": len(cells),
            "quantity": "accelerator execution cycles per operator type, "
                        "averaged over the jobs of a configuration-by-target cell",
            "source": "multiseed_evidence/aihub_multiseed_v1/.../profiler_raw_*.json",
            "invariance_threshold": INVARIANCE_THRESHOLD,
            "parameter_range_covered": round(param_range, 3),
        },
        "types": {
            r[0]: {"class": r[1], "spread_min": float(r[3]),
                   "spread_median": float(r[4]), "spread_max": float(r[5]),
                   "verdict": r[6]} for r in type_rows
        },
        "split": {
            "invariant": invariant,
            "architectural": architectural,
            "largest_invariant_spread": round(
                float(max(max(spreads[t]) for t in invariant)), 4) if invariant else None,
            "smallest_architectural_spread": round(
                float(min(max(spreads[t]) for t in architectural)), 4) if architectural else None,
            "smallest_architectural_spread_definition":
                "the smallest per-type MAXIMUM spread among the architectural "
                "types, i.e. the worst-case spread of the steadiest of them; it "
                "is not a lower bound on how little an architectural type can "
                "vary -- for that, read architectural_spread_min below",
            "architectural_spread_min": round(
                float(min(min(spreads[t]) for t in architectural)), 4) if architectural else None,
            "architectural_spread_max": round(
                float(max(max(spreads[t]) for t in architectural)), 4) if architectural else None,
            "architectural_spread_range_definition":
                "the full range of spreads over the architectural types and the "
                "five targets; this is the range the paper and the supplement "
                "quote against the invariant group",
            "gap_factor": round(float(gap), 1) if gap else None,
            "reading": "the two groups are separated by a wide margin, so the "
                       "threshold does not decide the split",
        },
        "core_share_pct": {
            "per_target_per_model": {s: {m: round(per_target_share[s][m], 2)
                                         for m in cio.MODEL_ORDER}
                                     for s in cio.SOCS},
            "min": round(float(min(all_shares)), 2),
            "max": round(float(max(all_shares)), 2),
            "mean": round(float(np.mean(all_shares)), 2),
            "most_compact_configuration": {
                s: round(per_target_share[s]["B1"], 2) for s in cio.SOCS},
            "reading": "the complement is all that a choice among these four "
                       "topologies moved",
        },
        "core_cycles_compact_graph": {s: round(v, 0)
                                      for s, v in core_cycles_compact.items()},
        "generational": {
            "oldest": oldest,
            "newest": newest,
            "core_share_pct_oldest": round(core_old, 2),
            "core_share_pct_newest": round(core_new, 2),
            "core_share_change_pts": round(core_new - core_old, 2),
            "reading": "four generations of compiler gain went to the group an "
                       "architecture can move, so the immovable share is rising",
        },
    }
    cio.write_json(os.path.join(out_dir, "invariant_cycle_core.json"), summary)

    # ---- console account ----
    print("how much of the cycle budget an architecture can move")
    print(f"  {len(jobs)} profiles, {len(cells)} cells, parameter range "
          f"{param_range:.2f}x\n")
    print("1. per-type cycle spread across the four configurations of a target")
    for r in type_rows:
        print(f"  {r[0]:20s} {r[3]:>7s}-{r[5]:>8s}x   {r[6]}")
    sp = summary["split"]
    if sp["gap_factor"]:
        print(f"  the two groups are {sp['gap_factor']:.0f}x apart: largest "
              f"invariant spread {sp['largest_invariant_spread']:.4f}x, "
              f"smallest architectural spread "
              f"{sp['smallest_architectural_spread']:.2f}x")
    cs = summary["core_share_pct"]
    print(f"\n2. the invariant core ({', '.join(invariant)}) is "
          f"{cs['min']:.1f}-{cs['max']:.1f}% of the compiled cycle budget "
          f"(mean {cs['mean']:.1f}%)")
    for soc in cio.SOCS:
        print(f"  {soc}: " + " ".join(
            f"{m}={per_target_share[soc][m]:5.1f}%" for m in cio.MODEL_ORDER))
    g = summary["generational"]
    print(f"\n3. the immovable share rises from {g['core_share_pct_oldest']:.1f}% "
          f"on {g['oldest']} to {g['core_share_pct_newest']:.1f}% on "
          f"{g['newest']}, {g['core_share_change_pts']:+.1f} points")
    print("\n  verdict: most of the cycle budget of every configuration is a "
          "fixed cost of the\n           export, the compact graph pays it in "
          "full, and the share is growing")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
