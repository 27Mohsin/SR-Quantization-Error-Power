#!/usr/bin/env python3
"""What capacity costs in quantization error power, and what a skip costs.

The manuscript reports that the width-versus-depth capacity decision reverses
between the two precisions, and that three nested skips raise the quantization
loss by 7.67 dB at constant parameter count. Both statements are observations.
Placed on the error-power axis of Section VI the same archived numbers become
power laws, and the reversal acquires its mechanism.

Three quantities are computed, all from the archived sweep constants in
common_io and the locked-protocol records already in the package:

1. *Quantization cost of capacity.* epsilon as a power law in the capacity
   variable, for width and for depth, beside the FP32 error-power exponent and
   the latency exponents. The ratio of the sensitivity exponent to the quality
   exponent says how fast a capacity axis buys quantization damage relative to
   the quality it buys, and the error power added per dB of FP32 gain says the
   same thing in absolute terms.

2. *Nested-skip law.* epsilon against the number of nested skips at fixed
   parameter count, fitted as a geometric law, with the per-skip factor.

3. *Calibration-time consistency.* The export audit recorded the exit SQNR of
   the two endpoints of the skip sweep. An error floor that doubles should show
   as an equal degradation of a signal-to-quantization-noise reading taken at
   calibration time, so the two are compared. Two endpoints only; this is a
   consistency check, not a fit.

Usage:  python3 -I analysis/capacity_quantization_cost.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402


def sweep_eps(sweep):
    """Error floor of every point of an archived sweep, from its PSNR pair."""
    fp32 = np.asarray(sweep["fp32_psnr"], dtype=float)
    int8 = np.asarray(sweep["int8_psnr"], dtype=float)
    return cio.mse_from_psnr(int8) - cio.mse_from_psnr(fp32)


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # ---------------- 1. capacity axes ----------------
    capacity_rows = []
    for name, sweep in (("width", cio.ARCHIVED_WIDTH), ("depth", cio.ARCHIVED_DEPTH)):
        values = np.asarray(sweep["values"], dtype=float)
        fp32 = np.asarray(sweep["fp32_psnr"], dtype=float)
        int8 = np.asarray(sweep["int8_psnr"], dtype=float)
        eps = sweep_eps(sweep)

        b_eps, _, r2_eps = cio.power_law_fit(values, eps)
        b_fp32, _, r2_fp32 = cio.power_law_fit(values, cio.mse_from_psnr(fp32))
        b_int8, _, r2_int8 = cio.power_law_fit(values, cio.mse_from_psnr(int8))
        lat_exps = [cio.power_law_fit(values, sweep["latency_ms"][soc])[0]
                    for soc in cio.SOCS]

        fp32_gain = float(fp32[-1] - fp32[0])
        int8_gain = float(int8[-1] - int8[0])
        capacity_rows.append({
            "axis": name,
            "variable": sweep["variable"],
            "range": f"{int(values[0])}-{int(values[-1])}",
            "range_factor": float(values[-1] / values[0]),
            "eps_exponent": b_eps,
            "eps_r2": r2_eps,
            "eps_factor_end_to_end": float(eps[-1] / eps[0]),
            "fp32_mse_exponent": b_fp32,
            "fp32_mse_r2": r2_fp32,
            "int8_mse_exponent": b_int8,
            "int8_mse_r2": r2_int8,
            "latency_exponent_min": float(min(lat_exps)),
            "latency_exponent_max": float(max(lat_exps)),
            "fp32_psnr_gain_db": fp32_gain,
            "int8_psnr_gain_db": int8_gain,
            "int8_retention_of_fp32_gain": int8_gain / fp32_gain,
            "eps_added_per_db_fp32_gained": float((eps[-1] - eps[0]) / fp32_gain),
            "sensitivity_to_quality_exponent_ratio": abs(b_eps / b_fp32),
            "eps_values": [float(v) for v in eps],
            "noise_psnr_db": [float(v) for v in -10 * np.log10(eps)],
        })

    width, depth = capacity_rows[0], capacity_rows[1]
    depth_penalty = (depth["eps_added_per_db_fp32_gained"]
                     / width["eps_added_per_db_fp32_gained"])

    # ---------------- 2. nested-skip law ----------------
    skip = cio.ARCHIVED_SKIP
    eps_skip = sweep_eps(skip)
    n_skips = np.asarray(skip["n_skips"], dtype=float)
    fit = stats.linregress(n_skips, np.log(eps_skip))
    per_skip = float(np.exp(fit.slope))
    per_skip_geometric = float(np.exp(np.mean(np.diff(np.log(eps_skip)))))

    # ---------------- 3. SQNR consistency ----------------
    sqnr = cio.ARCHIVED_SKIP_EXIT_SQNR_DB
    sqnr_degradation_db = sqnr["C0"] - sqnr["C3"]
    eps_ratio_db = float(10 * np.log10(eps_skip[-1] / eps_skip[0]))

    cio.write_csv(
        os.path.join(out_dir, "capacity_quantization_cost.csv"),
        ["axis", "variable", "range", "eps_exponent", "eps_r2",
         "fp32_mse_exponent", "int8_mse_exponent", "latency_exponent_min",
         "latency_exponent_max", "fp32_psnr_gain_db", "int8_psnr_gain_db",
         "eps_added_per_db_fp32_gained", "sensitivity_to_quality_exponent_ratio"],
        [[r["axis"], r["variable"], r["range"], f"{r['eps_exponent']:+.4f}",
          f"{r['eps_r2']:.4f}", f"{r['fp32_mse_exponent']:+.4f}",
          f"{r['int8_mse_exponent']:+.4f}", f"{r['latency_exponent_min']:.3f}",
          f"{r['latency_exponent_max']:.3f}", f"{r['fp32_psnr_gain_db']:+.4f}",
          f"{r['int8_psnr_gain_db']:+.4f}",
          f"{r['eps_added_per_db_fp32_gained']:.4e}",
          f"{r['sensitivity_to_quality_exponent_ratio']:.2f}"]
         for r in capacity_rows],
    )
    cio.write_csv(
        os.path.join(out_dir, "skip_error_power_law.csv"),
        ["config", "n_skips", "fp32_psnr_db", "int8_psnr_db", "ptq_loss_db",
         "eps", "noise_psnr_db"],
        [[c, int(n), f"{f:.4f}", f"{i:.4f}", f"{f - i:.4f}", f"{e:.6e}",
          f"{-10 * np.log10(e):.2f}"]
         for c, n, f, i, e in zip(skip["configs"], skip["n_skips"],
                                  skip["fp32_psnr"], skip["int8_psnr"], eps_skip)],
    )
    cio.write_json(os.path.join(out_dir, "capacity_quantization_cost.json"), {
        "capacity_axes": capacity_rows,
        "depth_over_width_eps_cost_per_db": float(depth_penalty),
        "nested_skip_law": {
            "per_skip_factor": per_skip,
            "per_skip_factor_db": float(10 * np.log10(per_skip)),
            "per_skip_factor_geometric_mean": per_skip_geometric,
            "r2": float(fit.rvalue ** 2),
            "p_value": float(fit.pvalue),
            "end_to_end_factor": float(eps_skip[-1] / eps_skip[0]),
            "end_to_end_db": eps_ratio_db,
            "eps_values": [float(v) for v in eps_skip],
            "noise_psnr_db": [float(v) for v in -10 * np.log10(eps_skip)],
            "n_points": int(n_skips.size),
            "parameters_held_fixed": 143744,
        },
        "exit_sqnr_consistency": {
            "exit_sqnr_db": sqnr,
            "sqnr_degradation_db": float(sqnr_degradation_db),
            "eps_ratio_db": eps_ratio_db,
            "absolute_disagreement_db": float(abs(sqnr_degradation_db - eps_ratio_db)),
            "n_endpoints": 2,
            "note": "two recorded endpoints; a consistency check, not a fit",
        },
    })

    print("quantization cost of capacity (archived sweeps, single seed)")
    for r in capacity_rows:
        print(f"  {r['axis']:6s} {r['variable']:9s} {r['range']:8s} "
              f"({r['range_factor']:.1f}x)")
        print(f"      eps      ~ x^{r['eps_exponent']:+.3f} (R2={r['eps_r2']:.3f}), "
              f"end to end {r['eps_factor_end_to_end']:.2f}x")
        print(f"      FP32 MSE ~ x^{r['fp32_mse_exponent']:+.3f}, "
              f"INT8 MSE ~ x^{r['int8_mse_exponent']:+.3f}, "
              f"latency ~ x^{r['latency_exponent_min']:.2f}-{r['latency_exponent_max']:.2f}")
        print(f"      sensitivity/quality exponent ratio "
              f"{r['sensitivity_to_quality_exponent_ratio']:.1f}; "
              f"{r['eps_added_per_db_fp32_gained']:.3e} of error power per dB of FP32 gain")
    print(f"  depth costs {depth_penalty:.2f}x the error power of width "
          f"per dB of FP32 quality bought")

    print(f"\nnested-skip law at {143744:,} fixed parameters, {int(n_skips.size)} points")
    print(f"  eps multiplies by {per_skip:.3f}x per added nested skip "
          f"({10 * np.log10(per_skip):.2f} dB), R2={fit.rvalue ** 2:.4f}, p={fit.pvalue:.4f}")
    print(f"  end to end {eps_skip[-1] / eps_skip[0]:.2f}x = {eps_ratio_db:.2f} dB")

    print(f"\nexit SQNR consistency check (two endpoints)")
    print(f"  SQNR falls {sqnr_degradation_db:.2f} dB from C0 to C3; "
          f"eps rises {eps_ratio_db:.2f} dB; "
          f"disagreement {abs(sqnr_degradation_db - eps_ratio_db):.2f} dB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
