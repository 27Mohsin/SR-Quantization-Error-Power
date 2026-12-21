#!/usr/bin/env python3
"""Deployment costs that a parameter count does not express.

Four separate costs are recovered from the shipped AI Hub profiles and the
archived sweep records, and each is related to model size or to the capacity
variable that produced it:

1. Memory and load. Every profiler JSON carries an estimated inference peak
   memory, a first-load time and peak, and a warm-load time and peak. These
   are reported here for the first time in this project. Fitting each cost as
   a power law in parameter count over the three distinct fresh
   configurations gives a separate exponent per cost, which is the point:
   there is no single exponent, so "model size" is not one deployment axis.

2. Device-generation transfer. Per-job latency over five Snapdragon
   generations gives, for each configuration, the speedup from the oldest to
   the newest target, and for each pair of configurations the latency ratio on
   each generation. Where that ratio drifts, a design conclusion reached on
   one generation does not hold on another; where it crosses one, the ordering
   itself reverses.

3. Ranking transfer across targets. Kendall's W over the five targets for the
   four-model latency ordering and for the derived score ordering, plus the
   list of pairs whose latency ordering changes sign somewhere in the set.

4. Capacity efficiency under the challenge score. The derived score
   S = 100 * 2^(2(PSNR-30)) / t is unchanged when latency grows by a factor
   4^dPSNR, so the score prices one dB of INT8 PSNR at exactly a four-fold
   latency budget. Each archived capacity sweep is then classified by whether
   the quality it buys pays for the latency it costs, and the FP32 and INT8
   quality gains are converted to dB per latency doubling, which is where the
   width/depth preference changes between precisions.

5. Profiling repetition. The seed-42 depth pair was profiled once and then ten
   times per device; the script reports where the single job and the repeated
   mean disagree in sign.

Usage:
    python3 analysis/deployment_cost_scaling.py <project_root> <output_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as io  # noqa: E402

MIB = float(2 ** 20)
DISTINCT_PARAM_MODELS = ["B1", "B2", "Baseline"]  # GlobalSkip ties Baseline


def power_law(params, values):
    """Fit log(value) = a + b log(params); return exponent b and R^2."""
    x = np.log(np.asarray(params, dtype=float))
    y = np.log(np.asarray(values, dtype=float))
    res = stats.linregress(x, y)
    return float(res.slope), float(res.rvalue ** 2)


def kendall_w(rank_matrix):
    """Kendall's coefficient of concordance for an (items x judges) rank matrix."""
    rank_matrix = np.asarray(rank_matrix, dtype=float)
    n_items, n_judges = rank_matrix.shape
    totals = rank_matrix.sum(axis=1)
    s = float(((totals - totals.mean()) ** 2).sum())
    return 12.0 * s / (n_judges ** 2 * (n_items ** 3 - n_items))


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    root, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)

    result = {}

    # ---------------- 1. memory and load cost ------------------------------
    records = io.load_profiler_records(root)
    mem = {}
    for model in io.MODEL_ORDER:
        sel = [r for r in records if r["model"] == model]
        mem[model] = {
            "n_profiles": len(sel),
            "params": io.PARAMS[model],
            "inference_peak_mib": float(np.mean([r["inference_peak_bytes"] for r in sel]) / MIB),
            "inference_peak_mib_sd": float(np.std([r["inference_peak_bytes"] for r in sel], ddof=1) / MIB),
            "first_load_peak_mib": float(np.mean([r["first_load_peak_bytes"] for r in sel]) / MIB),
            "first_load_s": float(np.mean([r["first_load_us"] for r in sel]) / 1e6),
            "warm_load_ms": float(np.mean([r["warm_load_us"] for r in sel]) / 1e3),
            "warm_load_peak_mib": float(np.mean([r["warm_load_peak_bytes"] for r in sel]) / MIB),
            "bytes_of_inference_peak_per_parameter": float(
                np.mean([r["inference_peak_bytes"] for r in sel]) / io.PARAMS[model]),
        }

    jobs = io.load_hardware_per_job(root)
    lat = {}
    for model in io.MODEL_ORDER:
        lat[model] = {}
        for soc in io.SOCS:
            vals = [j["latency_mean_ms"] for j in jobs
                    if j["model"] == model and j["soc"] == soc]
            lat[model][soc] = float(np.mean(vals)) if vals else float("nan")
    for model in io.MODEL_ORDER:
        mem[model]["latency_sm8650_ms"] = lat[model]["SM8650"]

    params = [io.PARAMS[m] for m in DISTINCT_PARAM_MODELS]
    exponents = {}
    for name, key in (("latency_sm8650_ms", "latency_sm8650_ms"),
                      ("inference_peak_memory", "inference_peak_mib"),
                      ("first_load_peak_memory", "first_load_peak_mib"),
                      ("first_load_time", "first_load_s"),
                      ("warm_load_time", "warm_load_ms")):
        b, r2 = power_law(params, [mem[m][key] for m in DISTINCT_PARAM_MODELS])
        exponents[name] = {"exponent_in_parameter_count": b, "r2": r2}
    ratio = io.PARAMS["Baseline"] / io.PARAMS["B1"]
    exponents["_what_a_param_reduction_buys"] = {
        "parameter_ratio_baseline_over_b1": ratio,
        "latency_ratio": mem["Baseline"]["latency_sm8650_ms"] / mem["B1"]["latency_sm8650_ms"],
        "inference_peak_ratio": mem["Baseline"]["inference_peak_mib"] / mem["B1"]["inference_peak_mib"],
        "first_load_peak_ratio": mem["Baseline"]["first_load_peak_mib"] / mem["B1"]["first_load_peak_mib"],
        "first_load_time_ratio": mem["Baseline"]["first_load_s"] / mem["B1"]["first_load_s"],
    }
    result["memory_and_load"] = {"per_model": mem, "power_laws": exponents}

    # Deployability remark: extrapolate the first-load peak to the archived
    # hierarchy sweep, where most full-frame profiles returned OOM.
    b = exponents["first_load_peak_memory"]["exponent_in_parameter_count"]
    ref_p, ref_m = io.PARAMS["Baseline"], mem["Baseline"]["first_load_peak_mib"]
    result["oom_boundary_extrapolation"] = {
        "method": "first-load peak memory power law fitted on 20,992-143,744 parameters",
        "exponent": b,
        "caution": (
            "An extrapolation across one to two orders of magnitude in parameter "
            "count, offered as a screening heuristic and not as a measurement."
        ),
        "points": [
            {"params": p,
             "full_frame_profiles_succeeded_of_5": ok,
             "extrapolated_first_load_peak_gib": float(ref_m * (p / ref_p) ** b / 1024.0)}
            for p, ok in zip(io.ARCHIVED_GROUPS_PARAMS, io.ARCHIVED_GROUPS_FULLFRAME_OK)
        ],
    }

    # ---------------- 2. device-generation transfer ------------------------
    gen = {"per_model_oldest_over_newest": {
        m: lat[m]["SM8450"] / lat[m]["SM8850"] for m in io.MODEL_ORDER}}
    drift = {}
    for a, b_ in (("B1", "Baseline"), ("B2", "Baseline"), ("GlobalSkip", "Baseline"),
                  ("B1", "B2")):
        ratios = {s: lat[a][s] / lat[b_][s] for s in io.SOCS}
        vals = [ratios[s] for s in io.SOCS]
        drift[f"{a}/{b_}"] = {
            "ratio_by_soc": ratios,
            "drift_pct_oldest_to_newest": float(100.0 * (vals[-1] - vals[0]) / vals[0]),
            "crosses_unity": bool(min(vals) < 1.0 < max(vals)),
        }
    result["device_generation_transfer"] = {"speedup": gen, "pair_ratio_drift": drift}

    # ---------------- 3. ranking transfer across targets -------------------
    three = io.load_three_seed_hardware(root)
    score = {(m, s): float(three[(m, s)]["local_score_median_mean"])
             for m in io.MODEL_ORDER for s in io.SOCS}
    lat3 = {(m, s): float(three[(m, s)]["latency_median_ms_mean"])
            for m in io.MODEL_ORDER for s in io.SOCS}
    score_ranks = np.array([[sorted(io.MODEL_ORDER, key=lambda mm: -score[(mm, s)]).index(m) + 1
                             for s in io.SOCS] for m in io.MODEL_ORDER])
    lat_ranks = np.array([[sorted(io.MODEL_ORDER, key=lambda mm: lat3[(mm, s)]).index(m) + 1
                           for s in io.SOCS] for m in io.MODEL_ORDER])
    reversing = []
    for i in range(len(io.MODEL_ORDER)):
        for j in range(i + 1, len(io.MODEL_ORDER)):
            signs = [np.sign(lat3[(io.MODEL_ORDER[i], s)] - lat3[(io.MODEL_ORDER[j], s)])
                     for s in io.SOCS]
            if len(set(signs)) > 1:
                reversing.append({
                    "pair": f"{io.MODEL_ORDER[i]} vs {io.MODEL_ORDER[j]}",
                    "sign_by_soc": {s: float(v) for s, v in zip(io.SOCS, signs)}})
    result["ranking_transfer_across_targets"] = {
        "source": "three-seed median latency and derived score, 5 targets",
        "kendall_w_score_ranks": float(kendall_w(score_ranks)),
        "kendall_w_latency_ranks": float(kendall_w(lat_ranks)),
        "pairs_whose_latency_order_reverses": reversing,
        "n_pairs": 6,
    }

    # ---------------- 4. capacity efficiency under the score ---------------
    def sweep_efficiency(sweep, label):
        lats = sweep["latency_ms"]
        factor = float(np.mean([lats[s][-1] / lats[s][0] for s in io.SOCS]))
        doublings = float(np.log2(factor))
        d_fp32 = sweep["fp32_psnr"][-1] - sweep["fp32_psnr"][0]
        d_int8 = sweep["int8_psnr"][-1] - sweep["int8_psnr"][0]
        permitted = float(4.0 ** d_int8)
        per_soc_exp = {}
        for s in io.SOCS:
            b_, r2 = power_law(sweep["values"], lats[s])
            per_soc_exp[s] = {"exponent": b_, "r2": r2}
        return {
            "variable": sweep["variable"],
            "range": [sweep["values"][0], sweep["values"][-1]],
            "mean_latency_factor": factor,
            "latency_doublings": doublings,
            "fp32_gain_db": float(d_fp32),
            "int8_gain_db": float(d_int8),
            "fp32_db_per_latency_doubling": float(d_fp32 / doublings),
            "int8_db_per_latency_doubling": float(d_int8 / doublings),
            "score_permitted_latency_factor": permitted,
            "score_efficiency": float(permitted / factor),
            "score_positive": bool(permitted > factor),
            "latency_power_law_by_soc": per_soc_exp,
            "label": label,
        }

    width = sweep_efficiency(io.ARCHIVED_WIDTH, "archived width sweep, 16 to 128 channels")
    depth = sweep_efficiency(io.ARCHIVED_DEPTH, "archived depth sweep, 2 to 20 blocks")
    result["capacity_efficiency"] = {
        "score_definition": "S = 100 * 2^(2*(PSNR_INT8 - 30)) / t_ms",
        "iso_score_latency_factor_per_db": 4.0,
        "width": width,
        "depth": depth,
        "preferred_axis_fp32": "depth" if width["fp32_db_per_latency_doubling"]
                               < depth["fp32_db_per_latency_doubling"] else "width",
        "preferred_axis_int8": "depth" if width["int8_db_per_latency_doubling"]
                               < depth["int8_db_per_latency_doubling"] else "width",
        "note": (
            "Archived single-seed sweeps, valid within each sweep only. The "
            "comparison between the two axes uses the same five targets and the "
            "same quality protocol for both sweeps."
        ),
    }

    # ---------------- 5. single versus repeated profiling ------------------
    rep = []
    for soc, (b1s, b2s, b1r, b2r) in io.DEPTH_SINGLE_VS_REPEATED.items():
        entry = {"soc": soc,
                 "single_job_delta_pct": 100.0 * (b1s - b2s) / b2s,
                 "single_job_sign": float(np.sign(b1s - b2s))}
        if b1r is not None:
            entry["repeated_mean_delta_pct"] = 100.0 * (b1r - b2r) / b2r
            entry["repeated_sign"] = float(np.sign(b1r - b2r))
            entry["sign_disagreement"] = bool(entry["single_job_sign"] != entry["repeated_sign"])
        rep.append(entry)
    n_checked = sum(1 for e in rep if "repeated_sign" in e)
    result["single_vs_repeated_profiling"] = {
        "pair": "B1 minus B2, seed 42",
        "per_soc": rep,
        "targets_with_repeated_audit": n_checked,
        "sign_disagreements": sum(1 for e in rep if e.get("sign_disagreement")),
        "note": (
            "Negative means B1 faster. A single profiling job reversed the "
            "ordering of this controlled pair on one of the three audited "
            "targets, which is why every latency claim in the manuscript rests "
            "on repeated jobs."
        ),
    }

    io.write_json(os.path.join(outdir, "deployment_cost_scaling.json"), result)

    io.write_csv(
        os.path.join(outdir, "deployment_memory_and_load.csv"),
        ["model", "params", "n_profiles", "latency_sm8650_ms", "inference_peak_mib",
         "first_load_peak_mib", "first_load_s", "warm_load_ms", "warm_load_peak_mib"],
        [[m, io.PARAMS[m], mem[m]["n_profiles"], f"{mem[m]['latency_sm8650_ms']:.2f}",
          f"{mem[m]['inference_peak_mib']:.1f}", f"{mem[m]['first_load_peak_mib']:.1f}",
          f"{mem[m]['first_load_s']:.2f}", f"{mem[m]['warm_load_ms']:.1f}",
          f"{mem[m]['warm_load_peak_mib']:.1f}"] for m in io.MODEL_ORDER])

    io.write_csv(
        os.path.join(outdir, "deployment_cost_exponents.csv"),
        ["cost", "exponent_in_parameter_count", "r2"],
        [[k, f"{v['exponent_in_parameter_count']:.3f}", f"{v['r2']:.3f}"]
         for k, v in exponents.items() if k != "_what_a_param_reduction_buys"])

    io.write_csv(
        os.path.join(outdir, "capacity_efficiency.csv"),
        ["sweep", "range_low", "range_high", "latency_factor", "fp32_gain_db",
         "int8_gain_db", "fp32_db_per_doubling", "int8_db_per_doubling",
         "score_permitted_factor", "score_efficiency"],
        [[s["variable"], s["range"][0], s["range"][1], f"{s['mean_latency_factor']:.2f}",
          f"{s['fp32_gain_db']:.4f}", f"{s['int8_gain_db']:.4f}",
          f"{s['fp32_db_per_latency_doubling']:.4f}",
          f"{s['int8_db_per_latency_doubling']:.4f}",
          f"{s['score_permitted_latency_factor']:.2f}", f"{s['score_efficiency']:.3f}"]
         for s in (width, depth)])

    print("Memory and load cost per configuration (mean over 5 targets x 2 seeds)")
    for m in io.MODEL_ORDER:
        d = mem[m]
        print(f"  {m:11s} params {d['params']:7d}  inference peak {d['inference_peak_mib']:6.1f} MiB  "
              f"first load {d['first_load_s']:5.2f} s / {d['first_load_peak_mib']:6.1f} MiB peak  "
              f"warm load {d['warm_load_ms']:5.0f} ms")
    print("\nPower-law exponent in parameter count")
    for k, v in exponents.items():
        if k == "_what_a_param_reduction_buys":
            continue
        print(f"  {k:26s} {v['exponent_in_parameter_count']:+.3f} (R2 {v['r2']:.3f})")
    w = exponents["_what_a_param_reduction_buys"]
    print(f"  a {w['parameter_ratio_baseline_over_b1']:.2f}x parameter reduction buys "
          f"{w['latency_ratio']:.2f}x latency, {w['inference_peak_ratio']:.2f}x inference peak, "
          f"{w['first_load_time_ratio']:.2f}x first load")
    print("\nOldest-to-newest target speedup")
    for m, v in gen["per_model_oldest_over_newest"].items():
        print(f"  {m:11s} {v:.2f}x")
    print("\nPair latency-ratio drift across generations")
    for k, v in drift.items():
        print(f"  {k:22s} " + " ".join(f"{s[-4:]}={v['ratio_by_soc'][s]:.3f}" for s in io.SOCS)
              + f"  drift {v['drift_pct_oldest_to_newest']:+.1f}%"
              + ("  CROSSES 1" if v["crosses_unity"] else ""))
    rt = result["ranking_transfer_across_targets"]
    print(f"\nKendall W across targets: score {rt['kendall_w_score_ranks']:.3f}, "
          f"latency {rt['kendall_w_latency_ranks']:.3f}; "
          f"{len(rt['pairs_whose_latency_order_reverses'])}/6 pairs reverse")
    for r in rt["pairs_whose_latency_order_reverses"]:
        print(f"    {r['pair']}")
    print("\nCapacity efficiency under the derived score (1 dB buys a 4.00x latency budget)")
    for s in (width, depth):
        print(f"  {s['variable']:8s} latency {s['mean_latency_factor']:.2f}x "
              f"({s['latency_doublings']:.2f} doublings); "
              f"FP32 {s['fp32_db_per_latency_doubling']:.4f} dB/doubling, "
              f"INT8 {s['int8_db_per_latency_doubling']:.4f} dB/doubling; "
              f"score efficiency {s['score_efficiency']:.3f} "
              f"({'positive' if s['score_positive'] else 'negative'})")
    print(f"  preferred axis in FP32: {result['capacity_efficiency']['preferred_axis_fp32']}; "
          f"in INT8: {result['capacity_efficiency']['preferred_axis_int8']}")
    print("\nSingle job versus ten-job repeated audit, B1 minus B2 (negative = B1 faster)")
    for e in rep:
        if "repeated_mean_delta_pct" in e:
            print(f"  {e['soc']}: single {e['single_job_delta_pct']:+.2f}%  "
                  f"repeated {e['repeated_mean_delta_pct']:+.2f}%  "
                  f"{'SIGN DISAGREEMENT' if e['sign_disagreement'] else 'agree'}")
        else:
            print(f"  {e['soc']}: single {e['single_job_delta_pct']:+.2f}%  (no repeated audit)")
    print("\nOOM-boundary screening extrapolation (heuristic)")
    for p in result["oom_boundary_extrapolation"]["points"]:
        print(f"  {p['params']:>10,d} params -> {p['extrapolated_first_load_peak_gib']:.2f} GiB "
              f"first-load peak; {p['full_frame_profiles_succeeded_of_5']}/5 profiles succeeded")


if __name__ == "__main__":
    main()
