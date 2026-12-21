#!/usr/bin/env python3
"""Shared readers for the shipped evidence files.

Every function here reads only files inside this project. Nothing is
downloaded, and no file outside the project root is touched.

Conventions used throughout the analysis scripts
------------------------------------------------
* PSNR is RGB PSNR in dB on the [0, 1] intensity range, so the implied
  mean squared error of a PSNR value ``p`` is ``10 ** (-p / 10)``.
* ``drop`` always means the aligned FP32 minus INT8 PSNR difference in dB,
  i.e. post-training-quantization loss, positive when INT8 is worse.
* Model labels are the four fresh controlled configurations:
  ``B1``, ``B2``, ``Baseline``, ``GlobalSkip``.
"""

import csv
import glob
import json
import os

import numpy as np

# Fresh controlled models: label -> (reproducibility sub-package, file stem).
FRESH_MODELS = {
    "B1": ("01_fresh_depth_b1_vs_b2", "B1"),
    "B2": ("01_fresh_depth_b1_vs_b2", "B2"),
    "Baseline": ("02_fresh_global_skip_vs_baseline", "baseline"),
    "GlobalSkip": ("02_fresh_global_skip_vs_baseline", "skip"),
}

# Registry identifiers as they appear in the evidence tree.
MODEL_ID = {
    "B1": "TitanV12_DepthB1_FreshControl",
    "B2": "TitanV12_DepthB2_FreshControl",
    "Baseline": "TitanV12NoKD_FreshSkipControl",
    "GlobalSkip": "TitanV12_GlobalSkip_FreshControl",
}
ID_TO_LABEL = {v: k for k, v in MODEL_ID.items()}

# Audited INT8 parameter counts of the fresh configurations.
PARAMS = {"B1": 20992, "B2": 38528, "Baseline": 143744, "GlobalSkip": 143744}

# Profiling targets, oldest first. The two newest are same-SoC family proxies.
SOCS = ["SM8450", "SM8550", "SM8650", "SM8750", "SM8850"]
PROXY_SOCS = {"SM8750", "SM8850"}

MODEL_ORDER = ["B1", "B2", "Baseline", "GlobalSkip"]

# The shipped evaluation CSVs use two different column spellings.
_PSNR_KEYS = ("rgb_psnr_db", "psnr_rgb", "psnr_db", "psnr")
_SSIM_KEYS = ("rgb_ssim", "ssim_rgb", "ssim")


def _pick(fieldnames, candidates, path):
    for key in candidates:
        if key in fieldnames:
            return key
    raise SystemExit(f"{path}: no column among {candidates} in {fieldnames}")


def read_eval_csv(path):
    """Return {image_id: (psnr_db, ssim)} from one per-image evaluation CSV."""
    out = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        pk = _pick(reader.fieldnames, _PSNR_KEYS, path)
        sk = _pick(reader.fieldnames, _SSIM_KEYS, path)
        for row in reader:
            out[row["image_id"]] = (float(row[pk]), float(row[sk]))
    return out


def load_div2k_per_image(root):
    """Per-image locked-protocol DIV2K arrays for the four fresh models.

    Returns {label: {image_ids, fp32_psnr, int8_psnr, fp32_ssim, int8_ssim,
    psnr_drop, ssim_drop}} with all arrays aligned on sorted image id.
    """
    data = {}
    for label, (subdir, stem) in FRESH_MODELS.items():
        base = os.path.join(root, "reproducibility_package", subdir, "evaluation")
        fp32 = read_eval_csv(os.path.join(base, f"{stem}_eval_div2k_100_fp32.csv"))
        int8 = read_eval_csv(os.path.join(base, f"{stem}_eval_div2k_100_int8.csv"))
        ids = sorted(set(fp32) & set(int8))
        if len(ids) != 100:
            raise SystemExit(f"{label}: expected 100 paired images, got {len(ids)}")
        d = {
            "image_ids": ids,
            "fp32_psnr": np.array([fp32[i][0] for i in ids]),
            "int8_psnr": np.array([int8[i][0] for i in ids]),
            "fp32_ssim": np.array([fp32[i][1] for i in ids]),
            "int8_ssim": np.array([int8[i][1] for i in ids]),
        }
        d["psnr_drop"] = d["fp32_psnr"] - d["int8_psnr"]
        d["ssim_drop"] = d["fp32_ssim"] - d["int8_ssim"]
        data[label] = d
    return data


def load_per_seed_div2k(root):
    """Return {(label, seed): {fp32_psnr, int8_psnr, psnr_drop}} for the 3 seeds."""
    path = os.path.join(root, "multiseed_evidence", "final_three_seed_analysis_v1",
                        "per_seed_comparison.csv")
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out[(row["model"], row["seed"])] = {
                "fp32_psnr": float(row["fp32_psnr_db"]),
                "int8_psnr": float(row["int8_psnr_db"]),
                "psnr_drop": float(row["psnr_drop_db"]),
            }
    return out


def load_cross_dataset_summary(root):
    """Return {(dataset, label): row dict} of the three-seed Set5/Urban100 means."""
    path = os.path.join(root, "multiseed_evidence", "combined_quality_master_v1",
                        "three_seed_quality_mean_std.csv")
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out[(row["dataset"], row["model"])] = row
    return out


def load_lpips_per_image(root):
    """Return {(dataset, label, seed): {image_id: (fp32, int8)}} LPIPS-Alex values."""
    base = os.path.join(root, "multiseed_evidence", "cross_dataset_fixed_720p_lpips_v1")
    out = {}
    for dataset in ("Set5", "Urban100"):
        for label, mid in MODEL_ID.items():
            for seed in ("0042", "0123", "2026"):
                path = os.path.join(base, dataset, mid, f"seed_{seed}", "lpips.csv")
                if not os.path.exists(path):
                    continue
                rows = {}
                with open(path, newline="") as fh:
                    for row in csv.DictReader(fh):
                        rows[row["image_id"]] = (float(row["fp32_lpips_alex"]),
                                                 float(row["int8_lpips_alex"]))
                out[(dataset, label, str(int(seed)))] = rows
    return out


def load_hardware_per_job(root):
    """Return a list of per-job AI Hub records with label/soc/seed/latency."""
    path = os.path.join(root, "multiseed_evidence", "hardware_per_job.csv")
    out = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out.append({
                "model": ID_TO_LABEL[row["model"]],
                "seed": row["seed"],
                "soc": row["soc"],
                "job_id": row["job_id"],
                "latency_mean_ms": float(row["latency_mean_ms"]),
                "latency_median_ms": float(row["latency_median_ms"]),
                "latency_std_ms": float(row["latency_std_ms"]),
                "npu_entries": int(row["npu_entries"]),
                "cpu_entries": int(row["cpu_entries"]),
            })
    return out


def load_three_seed_hardware(root):
    """Return {(label, soc): row dict} of the three-seed latency/score summary."""
    path = os.path.join(root, "multiseed_evidence",
                        "cross_dataset_fixed_720p_summary_v1",
                        "final_three_seed_hardware_v1",
                        "three_seed_hardware_mean_std.csv")
    out = {}
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            out[(row["model"], row["soc"])] = row
    return out


def load_profiler_records(root):
    """Parse every shipped AI Hub profiler JSON.

    Returns a list of dicts with the execution summary fields that matter for
    deployment (inference peak memory, first and warm load) plus the full
    per-operator table aggregated by (operator type, compute unit).
    """
    pattern = os.path.join(root, "multiseed_evidence", "aihub_multiseed_v1",
                           "SM*", "*", "seed_*", "profiler_raw_*.json")
    records = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as fh:
            raw = json.load(fh)
        parts = path.split(os.sep)
        soc = next(p for p in parts if p.startswith("SM8"))
        label = ID_TO_LABEL[parts[-3]]
        seed = str(int(parts[-2].split("_")[1]))
        summary = raw["execution_summary"]
        ops = raw["execution_detail"]
        by_op = {}
        for op in ops:
            key = (op["type"], op["compute_unit"])
            slot = by_op.setdefault(key, {"us": 0, "n": 0})
            slot["us"] += int(op["execution_time"])
            slot["n"] += 1
        records.append({
            "model": label,
            "soc": soc,
            "seed": seed,
            "relative_path": os.path.relpath(path, root),
            "estimated_inference_us": int(summary["estimated_inference_time"]),
            "inference_peak_bytes": int(summary["estimated_inference_peak_memory"]),
            "first_load_us": int(summary["first_load_time"]),
            "first_load_peak_bytes": int(summary["first_load_peak_memory"]),
            "warm_load_us": int(summary["warm_load_time"]),
            "warm_load_peak_bytes": int(summary["warm_load_peak_memory"]),
            "n_operators": len(ops),
            "by_op": by_op,
            "total_profiled_us": sum(v["us"] for v in by_op.values()),
        })
    if not records:
        raise SystemExit("no profiler JSON files found under multiseed_evidence/")
    return records


# --------------------------------------------------------------------------
# Archived single-seed sweeps, transcribed from the audited sweep records that
# the manuscript tabulates in Appendix A. Kept here so the archived numbers
# have exactly one definition shared by every script and the manuscript.
# --------------------------------------------------------------------------
ARCHIVED_WIDTH = {
    "variable": "channels",
    "values": [16, 24, 56, 96, 128],
    "fp32_psnr": [33.0766, 33.1790, 33.3793, 33.6470, 33.7893],
    "int8_psnr": [32.9890, 33.0793, 33.1950, 33.3196, 33.4733],
    "latency_ms": {
        "SM8850": [27.46, 28.55, 38.97, 70.88, 150.81],
        "SM8750": [34.06, 40.73, 52.38, 88.54, 162.72],
        "SM8650": [42.27, 45.14, 60.73, 109.90, 214.24],
        "SM8550": [58.39, 61.81, 79.54, 146.98, 252.82],
        "SM8450": [65.27, 71.00, 118.01, 160.86, 288.25],
    },
}

ARCHIVED_DEPTH = {
    "variable": "blocks",
    "values": [2, 4, 10, 16, 20],
    "fp32_psnr": [33.2071, 33.2749, 33.4559, 33.6565, 33.7432],
    "int8_psnr": [33.1306, 33.1741, 33.1790, 33.2343, 33.3049],
    "latency_ms": {
        "SM8850": [26.02, 29.29, 41.42, 51.03, 57.37],
        "SM8750": [38.58, 43.08, 56.32, 69.48, 78.05],
        "SM8650": [42.00, 51.92, 65.12, 80.87, 95.18],
        "SM8550": [57.98, 65.23, 89.18, 111.21, 125.55],
        "SM8450": [73.52, 90.94, 137.47, 185.51, 210.98],
    },
}

# Archived nested-skip sweep: all four configurations hold 143,744 parameters.
ARCHIVED_SKIP = {
    "configs": ["C0", "C1", "C2", "C3"],
    "n_skips": [0, 1, 2, 3],
    "fp32_psnr": [33.3921, 33.3682, 33.2606, 33.1846],
    "int8_psnr": [33.1860, 32.8798, 32.3391, 31.6041],
}

# Archived hierarchy sweeps, used only for the deployability remark.
ARCHIVED_GROUPS_PARAMS = [1917215, 3493843, 6647099, 9800355, 12953611]
ARCHIVED_GROUPS_FULLFRAME_OK = [4, 1, 0, 0, 0]   # successful profiles out of 5

# Seed-42 single-job versus ten-job repeated audit for the depth pair, from
# reproducibility_package/01_fresh_depth_b1_vs_b2/profiling_and_aihub/.
DEPTH_SINGLE_VS_REPEATED = {
    # soc: (b1_single_median, b2_single_median, b1_repeated_mean, b2_repeated_mean)
    "SM8650": (49.712, 45.686, 44.553, 45.697),
    "SM8550": (59.417, 62.409, 60.279, 62.446),
    "SM8450": (63.407, 67.964, 65.879, 70.478),
    "SM8750": (41.230, 42.752, None, None),
    "SM8850": (28.014, 29.417, None, None),
}


def mse_from_psnr(psnr_db):
    """Mean squared error implied by an RGB PSNR value on the [0, 1] range."""
    return 10.0 ** (-np.asarray(psnr_db, dtype=float) / 10.0)


def psnr_from_mse(mse):
    return -10.0 * np.log10(np.asarray(mse, dtype=float))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values, input order preserved."""
    pvals = np.asarray(pvals, dtype=float)
    m = pvals.size
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def write_csv(path, header, rows):
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)


def write_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)


# --------------------------------------------------------------------------
# Per-sample timing and per-operator cycle counts.
#
# Each shipped AI Hub profiler JSON carries, besides the summary that
# load_profiler_records() reads, two further fields:
#
#   execution_summary["all_inference_times"]  100 individual inference times
#                                             in microseconds, in execution
#                                             order, for the one profiling job;
#   execution_detail[k]["execution_cycles"]   the accelerator cycle count of
#                                             operator k, zero for an operator
#                                             that the delegate left on CPU.
#
# Forty jobs therefore supply 4,000 per-sample latencies and 1,360 per-operator
# cycle counts. The readers below expose both.
# --------------------------------------------------------------------------

# Nominal accelerator clock of each profiling target, in GHz, recovered from
# the shipped profiles themselves as cycles divided by reported operator time
# (see analysis/cycle_cost_model.py, which verifies the identity rather than
# assuming it). Three distinct clocks cover the five targets.
NOMINAL_CLOCK_GHZ = {
    "SM8450": 1.4976,
    "SM8550": 1.4976,
    "SM8650": 1.8432,
    "SM8750": 1.8432,
    "SM8850": 2.1120,
}

# Operator type -> cost class, as used by the operator budget.
OPERATOR_CLASS = {
    "RESIZE_BILINEAR": "Bilinear resize",
    "CONV_2D": "Convolution",
    "DEPTHWISE_CONV_2D": "Convolution",
    "MUL": "Element-wise",
    "ADD": "Element-wise",
    "MINIMUM": "Element-wise",
    "RELU": "Element-wise",
    "TRANSPOSE": "Layout",
    "RESHAPE": "Layout",
}

# Frame budgets a fixed-rate video pipeline has to meet, in milliseconds.
FRAME_BUDGETS_MS = {"30 fps": 1000.0 / 30.0, "24 fps": 1000.0 / 24.0,
                    "15 fps": 1000.0 / 15.0}


def _profiler_paths(root):
    pattern = os.path.join(root, "multiseed_evidence", "aihub_multiseed_v1",
                           "SM*", "*", "seed_*", "profiler_raw_*.json")
    return sorted(glob.glob(pattern))


def load_profiler_jobs(root):
    """Per-job records carrying the per-sample latencies and the operator table.

    Returns a list of dicts with model/soc/seed, the 100 per-sample inference
    times as a numpy array in milliseconds and in execution order, the
    profiler's own estimated inference time, and the full per-operator list
    with type, compute unit, reported time and cycle count.
    """
    jobs = []
    for path in _profiler_paths(root):
        with open(path) as fh:
            raw = json.load(fh)
        parts = path.split(os.sep)
        soc = next(p for p in parts if p.startswith("SM8"))
        label = ID_TO_LABEL[parts[-3]]
        seed = str(int(parts[-2].split("_")[1]))
        summary = raw["execution_summary"]
        samples = np.asarray(summary["all_inference_times"], dtype=float)
        if samples.size != 100:
            raise SystemExit(f"{path}: expected 100 per-sample times, got {samples.size}")
        ops = [{
            "type": op["type"],
            "unit": op["compute_unit"],
            "us": float(op["execution_time"]),
            "cycles": float(op["execution_cycles"]),
            "cls": OPERATOR_CLASS.get(op["type"], "Other"),
        } for op in raw["execution_detail"]]
        jobs.append({
            "model": label,
            "soc": soc,
            "seed": seed,
            "relative_path": os.path.relpath(path, root),
            "samples_ms": samples / 1000.0,
            "estimated_inference_us": float(summary["estimated_inference_time"]),
            "operators": ops,
            "operator_us": sum(o["us"] for o in ops),
            "operator_cycles": sum(o["cycles"] for o in ops),
        })
    if len(jobs) != 40:
        raise SystemExit(f"expected 40 profiling jobs, found {len(jobs)}")
    return jobs


def jobs_by_cell(jobs):
    """Group per-job records into {(model, soc): [job, ...]}."""
    cells = {}
    for job in jobs:
        cells.setdefault((job["model"], job["soc"]), []).append(job)
    return cells


# --------------------------------------------------------------------------
# Readers and constants used by the metric-invariance, screening, capacity-cost,
# quantizer-bound, percentile and equivalence analyses.
#
# Three further shipped files carry information the per-image DIV2K readers
# above do not reach:
#
#   multiseed_evidence/combined_quality_master_v1/per_seed_quality.csv
#       one row per (evaluation set, model, seed): FP32 and INT8 PSNR, SSIM and
#       LPIPS-Alex, i.e. 24 cells in which the same conversion is measured by
#       three different metrics;
#   multiseed_evidence/cross_dataset_fixed_720p_lpips_v1/<set>/<id>/seed_*/lpips.csv
#       the per-image LPIPS pairs behind those means, 100 images on Urban100 and
#       5 on Set5, which makes the perceptual contrast testable at image level;
#   reproducibility_package/02_.../checkpoints_metadata/*_quantization_summary.json
#       the exported input and output quantization scales, which fix the
#       irreducible error floor of the output quantizer itself.
# --------------------------------------------------------------------------

EVAL_SETS = ["DIV2K", "Set5", "Urban100"]
CROSS_SETS = ["Set5", "Urban100"]
SEEDS = ["42", "123", "2026"]

# Profiling targets in release order; index 1 is the oldest shipped target.
SOC_GENERATION = {"SM8450": 1, "SM8550": 2, "SM8650": 3, "SM8750": 4, "SM8850": 5}

# Standard normal quantile at the 99th percentile, used by the tail rule.
Z99 = 2.3263478740408408

# Archived nested-skip exit SQNR reported by the export audit for the two
# endpoints of the sweep, in dB. Only C0 and C3 were recorded.
ARCHIVED_SKIP_EXIT_SQNR_DB = {"C0": 10.04, "C3": -0.82}


def load_per_seed_quality(root):
    """One record per (evaluation set, model, seed) with PSNR, SSIM and LPIPS.

    Returns a list of dicts. ``eps`` is the error floor implied by the set-mean
    PSNR pair, the same moment estimator the manuscript tabulates, so the three
    metrics of a cell are all referred to one scalar.
    """
    path = os.path.join(root, "multiseed_evidence", "combined_quality_master_v1",
                        "per_seed_quality.csv")
    out = []
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            fp32 = float(row["fp32_psnr_db"])
            int8 = float(row["int8_psnr_db"])
            out.append({
                "dataset": row["dataset"],
                "model": row["model"],
                "seed": str(int(row["seed"])),
                "n_images": int(row["images"]),
                "fp32_psnr": fp32,
                "int8_psnr": int8,
                "psnr_drop": fp32 - int8,
                "fp32_ssim": float(row["fp32_ssim"]),
                "int8_ssim": float(row["int8_ssim"]),
                "ssim_drop": float(row["ssim_drop"]),
                "fp32_lpips": float(row["fp32_lpips"]),
                "int8_lpips": float(row["int8_lpips"]),
                "lpips_drop": float(row["lpips_delta"]),
                "eps": float(mse_from_psnr(int8) - mse_from_psnr(fp32)),
            })
    if len(out) != 24:
        raise SystemExit(f"{path}: expected 24 cells, got {len(out)}")
    return out


def load_div2k_eps_moment(root):
    """Return {label: eps} from the locked-protocol seed-42 set means.

    This is the estimator Table III reports: the difference of the mean squared
    errors implied by the two set-mean PSNR values.
    """
    data = load_div2k_per_image(root)
    out = {}
    for label, d in data.items():
        fp32 = float(d["fp32_psnr"].mean())
        int8 = float(d["int8_psnr"].mean())
        out[label] = float(mse_from_psnr(int8) - mse_from_psnr(fp32))
    return out


def load_output_quantization(root):
    """Return {label: {input_scale, output_scale, ...}} from the export summaries.

    Only the global-skip sub-package ships the converter's quantization summary;
    both graphs there were exported by the same pipeline as the depth pair, and
    the scales recorded are the pure-integer input and output scales of the
    deployed INT8 graph.
    """
    base = os.path.join(root, "reproducibility_package",
                        "02_fresh_global_skip_vs_baseline", "checkpoints_metadata")
    out = {}
    for stem, label in (("baseline", "Baseline"), ("skip", "GlobalSkip")):
        path = os.path.join(base, f"{stem}_quantization_summary.json")
        with open(path) as fh:
            d = json.load(fh)
        out[label] = {
            "input_scale": float(d["input_quantization"]["scale"]),
            "input_zero_point": int(d["input_quantization"]["zero_point"]),
            "output_scale": float(d["output_quantization"]["scale"]),
            "output_zero_point": int(d["output_quantization"]["zero_point"]),
            "format": d["quantization_format"],
            "calibration_samples": int(d["calibration_manifest"]["samples"]),
            "relative_path": os.path.relpath(path, root),
        }
    return out


def fit_eps_least_squares(fp32_psnr, int8_psnr):
    """Per-image least-squares fit of the one-parameter floor, in error power."""
    from scipy.optimize import minimize_scalar

    fp32_psnr = np.asarray(fp32_psnr, dtype=float)
    int8_psnr = np.asarray(int8_psnr, dtype=float)
    m0 = mse_from_psnr(fp32_psnr)
    observed = fp32_psnr - int8_psnr

    def objective(eps):
        return float(np.sum((observed - 10.0 * np.log10(1.0 + eps / m0)) ** 2))

    return float(minimize_scalar(objective, bounds=(1e-10, 1e-2),
                                 method="bounded").x)


def kendall_tau_of_orderings(order_a, order_b):
    """Kendall's tau between two orderings of the same labels."""
    from scipy import stats as _st

    rank_b = {label: i for i, label in enumerate(order_b)}
    return float(_st.kendalltau([rank_b[label] for label in order_a],
                                list(range(len(order_a)))).statistic)


def power_law_fit(x, y):
    """Fit y = a * x**b in log-log space; return (b, log a, r2)."""
    from scipy import stats as _st

    lx = np.log(np.asarray(x, dtype=float))
    ly = np.log(np.asarray(y, dtype=float))
    res = _st.linregress(lx, ly)
    return float(res.slope), float(res.intercept), float(res.rvalue ** 2)


# --------------------------------------------------------------------------
# The repeated-job profiling grid and the compiled-graph audits.
#
# Two further bodies of shipped evidence carry information none of the readers
# above reach:
#
#   reproducibility_package/0{1,2}_*/profiling_and_aihub/all_jobs.json
#       the two repeated-job audits, 100 jobs each: the full
#       4 configurations x 5 targets x 10 independent jobs grid of the seed-42
#       checkpoints, every job carrying its own 100 per-sample inference times
#       and its submission and completion timestamps. That is 20,000 per-sample
#       times, five times the 4,000 the multi-seed profiles hold, and the only
#       shipped grid with enough jobs per cell to ask whether a latency
#       statistic reproduces, whether the job is a real level of variation, and
#       whether a shared device farm drifts over a session.
#
#   reproducibility_package/01_*/checkpoints_metadata/B{1,2}_summary.json
#   reproducibility_package/02_*/checkpoints_metadata/{baseline,skip}_graph_audit.json
#       the compiled INT8 graph of each of the four configurations: operator
#       counts by type and tensor counts by dtype. These are available before
#       any image is evaluated, which makes a structural proxy for eps testable
#       against the measured floor.
# --------------------------------------------------------------------------

REPEATED_STUDIES = {
    "01_fresh_depth_b1_vs_b2": {"B1": "B1", "B2": "B2"},
    "02_fresh_global_skip_vs_baseline": {"baseline": "Baseline",
                                         "global_skip": "GlobalSkip"},
}
N_REPEATED_JOBS = 200
N_JOBS_PER_CELL = 10


def load_repeated_jobs(root):
    """The 4 x 5 x 10 repeated-job profiling grid of the seed-42 checkpoints.

    Returns a list of 200 dicts, each with model/soc/run, the job identifier,
    the submission and completion timestamps, the compiled operator counts, the
    reported peak memory, and the job's own 100 per-sample inference times as a
    numpy array in milliseconds and in execution order.
    """
    jobs = []
    for subdir, key_map in REPEATED_STUDIES.items():
        path = os.path.join(root, "reproducibility_package", subdir,
                            "profiling_and_aihub", "all_jobs.json")
        with open(path) as fh:
            raw = json.load(fh)
        for rec in raw:
            lat = rec["latency"]
            samples = np.asarray(lat["all_inference_times_ms"], dtype=float)
            if samples.size != 100:
                raise SystemExit(f"{path}: job {rec['job_id']} has "
                                 f"{samples.size} per-sample times, expected 100")
            jobs.append({
                "study": subdir,
                "model": key_map[rec["model_key"]],
                "soc": rec["soc"],
                "run": int(rec["run_idx"]),
                "job_id": rec["job_id"],
                "status": rec["status"],
                "submitted_utc": rec["submission_time_utc"],
                "completed_utc": rec.get("completion_time_utc"),
                "peak_memory_mb": rec.get("peak_memory_mb"),
                "partitions": rec.get("partitions") or [],
                "cpu_fallback_operators": rec.get("cpu_fallback_operators") or [],
                "n_operators": int(rec["operator_counts"]["total"]),
                "n_npu": int(rec["operator_counts"]["npu"]),
                "n_cpu": int(rec["operator_counts"]["cpu"]),
                "relative_path": os.path.join(
                    "reproducibility_package", subdir,
                    "profiling_and_aihub", "all_jobs.json"),
                "samples_ms": samples,
            })
    if len(jobs) != N_REPEATED_JOBS:
        raise SystemExit(f"expected {N_REPEATED_JOBS} repeated jobs, "
                         f"found {len(jobs)}")
    if not all(j["status"] == "SUCCESS" for j in jobs):
        raise SystemExit("repeated-job grid contains a job that did not succeed")
    return jobs


def repeated_cells(jobs):
    """Group the repeated-job grid into {(model, soc): [job, ...]}, run-ordered."""
    cells = {}
    for job in jobs:
        cells.setdefault((job["model"], job["soc"]), []).append(job)
    for key in cells:
        cells[key].sort(key=lambda j: j["run"])
        if len(cells[key]) != N_JOBS_PER_CELL:
            raise SystemExit(f"cell {key} has {len(cells[key])} jobs, "
                             f"expected {N_JOBS_PER_CELL}")
    return cells


def job_statistics(samples_ms):
    """Every latency statistic a deployment paper might report, from one job."""
    s = np.asarray(samples_ms, dtype=float)
    mean = float(s.mean())
    p99 = float(np.percentile(s, 99))
    return {
        "mean": mean,
        "median": float(np.median(s)),
        "minimum": float(s.min()),
        "maximum": float(s.max()),
        "p95": float(np.percentile(s, 95)),
        "p99": p99,
        "std": float(s.std(ddof=1)),
        "iqr": float(np.percentile(s, 75) - np.percentile(s, 25)),
        "cv": float(s.std(ddof=1) / mean),
        "p99_over_mean": float(p99 / mean),
    }


# Location statistics first, then the dispersion statistics, which is the
# ordering the reproducibility result below turns out to follow.
JOB_STATISTICS = ["minimum", "mean", "median", "p95", "p99", "maximum",
                  "cv", "std", "iqr", "p99_over_mean"]

# The two contrasts the repeated-job audits were run to settle. Each is
# (A, B) with the manuscript's sign convention: negative favours A.
REPEATED_PAIRS = [("B1", "B2"), ("GlobalSkip", "Baseline")]


def load_graph_audits(root):
    """Compiled INT8 graph audit of each of the four fresh configurations.

    Returns {label: {"total_operators", "total_tensors", "operator_counts",
    "tensor_type_counts"}}. Available from the export alone, before any
    evaluation image is seen.
    """
    rp = os.path.join(root, "reproducibility_package")
    audits = {}
    for label in ("B1", "B2"):
        path = os.path.join(rp, "01_fresh_depth_b1_vs_b2",
                            "checkpoints_metadata", f"{label}_summary.json")
        with open(path) as fh:
            audits[label] = json.load(fh)["int8_export"]["graph_audit"]
    for label, stem in (("Baseline", "baseline"), ("GlobalSkip", "skip")):
        path = os.path.join(rp, "02_fresh_global_skip_vs_baseline",
                            "checkpoints_metadata", f"{stem}_graph_audit.json")
        with open(path) as fh:
            audits[label] = json.load(fh)
    for label, audit in audits.items():
        for field in ("total_operators", "total_tensors", "operator_counts",
                      "tensor_type_counts"):
            if field not in audit:
                raise SystemExit(f"graph audit for {label} lacks {field}")
    return audits


def graph_features(audit):
    """The structural counts a reader can take from a compiled graph."""
    counts = audit["operator_counts"]
    conv = counts.get("CONV_2D", 0) + counts.get("DEPTHWISE_CONV_2D", 0)
    arithmetic = conv + counts.get("MUL", 0) + counts.get("ADD", 0)
    return {
        "total_operators": int(audit["total_operators"]),
        "int8_tensors": int(audit["tensor_type_counts"]["INT8"]),
        "arithmetic_operators": int(arithmetic),
        "convolutions": int(conv),
    }


# The archived nested-skip sweep's compiled operator counts, from the graph
# diagnostics Appendix A tabulates: C0 compiles to 51 operators and each added
# nested skip contributes one Add, giving 51, 52, 53, 54. Parameter count is
# held at 143,744 throughout, so this sweep is the one axis on which a
# structural count and the measured floor can disagree.
ARCHIVED_SKIP_OPERATORS = [51, 52, 53, 54]


# --------------------------------------------------------------------------
# Delegate partitions, peak memory and the architecture-invariant operator
# core.
#
# Three further fields of the shipped evidence are read only by the analyses
# added here:
#
#   reproducibility_package/0{1,2}_*/profiling_and_aihub/all_jobs.json
#       every one of the 200 repeated jobs carries, besides its 100 per-sample
#       times, the delegate partition table with the reported operator time of
#       each NPU and CPU island, the per-operator time of each CPU-delegated
#       operator, and the job's own reported peak inference memory. Ten
#       independent jobs per cell therefore make the reproducibility of a
#       memory figure and of a partition's cost measurable, which the
#       per-sample record cannot show.
#
#   multiseed_evidence/aihub_multiseed_v1/.../profiler_raw_*.json
#       the per-operator cycle counts already read by load_profiler_jobs,
#       resolved by operator type rather than by cost class, which is what
#       separates the operators whose cost belongs to the export from those
#       whose cost belongs to the architecture.
# --------------------------------------------------------------------------

# Operators whose cycle count the reconstruction-cost analysis found to be a
# property of the output size and the target rather than of the architecture.
# The invariance is tested rather than assumed by invariant_cycle_core.py.
EXPORT_CORE_TYPES = ("RESIZE_BILINEAR", "RELU", "TRANSPOSE")

# A job's first inference sample is a cold reading; warmup_transient.py
# measures the transient and this is the discard it settles on.
WARMUP_DISCARD = 10


def partition_times_us(job):
    """Reported operator time of the NPU and CPU islands of one repeated job.

    The delegate splits the compiled graph into contiguous partitions, each
    assigned to one backend. Returns (npu_us, cpu_us) summed over partitions.
    """
    npu = sum(float(p["total_time_us"]) for p in job["partitions"]
              if p["backend"] == "NPU")
    cpu = sum(float(p["total_time_us"]) for p in job["partitions"]
              if p["backend"] == "CPU")
    return npu, cpu


def icc1(groups):
    """One-way random-effects ICC(1) over groups of equal size.

    ``groups`` is a sequence of equal-length arrays, one per cell. Returns the
    share of the total variance that lies between cells, which is 1 when a
    statistic reproduces exactly across the repeated measurements of a cell
    and 0 when the repeated measurements carry all of it.
    """
    arrays = [np.asarray(g, dtype=float) for g in groups]
    k = arrays[0].size
    n = len(arrays)
    if any(a.size != k for a in arrays):
        raise SystemExit("icc1: groups must have equal size")
    grand = np.concatenate(arrays).mean()
    msb = k * sum((a.mean() - grand) ** 2 for a in arrays) / (n - 1)
    msw = sum(((a - a.mean()) ** 2).sum() for a in arrays) / (n * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))


def split_half(groups, estimator):
    """Pearson r of ``estimator`` on the first and second half of each group."""
    first = np.array([estimator(np.asarray(g, dtype=float)[:len(g) // 2])
                      for g in groups])
    second = np.array([estimator(np.asarray(g, dtype=float)[len(g) // 2:])
                       for g in groups])
    r = np.corrcoef(first, second)[0, 1]
    rel = np.median(np.abs(first - second) / ((first + second) / 2.0))
    return float(r), float(100.0 * rel)


def jobs_needed(cv_pct, rel_difference_pct, z=2.80):
    """Jobs per arm for 80% power at alpha=0.05 on a relative difference.

    The same two-sample normal rule the manuscript's job-count budget uses:
    n >= 2 (z CV / d)^2 with z = 2.80 for 80% power at a two-sided 5% level.
    """
    return 2.0 * (z * float(cv_pct) / float(rel_difference_pct)) ** 2


def operator_type_cycles(job, unit="NPU"):
    """{operator type: summed cycles} for one multi-seed profiling job."""
    out = {}
    for op in job["operators"]:
        if unit is not None and op["unit"] != unit:
            continue
        out[op["type"]] = out.get(op["type"], 0.0) + op["cycles"]
    return out
