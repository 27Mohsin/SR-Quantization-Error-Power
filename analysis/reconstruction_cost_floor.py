#!/usr/bin/env python3
"""Is the dominant operator's cost a bandwidth floor or a lowering defect?

The operator budget puts one bilinear resize at the majority of profiled
operator time and bounds any repair of it by an Amdahl figure. That bound is
the right answer to "what if the operator were free", but it is the wrong
answer to the question a designer actually asks, which is "what would this
operator cost if it were lowered as well as the cheapest operator that touches
the same tensor". The profiles answer that one directly, and the answer is not
the Amdahl figure.

Every exported graph here ends with operators that make a single pass over the
full 3840x2160x3 output tensor: the element-wise add that joins the bilinear
image to the reconstructed residual, and the clip that follows it. Those
operators are measured on the same silicon, by the same profiler, in the same
job as the resize that produces the tensor. Their cost per output pixel is
therefore an empirical floor for "write the output tensor once" on this stack,
with no modelling assumption at all, and the resize can be priced against it.

Three quantities come out of the forty profiles:

  1. the resize's cycle count per target, which is the same for every model in
     the study to within a fraction of a per cent across a 6.85x parameter
     range, so the reconstruction cost is a property of the export and the
     target rather than of the architecture;

  2. the cost per output pixel of the resize and of the full-tensor
     element-wise operators, whose ratio localizes the available headroom;

  3. that floor in milliseconds of accelerator time per target, which is the
     quantity to compare with a published end-to-end runtime.

Cycle counts are the profiler's own, divided by the nominal clock the cycle
accounting identity recovers per target (see cycle_cost_model.py). The three
CPU-delegated layout operators carry no cycle count and are excluded here;
they are priced separately in cpu_fallback_cost.py.

Usage:  python3 -I analysis/reconstruction_cost_floor.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

# The locked deployment workload. Both figures are fixed by the protocol of
# Section III and are not free parameters.
OUT_W, OUT_H = 3840, 2160
OUT_PIXELS = OUT_W * OUT_H
CHANNELS = 3

# Output sizes the per-output-pixel figures are extrapolated to, as a screening
# rule only. The measured point is 3840x2160.
SCREEN_SIZES = [("1280x720", 1280, 720), ("1920x1080", 1920, 1080),
                ("2560x1440", 2560, 1440), ("3840x2160", 3840, 2160),
                ("7680x4320", 7680, 4320)]


def full_tensor_operators(job):
    """The operators of one job that make a single pass over the output tensor.

    The exported graph is head -> body -> depth-to-space -> add image residual
    -> clip. Everything from the residual add onward works on the full output
    tensor; everything before the depth-to-space works on the 1280x720 body.
    The resize that produces the image residual is the first operator of the
    graph and also writes the full output tensor.

    Returns (resize, exit_add, clip_relu), each a per-operator dict or None.
    """
    ops = job["operators"]
    resize = [o for o in ops if o["type"] == "RESIZE_BILINEAR"]
    if len(resize) != 1:
        raise SystemExit(f"{job['relative_path']}: expected one RESIZE_BILINEAR, "
                         f"found {len(resize)}")
    adds = [o for o in ops if o["type"] == "ADD"]
    relus = [o for o in ops if o["type"] == "RELU"]
    # The exit add is the last ADD in execution order: it is the one that adds
    # the bilinear image to the reconstructed residual at output resolution.
    # The RELU is the lower half of the output clip_by_value and is the last
    # operator of the graph.
    return resize[0], (adds[-1] if adds else None), (relus[-1] if relus else None)


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    jobs = cio.load_profiler_jobs(root)

    # ---------------- 1. is the resize model-independent? ------------------
    per_target = {}
    for soc in cio.SOCS:
        sel = [j for j in jobs if j["soc"] == soc]
        resize_cycles = np.array([full_tensor_operators(j)[0]["cycles"] for j in sel])
        add_cycles = np.array([full_tensor_operators(j)[1]["cycles"] for j in sel])
        relu_cycles = np.array([full_tensor_operators(j)[2]["cycles"] for j in sel])
        # Model-to-model spread of the resize within this target, over the four
        # configurations, each averaged over its two profiling jobs.
        by_model = {}
        for model in cio.MODEL_ORDER:
            cyc = [full_tensor_operators(j)[0]["cycles"]
                   for j in sel if j["model"] == model]
            by_model[model] = float(np.mean(cyc))
        spread = max(by_model.values()) / min(by_model.values())
        clock = cio.NOMINAL_CLOCK_GHZ[soc]
        per_target[soc] = {
            "soc": soc,
            "generation_index": cio.SOC_GENERATION[soc],
            "n_jobs": len(sel),
            "nominal_clock_ghz": clock,
            "resize_cycles_mean": float(resize_cycles.mean()),
            "resize_cycles_cv": float(resize_cycles.std(ddof=1) / resize_cycles.mean()),
            "resize_model_to_model_spread": float(spread),
            "resize_cycles_per_output_pixel": float(resize_cycles.mean() / OUT_PIXELS),
            "exit_add_cycles_per_output_pixel": float(add_cycles.mean() / OUT_PIXELS),
            "clip_relu_cycles_per_output_pixel": float(relu_cycles.mean() / OUT_PIXELS),
            "resize_over_exit_add": float(resize_cycles.mean() / add_cycles.mean()),
            "resize_over_clip_relu": float(resize_cycles.mean() / relu_cycles.mean()),
            # One full-tensor pass, in milliseconds of accelerator time at the
            # nominal clock. The add is the cheapest such pass measured and the
            # clip the dearest, so the pair brackets the floor.
            "one_pass_add_ms": float(add_cycles.mean() / (clock * 1e9) * 1e3),
            "one_pass_clip_ms": float(relu_cycles.mean() / (clock * 1e9) * 1e3),
            "resize_ms": float(resize_cycles.mean() / (clock * 1e9) * 1e3),
        }

    rows = [per_target[s] for s in cio.SOCS]
    ratio_add = [r["resize_over_exit_add"] for r in rows]
    ratio_clip = [r["resize_over_clip_relu"] for r in rows]
    floor_lo = [r["one_pass_add_ms"] for r in rows]
    floor_hi = [r["one_pass_clip_ms"] for r in rows]

    # ---------------- 2. what the floor leaves of a frame budget -----------
    budget_rows = []
    for label, budget in cio.FRAME_BUDGETS_MS.items():
        budget_rows.append({
            "frame_budget": label,
            "budget_ms": budget,
            "floor_share_min": float(min(floor_lo) / budget),
            "floor_share_max": float(max(floor_hi) / budget),
            "resize_share_min": float(min(r["resize_ms"] for r in rows) / budget),
            "resize_share_max": float(max(r["resize_ms"] for r in rows) / budget),
        })

    # ---------------- 3. inference peak memory per output pixel ------------
    # Memory is the third cost that the output tensor, not the weight count,
    # sets. Reported per output pixel so it transfers to another output size.
    mem_rows = []
    records = cio.load_profiler_records(root)
    peaks = {}
    for rec in records:
        peaks.setdefault(rec["model"], []).append(rec["inference_peak_bytes"])
    for model in cio.MODEL_ORDER:
        a = np.asarray(peaks[model], dtype=float)
        mem_rows.append({
            "model": model,
            "params": cio.PARAMS[model],
            "n_profiles": int(a.size),
            "inference_peak_mib": float(a.mean() / 1024 ** 2),
            "bytes_per_output_pixel": float(a.mean() / OUT_PIXELS),
            "output_tensors_held": float(a.mean() / (OUT_PIXELS * CHANNELS)),
        })
    bpp = [r["bytes_per_output_pixel"] for r in mem_rows]
    param_range = (max(r["params"] for r in mem_rows)
                   / min(r["params"] for r in mem_rows))

    screen_rows = []
    for label, w, h in SCREEN_SIZES:
        screen_rows.append({
            "output_size": label,
            "output_pixels": w * h,
            "measured": label == f"{OUT_W}x{OUT_H}",
            "inference_peak_mib_min": float(min(bpp) * w * h / 1024 ** 2),
            "inference_peak_mib_max": float(max(bpp) * w * h / 1024 ** 2),
        })

    # ---------------- 4. where the generational gain lands -----------------
    # The compiled cycle count of each operator class, oldest target against
    # newest. This says which class the vendor's compiler improved, and the
    # answer is not the class that dominates the budget.
    cls_rows = []
    classes = sorted({o["cls"] for j in jobs for o in j["operators"]
                      if o["unit"] == "NPU"})
    for cls in classes:
        def cycles(soc):
            vals = []
            for j in jobs:
                if j["soc"] != soc:
                    continue
                vals.append(sum(o["cycles"] for o in j["operators"]
                                if o["unit"] == "NPU" and o["cls"] == cls))
            return float(np.mean(vals))
        oldest, newest = cycles(cio.SOCS[0]), cycles(cio.SOCS[-1])
        if oldest <= 0 or newest <= 0:
            continue
        cls_rows.append({
            "operator_class": cls,
            "cycles_oldest_target": oldest,
            "cycles_newest_target": newest,
            "compiled_cycle_ratio_oldest_over_newest": float(oldest / newest),
        })
    total_oldest = sum(r["cycles_oldest_target"] for r in cls_rows)
    for r in cls_rows:
        r["share_of_cycles_oldest_target"] = float(r["cycles_oldest_target"] / total_oldest)
    cls_rows.sort(key=lambda r: -r["share_of_cycles_oldest_target"])

    # ---------------- outputs ----------------------------------------------
    cio.write_csv(
        os.path.join(out_dir, "reconstruction_cost_floor.csv"),
        ["soc", "generation_index", "nominal_clock_ghz",
         "resize_cycles_per_output_pixel", "exit_add_cycles_per_output_pixel",
         "clip_relu_cycles_per_output_pixel", "resize_over_exit_add",
         "resize_over_clip_relu", "resize_cycles_cv",
         "resize_model_to_model_spread", "one_pass_add_ms", "one_pass_clip_ms",
         "resize_ms"],
        [[r["soc"], r["generation_index"], f"{r['nominal_clock_ghz']:.4f}",
          f"{r['resize_cycles_per_output_pixel']:.4f}",
          f"{r['exit_add_cycles_per_output_pixel']:.4f}",
          f"{r['clip_relu_cycles_per_output_pixel']:.4f}",
          f"{r['resize_over_exit_add']:.2f}", f"{r['resize_over_clip_relu']:.2f}",
          f"{r['resize_cycles_cv']:.5f}", f"{r['resize_model_to_model_spread']:.5f}",
          f"{r['one_pass_add_ms']:.3f}", f"{r['one_pass_clip_ms']:.3f}",
          f"{r['resize_ms']:.2f}"] for r in rows])

    cio.write_csv(
        os.path.join(out_dir, "output_pixel_memory_law.csv"),
        ["model", "params", "n_profiles", "inference_peak_mib",
         "bytes_per_output_pixel", "output_tensors_held"],
        [[r["model"], r["params"], r["n_profiles"],
          f"{r['inference_peak_mib']:.1f}", f"{r['bytes_per_output_pixel']:.2f}",
          f"{r['output_tensors_held']:.1f}"] for r in mem_rows])

    cio.write_csv(
        os.path.join(out_dir, "output_size_screening.csv"),
        ["output_size", "output_pixels", "measured",
         "inference_peak_mib_min", "inference_peak_mib_max"],
        [[r["output_size"], r["output_pixels"], int(r["measured"]),
          f"{r['inference_peak_mib_min']:.0f}", f"{r['inference_peak_mib_max']:.0f}"]
         for r in screen_rows])

    cio.write_csv(
        os.path.join(out_dir, "generational_cycle_by_class.csv"),
        ["operator_class", "share_of_cycles_oldest_target",
         "cycles_oldest_target", "cycles_newest_target",
         "compiled_cycle_ratio_oldest_over_newest"],
        [[r["operator_class"], f"{r['share_of_cycles_oldest_target']:.4f}",
          f"{r['cycles_oldest_target']:.0f}", f"{r['cycles_newest_target']:.0f}",
          f"{r['compiled_cycle_ratio_oldest_over_newest']:.3f}"] for r in cls_rows])

    cio.write_json(os.path.join(out_dir, "reconstruction_cost_floor.json"), {
        "workload": {"output_width": OUT_W, "output_height": OUT_H,
                     "output_pixels": OUT_PIXELS, "channels": CHANNELS},
        "n_jobs": len(jobs),
        "per_target": rows,
        "resize_over_exit_add_range": [min(ratio_add), max(ratio_add)],
        "resize_over_clip_relu_range": [min(ratio_clip), max(ratio_clip)],
        "one_full_tensor_pass_ms_range": [min(floor_lo), max(floor_hi)],
        "resize_model_to_model_spread_max": max(
            r["resize_model_to_model_spread"] for r in rows),
        "resize_cycles_cv_range": [min(r["resize_cycles_cv"] for r in rows),
                                   max(r["resize_cycles_cv"] for r in rows)],
        "frame_budget_shares": budget_rows,
        "memory_per_output_pixel": mem_rows,
        "bytes_per_output_pixel_range": [min(bpp), max(bpp)],
        "bytes_per_output_pixel_spread": max(bpp) / min(bpp),
        "parameter_range_covered": param_range,
        "output_size_screening": screen_rows,
        "generational_cycle_by_class": cls_rows,
    })

    print(f"output tensor: {OUT_PIXELS} pixels, {OUT_PIXELS*CHANNELS} int8 elements\n")
    print("the reconstruction resize is a property of the export, not the model:")
    print(f"  within-target spread over the four configurations, max "
          f"{max(r['resize_model_to_model_spread'] for r in rows):.4f}x "
          f"across a {param_range:.2f}x parameter range")
    print(f"  job-to-job CV of its cycle count: "
          f"{100*min(r['resize_cycles_cv'] for r in rows):.2f}-"
          f"{100*max(r['resize_cycles_cv'] for r in rows):.2f}%\n")
    print("cost per output pixel, in cycles, and the headroom it implies:")
    for r in rows:
        print(f"  {r['soc']}: resize {r['resize_cycles_per_output_pixel']:6.3f}  "
              f"exit add {r['exit_add_cycles_per_output_pixel']:.3f}  "
              f"clip {r['clip_relu_cycles_per_output_pixel']:.3f}  ->  "
              f"{r['resize_over_exit_add']:5.1f}x / {r['resize_over_clip_relu']:4.1f}x")
    print(f"\nthe resize costs {min(ratio_add):.1f}-{max(ratio_add):.1f}x a full-output "
          f"element-wise pass and {min(ratio_clip):.1f}-{max(ratio_clip):.1f}x the clip")
    print(f"one full-output-tensor pass costs {min(floor_lo):.2f}-{max(floor_hi):.2f} ms "
          f"of accelerator time across the five targets")
    print("\ninference peak memory is set by the output tensor, not the weights:")
    for r in mem_rows:
        print(f"  {r['model']:11s} {r['params']:>7} params  "
              f"{r['inference_peak_mib']:6.1f} MiB  "
              f"{r['bytes_per_output_pixel']:5.2f} B/output pixel  "
              f"({r['output_tensors_held']:.1f} output tensors)")
    print(f"  {min(bpp):.2f}-{max(bpp):.2f} B/output pixel, a {max(bpp)/min(bpp):.2f}x "
          f"spread over a {param_range:.2f}x parameter range")
    print("\ncompiled cycles, oldest target over newest, by operator class:")
    for r in cls_rows:
        print(f"  {r['operator_class']:16s} "
              f"{100*r['share_of_cycles_oldest_target']:5.1f}% of cycles  "
              f"{r['compiled_cycle_ratio_oldest_over_newest']:.2f}x")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
