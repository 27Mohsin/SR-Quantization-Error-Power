#!/usr/bin/env python3
"""How far above the best attainable floor do the measured graphs sit?

The error floor of Section VI is an empirical quantity, fitted per graph. One
part of it is not empirical. Every graph in this work is exported with a
pure-integer output tensor whose quantization step the converter records, and
rounding a continuous-valued reconstruction onto that grid adds an error power
of its own. Under the standard high-resolution approximation, in which the
rounding error is uniform on one step, that power is step^2 / 12 and it is
present whatever happens inside the graph.

That gives the error-floor axis an absolute reference it otherwise lacks:

    eps >= eps_min = step^2 / 12,

so a measured eps can be reported as a multiple of eps_min, and the ratio
eps_min / eps is a quantization efficiency between zero and one that says how
much of the measured floor is avoidable in principle. The best attainable PTQ
loss on a given evaluation set follows from eps_min and the set's FP32 error
power alone.

The bound is a property of the export, not of this work's models: any INT8 SR
graph whose output tensor carries the same step inherits it.

Usage:  python3 -I analysis/quantizer_floor_bound.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    quant = cio.load_output_quantization(root)
    steps = sorted({v["output_scale"] for v in quant.values()})
    if len(steps) != 1:
        raise SystemExit(f"expected one output step, found {steps}")
    step = steps[0]
    eps_min = step ** 2 / 12.0
    noise_psnr_min = float(-10 * np.log10(eps_min))

    eps_div2k = cio.load_div2k_eps_moment(root)
    per_image = cio.load_div2k_per_image(root)
    cells = cio.load_per_seed_quality(root)

    rows = []
    for model in cio.MODEL_ORDER:
        eps = eps_div2k[model]
        fp32_mse = float(cio.mse_from_psnr(per_image[model]["fp32_psnr"].mean()))
        measured_loss = float(10 * np.log10(1.0 + eps / fp32_mse))
        best_loss = float(10 * np.log10(1.0 + eps_min / fp32_mse))
        rows.append({
            "model": model,
            "dataset": "DIV2K",
            "eps": eps,
            "noise_psnr_db": float(-10 * np.log10(eps)),
            "eps_over_eps_min": eps / eps_min,
            "headroom_db": float(10 * np.log10(eps / eps_min)),
            "quantization_efficiency": eps_min / eps,
            "measured_ptq_loss_db": measured_loss,
            "attainable_ptq_loss_db": best_loss,
            "loss_reducible_by_factor": measured_loss / best_loss,
        })

    # The same bound applied to the two held-out evaluation sets, whose FP32
    # scales differ by 5.4 dB, shows that the attainable loss is a property of
    # the set as much as of the quantizer.
    set_rows = []
    for dataset in cio.CROSS_SETS:
        fp32 = float(np.mean([c["fp32_psnr"] for c in cells
                              if c["dataset"] == dataset]))
        fp32_mse = float(cio.mse_from_psnr(fp32))
        set_rows.append({
            "dataset": dataset,
            "mean_fp32_psnr_db": fp32,
            "attainable_ptq_loss_db": float(10 * np.log10(1.0 + eps_min / fp32_mse)),
        })
    div_fp32 = float(np.mean([per_image[m]["fp32_psnr"].mean()
                              for m in cio.MODEL_ORDER]))
    set_rows.insert(0, {
        "dataset": "DIV2K",
        "mean_fp32_psnr_db": div_fp32,
        "attainable_ptq_loss_db":
            float(10 * np.log10(1.0 + eps_min / cio.mse_from_psnr(div_fp32))),
    })

    cio.write_csv(
        os.path.join(out_dir, "quantizer_floor_bound.csv"),
        ["model", "eps", "noise_psnr_db", "eps_over_eps_min", "headroom_db",
         "quantization_efficiency", "measured_ptq_loss_db",
         "attainable_ptq_loss_db", "loss_reducible_by_factor"],
        [[r["model"], f"{r['eps']:.6e}", f"{r['noise_psnr_db']:.2f}",
          f"{r['eps_over_eps_min']:.2f}", f"{r['headroom_db']:.2f}",
          f"{r['quantization_efficiency']:.4f}",
          f"{r['measured_ptq_loss_db']:.4f}",
          f"{r['attainable_ptq_loss_db']:.4f}",
          f"{r['loss_reducible_by_factor']:.2f}"] for r in rows],
    )
    cio.write_csv(
        os.path.join(out_dir, "quantizer_floor_bound_per_set.csv"),
        ["dataset", "mean_fp32_psnr_db", "attainable_ptq_loss_db"],
        [[r["dataset"], f"{r['mean_fp32_psnr_db']:.4f}",
          f"{r['attainable_ptq_loss_db']:.4f}"] for r in set_rows],
    )
    cio.write_json(os.path.join(out_dir, "quantizer_floor_bound.json"), {
        "output_step": step,
        "output_step_reciprocal": 1.0 / step,
        "eps_min": eps_min,
        "eps_min_noise_psnr_db": noise_psnr_min,
        "assumption": "uniform rounding error on one output step "
                      "(high-resolution quantization approximation)",
        "export_records": quant,
        "per_model": rows,
        "per_evaluation_set": set_rows,
        "eps_over_eps_min_range": [min(r["eps_over_eps_min"] for r in rows),
                                   max(r["eps_over_eps_min"] for r in rows)],
        "quantization_efficiency_range": [
            min(r["quantization_efficiency"] for r in rows),
            max(r["quantization_efficiency"] for r in rows)],
    })

    print(f"output quantization step {step:.9f} (1/{1.0/step:.1f})")
    print(f"irreducible floor eps_min = step^2/12 = {eps_min:.4e} "
          f"({noise_psnr_min:.2f} dB equivalent noise PSNR)")
    print("\nmeasured floors against that bound, locked DIV2K protocol:")
    for r in rows:
        print(f"  {r['model']:11s} eps={r['eps']*1e6:6.3f}e-6 = "
              f"{r['eps_over_eps_min']:5.2f}x eps_min "
              f"({r['headroom_db']:5.2f} dB of headroom), efficiency "
              f"{r['quantization_efficiency']:.3f}; "
              f"loss {r['measured_ptq_loss_db']:.4f} dB against an attainable "
              f"{r['attainable_ptq_loss_db']:.4f} dB")
    print("\nattainable loss depends on the evaluation set as well:")
    for r in set_rows:
        print(f"  {r['dataset']:9s} mean FP32 {r['mean_fp32_psnr_db']:.4f} dB -> "
              f"attainable PTQ loss {r['attainable_ptq_loss_db']:.4f} dB")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
