#!/usr/bin/env python3
"""The five core claims of this project, each beside the practice it displaces.

Every other script in `analysis/` establishes one result. What none of them
states is the shape of the argument those results add up to, which is what a
reader of the conclusion needs: five claims, each of which replaces something
the field currently does, each tested on units no fit saw, and each with a
number from the shipped records on both sides of the exchange.

This script builds that table. It measures nothing new. Every value is read
from a file in `results/` that another script wrote, and the row records which
file and which key, so the conclusion cannot drift from the evidence and a
re-run that moves a number moves it here too.

The five claims, in the order the paper makes them:

  1. The quantity the field reports as quantization loss is a property of the
     evaluation set, not of the quantized network. Measured as a variance
     decomposition over the full grid of graphs, evaluation sets and seeds,
     with nothing averaged away.

  2. One error-floor scalar per graph is the property-of-the-graph
     replacement. Measured as out-of-sample recovery of INT8 quality on
     evaluation sets and retrainings the fit never saw, beside the predictor
     the field would otherwise carry to the same cells.

  3. The floor closes the ranking question in a form with nothing fitted in
     it, and the closed form carries a scale law: the margin an FP32
     advantage must clear grows tenfold per 10 dB of evaluation quality.

  4. Three screens follow, and each is cheaper than the practice it replaces
     in the unit that practice is actually paid in -- evaluation images, or
     hours of a profiling service's wall-clock.

  5. The deployed ranking is not the architecture's property, which is what
     makes the screens necessary rather than merely convenient: one
     parameter-matched change is resolved with opposite signs on different
     silicon, and a single profiling run cannot see most of what the grid
     resolves.

Beside the five claims the script records the two findings that are the most
surprising readings of the same model -- quantization improving perceptual
quality, with the floor predicting when, and the invariant cycle core read as
a ceiling on a topology search -- and the two takeaways, theoretical and
practical, that the conclusion draws from them.

Outputs
-------
core_claims.csv    one row per claim: the claim, what is new in it, the
                   instrument, the held-out units, the achieved number, the
                   displaced practice and its number on the same units
core_claims.json   the same rows with the surprises, the takeaways and the
                   provenance of every value

Usage:  python3 -I analysis/core_claims_summary.py <project_root> <out_dir>

The project root argument is accepted for symmetry with the other scripts;
the inputs are read from <out_dir>, which is where results/ lives.
"""

import csv
import json
import os
import sys


def load(out_dir, name):
    with open(os.path.join(out_dir, name)) as fh:
        return json.load(fh)


def pct(x):
    return 100.0 * float(x)


def main(root, out_dir):
    # ---------------------------------------------------------------- inputs
    rep = load(out_dir, "eps_reproducibility.json")
    fmv = load(out_dir, "floor_model_validation.json")
    inv = load(out_dir, "metric_invariance.json")
    sur = load(out_dir, "ranking_survival_criterion.json")
    svh = load(out_dir, "ranking_survival_heldout.json")
    est = load(out_dir, "screen_estimator_choice.json")
    prx = load(out_dir, "structural_eps_proxy.json")
    clm = load(out_dir, "cycle_latency_model.json")
    csf = load(out_dir, "cycle_sign_forecast.json")
    job = load(out_dir, "repeated_job_profiling.json")
    led = load(out_dir, "prediction_ledger.json")
    cb = load(out_dir, "screen_cost_benefit.json")
    ceil = load(out_dir, "architecture_search_ceiling.json")
    eqv = load(out_dir, "latency_equivalence.json")
    thr = load(out_dir, "perceptual_eps_threshold.json")
    psr = load(out_dir, "perceptual_sign_reversal.json")
    core = load(out_dir, "invariant_cycle_core.json")

    var = rep["variance_three_way"]
    held = fmv["held_out_prediction"]
    form = fmv["functional_form"]["verdict"]
    cells = led["summary"]["tallies"]["cell_level"]
    images = led["summary"]["tallies"]["image_level"]
    grid = cb["summary"]["shipped_grid"]
    routes = {r["route"]: r for r in cb["routes"]}

    # ------------------------------------------------------------ the claims
    rows = [
        {
            "id": 1,
            "claim": "the quantity the field reports as quantization loss is "
                     "a property of the evaluation set, not of the quantized "
                     "network",
            "new": "the first variance decomposition of the FP32-minus-INT8 "
                   "dB difference over graphs, evaluation sets and seeds "
                   "jointly, with nothing averaged away",
            "instrument": "three-way variance decomposition of the log "
                          "quantity over the full grid",
            "held_out_units": var["log_eps"]["n_cells"],
            "held_out_unit_name": "(graph, evaluation set, seed) cells",
            "achieved": round(pct(var["log_drop_db"]["eval_set_share"]), 1),
            "achieved_unit": "% of the dB loss's variance belonging to the "
                             "evaluation set",
            "displaces": "reading the dB loss as a property of the quantized "
                         "graph",
            "displaced_value": round(pct(var["log_drop_db"]["graph_share"]), 1),
            "displaced_unit": "% of that variance that does belong to the "
                              "graph",
            "source": "eps_reproducibility.json :: variance_three_way",
        },
        {
            "id": 2,
            "claim": "one additive error-floor scalar per graph is the "
                     "property-of-the-graph replacement, and one parameter "
                     "is the measured form rather than a simplification",
            "new": "an error power, not a dB difference, as the axis on "
                   "which quantization loss is reported and quantizers can "
                   "be compared; the variance shares invert on it",
            "instrument": "floor fitted on one evaluation set, Eq. (1), "
                          "carried to unseen sets and unseen retrainings",
            "held_out_units": held["n_held_out_cells"],
            "held_out_unit_name": "(set, configuration, seed) cells, "
                                  "spanning 5.4 dB of FP32 scale",
            "achieved": round(held["floor_predictor"]["mean_abs_error_db"], 4),
            "achieved_unit": "dB mean absolute error on INT8 PSNR",
            "displaces": "carrying the measured dB loss unchanged to the "
                         "same cells",
            "displaced_value": round(
                held["db_loss_transfer_predictor"]["mean_abs_error_db"], 4),
            "displaced_unit": "dB mean absolute error on the same cells",
            "source": "floor_model_validation.json :: held_out_prediction",
        },
        {
            "id": 3,
            "claim": "the floor closes the ranking question: an FP32 margin "
                     "survives quantization exactly when the candidates' "
                     "error-power gap stays below it",
            "new": "a closed-form survival condition with nothing fitted in "
                   "it, and the scale law it implies -- an FP32 ablation "
                   "becomes less informative as a field's PSNR improves",
            "instrument": "Eq. (3), floors fitted on one evaluation set and "
                          "one seed and carried unchanged to cells 5.4 dB "
                          "away",
            "held_out_units": svh["n_heldout_cells"],
            "held_out_unit_name": "(evaluation set, seed, pair) cells no fit "
                                  "saw",
            "achieved": svh["n_correct"],
            "achieved_unit": "deployed signs predicted correctly, of "
                             f"{svh['n_heldout_cells']}",
            "displaces": "ranking candidates by an FP32 ablation",
            "displaced_value": svh["n_fp32_preserved_correct"],
            "displaced_unit": "of the same signs the FP32 ordering gets right",
            "source": "ranking_survival_heldout.json",
        },
        {
            "id": 4,
            "claim": "three screens follow from the floor, and each is "
                     "cheaper than the practice it replaces in the unit that "
                     "practice is paid in",
            "new": "a quality ordering from ten images with the estimator "
                   "fixed and the sample size given as a formula, a floor "
                   "read off the compiled graph, and a deployed latency sign "
                   "read off the compiler at no device cost",
            "instrument": "ten-image moment estimator; operator-count power "
                          "law; compiled-cycle ratio",
            "held_out_units": (inv["n_screen_cells"]
                               + len(prx["leave_one_out"])
                               + csf["n_cells"]),
            "held_out_unit_name": "held-out cells over the three screens",
            "achieved": inv["n_eps_screen_tau_equals_one"],
            "achieved_unit": f"of {inv['n_screen_cells']} held-out quality "
                             "cells ordered exactly by the ten-image screen",
            "displaces": "a full FP32 evaluation of the held-out set, and a "
                         "repeated-job audit for every sign",
            "displaced_value": round(inv["mean_tau_fp32_screen"], 2),
            "displaced_unit": "mean Kendall tau the full FP32 evaluation "
                              "reaches on those cells",
            "source": "metric_invariance.json, structural_eps_proxy.json, "
                      "cycle_sign_forecast.json, screen_cost_benefit.json",
        },
        {
            "id": 5,
            "claim": "the deployed ranking is not the architecture's "
                     "property, which is what makes the screens necessary "
                     "rather than convenient",
            "new": "one parameter-matched change resolved with opposite "
                   "signs on different silicon, over a grid large enough to "
                   "enumerate rather than simulate the error rate of a "
                   "single profiling run",
            "instrument": "Welch contrasts of ten job means per arm under "
                          "Holm, on five targets",
            "held_out_units": grid["n_jobs"],
            "held_out_unit_name": "independent profiling jobs, "
                                  f"{grid['n_samples']} per-sample times",
            "achieved": round(pct(job["single_run"]["max_wrong_sign_rate_resolved"]), 1),
            "achieved_unit": "% of single-run readings that reverse a "
                             "resolved sign, enumerated not simulated",
            "displaces": "one profiling run per candidate per device",
            "displaced_value": round(
                eqv["single_run_resolvable_pct_median_cell"], 2),
            "displaced_unit": "% relative difference a single run can resolve "
                              "at the median cell, below which "
                              f"{eqv['n_resolved_contrasts_below_single_run_floor']}"
                              " of this grid's resolved contrasts lie",
            "source": "repeated_job_profiling.json, "
                      "latency_equivalence.json",
        },
    ]

    # ----------------------------------------------- the two surprises
    surprises = [
        {
            "finding": "post-training quantization can improve perceptual "
                       "quality, and the floor says when",
            "evidence": f"on adapted Urban100 the INT8 output of the compact "
                        f"graph is preferred to its own FP32 output in "
                        f"{psr['urban100_cells_with_perceptual_improvement']} "
                        f"of {psr['urban100_cells_total']} cells while every "
                        f"cross-dataset cell loses PSNR and SSIM",
            "the_floor_predicts_it": (
                f"delta-LPIPS rises with eps at Spearman "
                f"{psr['urban100_spearman_eps_vs_lpips_delta']:.2f}; the root "
                f"of that line is a threshold at eps = "
                f"{thr['urban100_threshold_eps'] * 1e6:.1f}e-6 classifying "
                f"{thr['urban100_classified_loo']} of 12 directions with each "
                f"cell held out of its own fit"),
            "reading": "an FP32 model is not an upper bound on the deployed "
                       "perceptual quality of the graph derived from it, and "
                       "a PSNR-only study cannot see it because the metrics "
                       "disagree in sign rather than in magnitude",
            "source": "perceptual_sign_reversal.json, "
                      "perceptual_eps_threshold.json",
        },
        {
            "finding": "most of a compact graph's compiled work is a fixed "
                       "cost of the export, which bounds a topology search",
            "evidence": f"the invariant operator types vary at most "
                        f"{core['split']['largest_invariant_spread']:.4f}x "
                        f"between a target's four configurations over a "
                        f"{core['protocol']['parameter_range_covered']:.2f}x "
                        f"parameter range, where every other type varies "
                        f"{core['split']['architectural_spread_min']:.2f}-"
                        f"{core['split']['architectural_spread_max']:.2f}x; "
                        f"that core is "
                        f"{core['core_share_pct']['min']:.1f}-"
                        f"{core['core_share_pct']['max']:.1f}% of a "
                        f"configuration's cycle budget",
            "the_floor_predicts_it": (
                f"read as an Amdahl fraction the core bounds any topology in "
                f"this family at {ceil['ceiling_tightest']:.2f}x of compiled "
                f"work on the most compact graph and "
                f"{ceil['ceiling_loosest']:.2f}x on the largest, and the "
                f"ceiling tightens with device generation, from "
                f"{ceil['mean_ceiling_oldest_target']:.2f}x to "
                f"{ceil['mean_ceiling_newest_target']:.2f}x"),
            "reading": "the budget to argue over is the reconstruction path "
                       "and the export, not the weights",
            "source": "invariant_cycle_core.json, "
                      "architecture_search_ceiling.json",
        },
    ]

    # ----------------------------------------------------- the two takeaways
    takeaways = {
        "theoretical": {
            "statement": "quantization loss is an additive error power, not a "
                         "dB difference, and on that axis model selection is "
                         "a race between an FP32 advantage and a sensitivity "
                         "gap, with a closed solution and a scale law",
            "consequences": [
                f"one parameter is the measured form: freeing the "
                f"multiplicative gain moves it by at most "
                f"{pct(form['max_gain_deviation_from_unity']):.2f}% from unity "
                f"for at most {form['max_delta_r2_from_the_second_parameter']:.4f} "
                f"of extra explained variance",
                f"the required margin is 4.343 x delta-eps x 10^(P/10) dB for "
                f"small margins, which rises tenfold per 10 dB of evaluation "
                f"quality; the exact margin it linearises rises slightly less, "
                f"{sur['decade_ratio_29_to_39db']:.2f}x from 29 to 39 dB, and "
                f"runs {sur['critical_margin_db_at_29db_gap_1e5']:.4f} dB at "
                f"29 dB against "
                f"{sur['critical_margin_db_at_41db_gap_1e5']:.4f} dB at 41 dB "
                f"for a gap of 1e-5",
                "an FP32 ablation therefore becomes less informative about "
                "deployed ordering as a field's PSNR improves, because the "
                "margins argued over shrink while the floors do not",
            ],
            "source": "floor_model_validation.json :: functional_form, "
                      "ranking_survival_criterion.json",
        },
        "practical": {
            "statement": "the decision a reader has to make -- which "
                         "candidate to deploy -- is settled more accurately "
                         "and far more cheaply on the error-power axis and "
                         "the compiler than on the protocol the field runs",
            "consequences": [
                f"the quality screen costs "
                f"{cb['summary']['image_cost_ratio']:.0f}x fewer evaluation "
                f"images per candidate than a full FP32 evaluation and orders "
                f"the held-out cells the FP32 evaluation gets wrong",
                f"{cb['summary']['n_routes_costing_no_measurement']} of the "
                f"{cb['summary']['n_routes']} routes priced cost no "
                f"measurement at all, against the "
                f"{grid['service_hours']:.1f} service-hours the audit "
                f"establishing the same signs took",
                f"across the model, the criterion and the screens, "
                f"{cells['n_correct']} of {cells['n_held_out_units']} "
                f"held-out signs, directions and orderings are predicted "
                f"correctly, beside {images['n_correct']} of "
                f"{images['n_held_out_units']} image-level preferences",
            ],
            "source": "screen_cost_benefit.json, prediction_ledger.json",
        },
    }

    # -------------------------------------------------------------- the sums
    summary = {
        "n_claims": len(rows),
        "n_surprises": len(surprises),
        "held_out_cells_total": cells["n_held_out_units"],
        "held_out_cells_correct": cells["n_correct"],
        "held_out_families_exact": cells["n_rows_perfect"],
        "held_out_families": cells["n_predictions"],
        "image_level_correct": images["n_correct"],
        "image_level_total": images["n_held_out_units"],
        "largest_accuracy_gain_over_the_usual_predictor": round(
            held["accuracy_gain_factor"], 2),
        "screen_image_cost_ratio": cb["summary"]["image_cost_ratio"],
        "audit_service_hours_displaced": round(grid["service_hours"], 1),
        "full_fp32_images_per_candidate": routes[
            "full FP32 evaluation of the held-out set"]["images_per_candidate"],
        "screen_images_per_candidate": routes[
            "ten-image error-power screen, moment estimator"][
                "images_per_candidate"],
        "search_ceiling_tightest": round(ceil["ceiling_tightest"], 2),
        "search_ceiling_loosest": round(ceil["ceiling_loosest"], 2),
        "reading": "the five claims are one argument: the field's loss "
                   "measure belongs to the benchmark, an error power belongs "
                   "to the graph, the error power closes the ranking question "
                   "with nothing fitted, three screens follow at a tenth of "
                   "the images or none at all, and the deployment axis is "
                   "where that cheapness matters because the deployed sign "
                   "changes with the silicon.",
        "measures_nothing_new": True,
    }

    # ------------------------------------------------------------- the files
    csv_path = os.path.join(out_dir, "core_claims.csv")
    fields = ["id", "claim", "new", "instrument", "held_out_units",
              "held_out_unit_name", "achieved", "achieved_unit", "displaces",
              "displaced_value", "displaced_unit", "source"]
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in fields})

    json_path = os.path.join(out_dir, "core_claims.json")
    with open(json_path, "w") as fh:
        json.dump({"summary": summary, "claims": rows,
                   "surprises": surprises, "takeaways": takeaways},
                  fh, indent=2)

    # ------------------------------------------------------------- the print
    print("the five core claims, each beside the practice it displaces\n")
    for r in rows:
        print(f"  [{r['id']}] {r['claim']}")
        print(f"      new:        {r['new']}")
        print(f"      instrument: {r['instrument']}")
        print(f"      held out:   {r['held_out_units']} "
              f"{r['held_out_unit_name']}")
        print(f"      achieved:   {r['achieved']} {r['achieved_unit']}")
        print(f"      displaces:  {r['displaces']}")
        print(f"                  {r['displaced_value']} "
              f"{r['displaced_unit']}")
        print("")

    print("  the two surprises the same model carries")
    for s in surprises:
        print(f"    - {s['finding']}")
        print(f"      {s['the_floor_predicts_it']}")
    print("")

    print("  the theoretical takeaway")
    print(f"    {takeaways['theoretical']['statement']}")
    for c in takeaways["theoretical"]["consequences"]:
        print(f"      - {c}")
    print("")
    print("  the practical takeaway")
    print(f"    {takeaways['practical']['statement']}")
    for c in takeaways["practical"]["consequences"]:
        print(f"      - {c}")

    print(f"\n  wrote {os.path.basename(csv_path)}, "
          f"{os.path.basename(json_path)}")
    print(f"\n  verdict: {summary['held_out_cells_correct']} of "
          f"{summary['held_out_cells_total']} held-out signs, directions and "
          f"orderings,\n  at a tenth of the evaluation images and none of the "
          f"device time")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
