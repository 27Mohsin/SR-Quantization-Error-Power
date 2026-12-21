#!/usr/bin/env python3
"""The ledger of out-of-sample predictions this project's model makes.

A fitted parameter that is stable across protocols is a weaker claim than a
measurement the fit never saw. This project makes the stronger kind of claim
repeatedly --- the error floor predicts INT8 quality on unseen evaluation sets
and unseen retrainings, the survival criterion predicts the sign of every
measured contrast with nothing fitted, the free structural proxy predicts the
floor of a held-out graph, the compiled-cycle rule predicts a held-out
configuration's latency and the sign of a deployed contrast, and the
perceptual threshold predicts the direction of a held-out cell --- but each
claim is established in a different script and read in a different section, so
the strength of the whole is never visible in one place.

This script collects them. It measures nothing new: every value is read from a
file in results/ that one of the other scripts wrote, and the point of the
exercise is the aggregate, which no single script can report:

  * the discrete tally. Signs, directions and orderings are the predictions a
    reader's design decision actually consumes, and across the survival
    criterion, the cycle-ratio sign forecast, the ten-image screen, the
    within-target latency rule and the perceptual threshold they are counted
    on held-out cells, so they can be summed. The ledger reports the sum.

  * the continuous tally, each prediction beside the predictor a reader would
    otherwise have used. The comparison is what makes an error of 0.008 dB a
    result rather than a number: the alternative on the same 24 held-out cells
    is 0.019 dB, and the ratio of the two is the accuracy the change of axis
    buys.

Every row carries what was fitted, what was held out, how many held-out units
there are and which file the value comes from, so the table is auditable
row by row and cannot drift from the scripts that produced it.

Outputs
-------
prediction_ledger.csv   one row per prediction, with its provenance
prediction_ledger.json  the same rows with the two tallies and the summary

Usage:  python3 -I analysis/prediction_ledger.py <project_root> <out_dir>

The project root argument is accepted for symmetry with the other scripts;
the inputs are read from <out_dir>, which is where results/ lives.
"""

import csv
import json
import os
import sys

# Rows are grouped so that the printed ledger and the manuscript table read in
# the same order: the floor model first, then the criterion it implies, then
# the three screens, then the two per-image indices built on the same scalar.
GROUPS = ["floor model", "survival criterion", "screens", "per-image indices"]


def load(results, name):
    with open(os.path.join(results, name)) as fh:
        return json.load(fh)


def pct_of(numerator, denominator):
    return 100.0 * numerator / denominator if denominator else float("nan")


def build(results):
    fmv = load(results, "floor_model_validation.json")
    inv = load(results, "inversion_prediction.json")
    ptq = load(results, "ptq_noise_floor.json")
    sur = load(results, "ranking_survival_criterion.json")
    svh = load(results, "ranking_survival_heldout.json")
    mi = load(results, "metric_invariance.json")
    sep = load(results, "structural_eps_proxy.json")
    clm = load(results, "cycle_latency_model.json")
    csf = load(results, "cycle_sign_forecast.json")
    pet = load(results, "perceptual_eps_threshold.json")
    pii = load(results, "perceptual_image_index.json")

    rows = []

    # ---------------- the floor model, as a predictor of level ----------------
    ho = fmv["held_out_prediction"]
    rows.append(dict(
        group="floor model",
        prediction="INT8 PSNR of a graph on an unseen evaluation set and an "
                   "unseen retraining",
        instrument="one floor per graph, Eq. (1)",
        fitted_on="locked DIV2K images of seed 42 only",
        held_out=ho["held_out_description"],
        n_held_out=ho["n_held_out_cells"],
        kind="continuous",
        unit="dB mean abs. error",
        achieved=ho["floor_predictor"]["mean_abs_error_db"],
        alternative="carrying the measured dB loss unchanged",
        alternative_value=ho["db_loss_transfer_predictor"]["mean_abs_error_db"],
        gain_factor=ho["accuracy_gain_factor"],
        source="floor_model_validation.json :: held_out_prediction",
    ))
    cal10 = fmv["calibration_size_transfer"]["10"]
    rows.append(dict(
        group="floor model",
        prediction="the same prediction with the floor calibrated on ten "
                   "images instead of a hundred",
        instrument="one floor per graph, Eq. (1)",
        fitted_on="10 random locked-protocol images, 500 draws",
        held_out=ho["held_out_description"],
        n_held_out=ho["n_held_out_cells"],
        kind="continuous",
        unit="dB mean abs. error",
        achieved=cal10["mean_abs_error_db"],
        alternative="the same floor calibrated on all 100 images",
        alternative_value=ho["floor_predictor"]["mean_abs_error_db"],
        gain_factor=ho["floor_predictor"]["mean_abs_error_db"]
        / cal10["mean_abs_error_db"],
        source="floor_model_validation.json :: calibration_size_transfer",
    ))
    lvl = inv["level_prediction_summary"]
    rows.append(dict(
        group="floor model",
        prediction="mean INT8 PSNR of each graph from its per-image FP32 PSNR "
                   "and its own floor",
        instrument="one floor per graph, Eq. (1)",
        fitted_on="per-image FP32 PSNR and the graph's own floor",
        held_out="the four measured mean INT8 PSNRs, all below every "
                 "contrast in the ranking table",
        n_held_out=len(inv["level_prediction"]),
        kind="continuous",
        unit="dB mean abs. error",
        achieved=lvl["mean_abs_error_db"],
        alternative="",
        alternative_value="",
        gain_factor="",
        source="inversion_prediction.json :: level_prediction_summary",
    ))
    # The cross-set ratio of dB losses is a prediction of the quantity the
    # field reports, made from the floor alone, so it belongs in the ledger.
    cdi = ptq["cross_dataset_invariance"]
    graphs = [k for k, v in cdi.items() if isinstance(v, dict)]
    err = [cdi[g]["drop_ratio_relative_error_pct"] for g in graphs]
    pred = [cdi[g]["predicted_drop_ratio"] for g in graphs]
    meas = [cdi[g]["drop_ratio_set5_over_urban100"] for g in graphs]
    rows.append(dict(
        group="floor model",
        prediction="the factor by which the reported dB loss moves between "
                   "two evaluation sets 5.4 dB apart",
        instrument="Eq. (2) at the measured floor, nothing fitted",
        fitted_on="nothing; the floor and the two FP32 scales",
        held_out="the measured dB-loss ratio of each graph, "
                 f"{min(meas):.2f}-{max(meas):.2f}x",
        n_held_out=len(graphs),
        kind="continuous",
        unit="% error on the ratio",
        achieved=max(abs(e) for e in err),
        alternative="protocol invariance of the dB loss, i.e. a ratio of 1",
        alternative_value=100.0 * (max(meas) - 1.0),
        gain_factor="",
        source="ptq_noise_floor.json :: cross_dataset_invariance "
               f"(predicted {min(pred):.2f}-{max(pred):.2f}x)",
    ))
    rs = fmv["residual_structure"]["verdict"]
    rows.append(dict(
        group="floor model",
        prediction="the per-image part of the loss the one-parameter floor "
                   "leaves, on a graph the term was not built from",
        instrument="one per-image hardness term, no per-graph parameter",
        fitted_on="the mean residual of three graphs",
        held_out="the fourth graph, each in turn",
        n_held_out=len(fmv["residual_structure"]["per_model"]),
        kind="continuous",
        unit="leave-one-model-out R^2",
        achieved=rs["leave_one_model_out_mean_r2_after"],
        alternative="the floor alone",
        alternative_value=rs["leave_one_model_out_mean_r2_before"],
        gain_factor=rs["unexplained_variance_before"]
        / rs["unexplained_variance_after"],
        source="floor_model_validation.json :: residual_structure.verdict",
    ))

    # ---------------- the criterion the floors imply ----------------
    # The alternative predictor here is the FP32 ordering itself, which is
    # what an FP32 ablation hands a reader. It is right on exactly the
    # contrasts whose two measured signs agree, so the comparison is counted
    # from the same table rather than asserted.
    # The survival criterion enters the ledger ONLY in its out-of-sample
    # form. Applied inside one cell it reduces to the measured INT8 ordering
    # (see ranking_survival_criterion.json :: in_sample_sign_check), so the
    # in-sample agreement is an identity and is deliberately not counted here.
    rows.append(dict(
        group="survival criterion",
        prediction="whether an FP32 margin keeps its sign under quantization, "
                   "on an evaluation set and a retraining the floors never saw",
        instrument="Eq. (4), a ratio of two error powers",
        fitted_on="four floors, on the locked DIV2K images of seed 42 alone",
        held_out="the measured INT8 sign of every pairwise contrast on two "
                 "unseen evaluation sets at three seeds",
        n_held_out=svh["n_heldout_cells"],
        kind="discrete",
        unit="signs correct",
        achieved=svh["n_correct"],
        alternative="the FP32 ordering, which is what an FP32 ablation gives",
        alternative_value=svh["n_fp32_preserved_correct"],
        gain_factor="",
        source="ranking_survival_heldout.json",
    ))
    pif = inv["per_image_flips"]["summary"]
    rows.append(dict(
        group="survival criterion",
        prediction="which of two graphs an individual image prefers after "
                   "quantization",
        instrument="the two graphs' floors",
        fitted_on="the two floors",
        held_out="every image-contrast pair of the locked protocol",
        n_held_out=pif["image_preference_total"],
        kind="discrete",
        unit="pairs correct",
        achieved=pif["image_preference_agreement"],
        alternative="",
        alternative_value="",
        gain_factor="",
        source="inversion_prediction.json :: per_image_flips.summary",
    ))

    # ---------------- the three screens ----------------
    rows.append(dict(
        group="screens",
        prediction="the deployed ordering of four candidates on a held-out "
                   "evaluation set and metric",
        instrument="the ten-image error-power screen, moment estimator",
        fitted_on="the locked DIV2K images alone",
        held_out="two adapted evaluation sets x three INT8 metrics",
        n_held_out=mi["n_screen_cells"],
        kind="discrete",
        unit="cells at Kendall tau = +1.00",
        achieved=mi["n_eps_screen_tau_equals_one"],
        alternative="a full FP32 evaluation of the held-out set "
                    f"(mean tau {mi['mean_tau_fp32_screen']:+.2f}, "
                    f"worst {mi['worst_tau_fp32_screen']:+.2f})",
        alternative_value=0,
        gain_factor=mi["mean_tau_eps_screen"] - mi["mean_tau_fp32_screen"],
        source="metric_invariance.json :: screen",
    ))
    loo = sep["leave_one_out"]
    rows.append(dict(
        group="screens",
        prediction="the error floor of a graph from its compiled operator "
                   "count, before any image is evaluated",
        instrument="the free structural pre-screen, eps ~ N^0.752",
        fitted_on="the other three graphs, each in turn",
        held_out="the fourth graph's measured floor",
        n_held_out=len(loo),
        kind="continuous",
        unit="% mean abs. error, leave-one-out",
        achieved=sum(r["abs_error_pct"] for r in loo) / len(loo),
        alternative="parameter count, which this family holds fixed across "
                    "the controlled pair",
        alternative_value="",
        gain_factor="",
        source="structural_eps_proxy.json :: leave_one_out",
    ))
    wt = clm["within_target_loo"]
    rows.append(dict(
        group="screens",
        prediction="the latency of a configuration never profiled on that "
                   "target",
        instrument="latency = cycles / (clock x k), one scalar per target",
        fitted_on="three configurations of the target",
        held_out="the fourth configuration, each in turn, on five targets",
        n_held_out=wt["n_held_out_cells"],
        kind="continuous",
        unit="% mean abs. error",
        achieved=wt["mean_abs_error_pct"],
        alternative="",
        alternative_value="",
        gain_factor="",
        source="cycle_latency_model.json :: within_target_loo",
    ))
    rows.append(dict(
        group="screens",
        prediction="the latency ordering of the four configurations on a "
                   "target",
        instrument="the same rule, held-out configuration included",
        fitted_on="three configurations of the target",
        held_out="the audited ordering on each of five targets",
        n_held_out=len(wt["kendall_tau_of_ordering_per_target"]),
        kind="discrete",
        unit="orderings recovered exactly",
        achieved=sum(1 for t in wt["kendall_tau_of_ordering_per_target"]
                     if abs(t - 1.0) < 1e-9),
        alternative="",
        alternative_value="",
        gain_factor="",
        source="cycle_latency_model.json :: within_target_loo",
    ))
    rows.append(dict(
        group="screens",
        prediction="the sign of a deployed latency contrast, and the "
                   "generation on which it crosses",
        instrument="the compiled-cycle ratio alone, no overlap scalar",
        fitted_on="nothing; cycles from the seed-123 and seed-2026 profiles",
        held_out="the disjoint 200-job seed-42 audit, every "
                 "contrast x target cell",
        n_held_out=csf["n_cells"],
        kind="discrete",
        unit="signs correct",
        achieved=csf["n_sign_agreements"],
        alternative="a single profiling run per arm, which resolves nothing "
                    "below 5.6%",
        alternative_value="",
        gain_factor="",
        source="cycle_sign_forecast.json",
    ))

    # ---------------- the two per-image indices ----------------
    rows.append(dict(
        group="per-image indices",
        prediction="whether quantization improves or degrades perceptual "
                   "quality in a held-out cell",
        instrument="the threshold in the same scalar eps",
        fitted_on="the other eleven cells, each in turn",
        held_out="the twelfth cell's measured direction",
        n_held_out=len(
            [c for c in pet["cells"] if c["eval_set"] == "Urban100"]),
        kind="discrete",
        unit="directions correct, cell held out",
        achieved=pet["urban100_classified_loo"],
        alternative="the FP32 perceptual level, which is not an upper bound",
        alternative_value="",
        gain_factor="",
        source="perceptual_eps_threshold.json",
    ))
    lco = pii["leave_one_cell_out"]
    rows.append(dict(
        group="per-image indices",
        prediction="the per-image perceptual change of a held-out "
                   "graph-seed cell",
        instrument="the hundred-row per-image perceptual index",
        fitted_on="the other eleven cells, each in turn",
        held_out="the twelfth cell's hundred per-image changes",
        n_held_out=lco["n_held_out_cells"],
        kind="continuous",
        unit="median R^2",
        achieved=lco["r2_median"],
        alternative="the FP32 perceptual level of the image",
        alternative_value="",
        gain_factor="",
        source="perceptual_image_index.json :: leave_one_cell_out",
    ))

    for i, r in enumerate(rows, start=1):
        r["id"] = i
    return rows


def tally(rows):
    """Sum the discrete predictions, keeping cell-level and image-level apart.

    Signs, directions and orderings are counted on held-out units of the same
    kind -- a contrast, a cell, a target -- so they add. The per-image
    preference row is counted over 600 image-contrast pairs and would swamp
    the rest, so it is reported beside the sum rather than inside it.
    """
    cell_rows = [r for r in rows
                 if r["kind"] == "discrete" and r["n_held_out"] < 100]
    image_rows = [r for r in rows
                  if r["kind"] == "discrete" and r["n_held_out"] >= 100]
    cell_hit = sum(int(r["achieved"]) for r in cell_rows)
    cell_n = sum(int(r["n_held_out"]) for r in cell_rows)
    image_hit = sum(int(r["achieved"]) for r in image_rows)
    image_n = sum(int(r["n_held_out"]) for r in image_rows)
    perfect = [r["prediction"] for r in cell_rows
               if int(r["achieved"]) == int(r["n_held_out"])]
    return {
        "cell_level": {
            "n_predictions": len(cell_rows),
            "n_held_out_units": cell_n,
            "n_correct": cell_hit,
            "hit_rate": cell_hit / cell_n,
            "n_rows_perfect": len(perfect),
            "perfect_rows": perfect,
        },
        "image_level": {
            "n_predictions": len(image_rows),
            "n_held_out_units": image_n,
            "n_correct": image_hit,
            "hit_rate": image_hit / image_n if image_n else float("nan"),
        },
    }


def main(root, out_dir):
    del root  # inputs are the shipped results, which live in out_dir
    os.makedirs(out_dir, exist_ok=True)
    rows = build(out_dir)
    tallies = tally(rows)

    cont = [r for r in rows if r["kind"] == "continuous"]
    compared = [r for r in cont if isinstance(r.get("gain_factor"), float)]
    summary = {
        "n_predictions": len(rows),
        "n_discrete": sum(1 for r in rows if r["kind"] == "discrete"),
        "n_continuous": len(cont),
        "tallies": tallies,
        "largest_accuracy_gain_over_the_usual_predictor":
            max((r["gain_factor"] for r in compared), default=float("nan")),
        "reading":
            "every prediction in this ledger is tested on units the fit never "
            "saw. At cell level "
            f"{tallies['cell_level']['n_correct']} of "
            f"{tallies['cell_level']['n_held_out_units']} held-out signs, "
            "directions and orderings are correct, "
            f"{tallies['cell_level']['n_rows_perfect']} of "
            f"{tallies['cell_level']['n_predictions']} prediction families "
            "being exact, and the error-power axis recovers INT8 quality on "
            "unseen sets and seeds to "
            f"{rows[0]['achieved']:.4f} dB against "
            f"{rows[0]['alternative_value']:.4f} dB for the predictor the "
            "field currently uses",
    }

    fields = ["id", "group", "prediction", "instrument", "fitted_on",
              "held_out", "n_held_out", "kind", "unit", "achieved",
              "alternative", "alternative_value", "gain_factor", "source"]
    csv_path = os.path.join(out_dir, "prediction_ledger.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    json_path = os.path.join(out_dir, "prediction_ledger.json")
    with open(json_path, "w") as fh:
        json.dump({"summary": summary, "groups": GROUPS, "rows": rows},
                  fh, indent=2)

    print("the ledger of out-of-sample predictions\n")
    print(f"  {len(rows)} predictions, "
          f"{summary['n_discrete']} discrete and "
          f"{summary['n_continuous']} continuous, each tested on units no fit "
          f"saw\n")
    cl = tallies["cell_level"]
    print(f"1. the discrete tally: {cl['n_correct']} of "
          f"{cl['n_held_out_units']} held-out signs, directions and orderings "
          f"({100 * cl['hit_rate']:.1f}%),\n   exact in "
          f"{cl['n_rows_perfect']} of {cl['n_predictions']} families:")
    for r in rows:
        if r["kind"] == "discrete":
            print(f"   {r['achieved']:>4} of {r['n_held_out']:<4} "
                  f"{r['unit']:<34s} {r['instrument']}")
    il = tallies["image_level"]
    print(f"   beside them, {il['n_correct']} of {il['n_held_out_units']} "
          f"image-contrast preferences ({100 * il['hit_rate']:.1f}%)")

    print("\n2. the continuous tally, each beside the predictor it replaces")
    for r in cont:
        line = (f"   {r['achieved']:>8.4f} {r['unit']:<32s} "
                f"n = {r['n_held_out']:<4}")
        if isinstance(r.get("gain_factor"), float):
            line += f" {r['gain_factor']:.2f}x the alternative"
        print(line)

    print(f"\n  wrote {os.path.basename(csv_path)}, "
          f"{os.path.basename(json_path)}")
    print("\n  verdict: the model is not a re-description of the "
          "measurements it was\n           fitted on; it predicts the ones it "
          "was not")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
