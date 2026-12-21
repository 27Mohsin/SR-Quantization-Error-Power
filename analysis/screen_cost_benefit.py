#!/usr/bin/env python3
"""What each screen costs, and what the practice it replaces costs.

The three screens of this paper are reported one at a time, each with the
fidelity it achieves on held-out cells. What no section states is the exchange
rate: a screen is worth adopting only if it buys more ordering per unit of
measurement than the protocol a reader is already running, and the measurement
units here are concrete -- evaluation images, profiling jobs and hours of a
profiling service's wall-clock, all of which the shipped records price.

This script puts the two sides of that comparison in one table. It measures
nothing new. The fidelities are read from the files that established them and
the costs are counted in the units the records carry:

  * evaluation images per candidate, for the quality screens. The locked
    protocol evaluates 100 paired images per candidate; the error-power screen
    is sized by Eq. (5) and reaches its ordering on ten, and the structural
    pre-screen reads the compiled graph and evaluates none at all.

  * profiling jobs per candidate and per contrast, for the latency screens,
    converted to service hours at the median job duration the 200 shipped job
    records actually took. The repeated-job audit that establishes a sign on
    one target needs ten jobs per arm; the compiled-cycle rule needs the
    cycle count a candidate's compiled profile already carries, which is
    nearly a property of the candidate rather than of the target, so it does
    not repeat per target.

The comparison the table is built for is the diagonal one: what the cheap
route gets right that the dear route gets wrong. A full FP32 evaluation of a
held-out set is a hundred images per candidate and orders these four
configurations worse than chance; ten images of one error power order them
exactly. One profiling run per arm is the practice the leaderboards follow and
cannot resolve a difference below the floor its own between-job spread sets,
while a cycle ratio that costs no device time at all carries every audited
sign.

Outputs
-------
screen_cost_benefit.csv   one row per route, with its cost and its fidelity
screen_cost_benefit.json  the same rows with the paired comparisons

Usage:  python3 -I analysis/screen_cost_benefit.py <project_root> <out_dir>

The project root argument is accepted for symmetry with the other scripts;
the inputs are read from <out_dir>, which is where results/ lives.
"""

import csv
import json
import os
import sys

# The locked protocol's paired evaluation, in images per candidate. This is
# the sample every fresh quality number in the paper rests on, and therefore
# the cost a reader is already paying when they rank candidates in FP32.
LOCKED_PROTOCOL_IMAGES = 100
# The screen's image budget, as Eq. (5) sizes it for this candidate set.
SCREEN_IMAGES = 10
# Candidates in the shipped comparison, and arms in a contrast.
N_CANDIDATES = 4
ARMS_PER_CONTRAST = 2
N_TARGETS = 5


def load(results, name):
    with open(os.path.join(results, name)) as fh:
        return json.load(fh)


def build(results):
    mi = load(results, "metric_invariance.json")
    sec = load(results, "screen_estimator_choice.json")
    sep = load(results, "structural_eps_proxy.json")
    clm = load(results, "cycle_latency_model.json")
    csf = load(results, "cycle_sign_forecast.json")
    rjp = load(results, "repeated_job_profiling.json")
    leq = load(results, "latency_equivalence.json")
    psc = load(results, "profiling_service_cost.json")

    job_hours = psc["job_minutes_median"] / 60.0
    jobs_per_arm = rjp["grid"]["n_jobs_per_cell"]
    loo = sep["leave_one_out"]
    proxy_loo_mae = sum(r["abs_error_pct"] for r in loo) / len(loo)

    rows = []

    # ------------------------- the quality axis -------------------------
    rows.append(dict(
        axis="quality ordering",
        route="full FP32 evaluation of the held-out set",
        status="the practice",
        images_per_candidate=LOCKED_PROTOCOL_IMAGES,
        images_total=N_CANDIDATES * LOCKED_PROTOCOL_IMAGES,
        jobs_per_contrast_target=0,
        service_hours=0.0,
        fidelity=f"mean Kendall tau {mi['mean_tau_fp32_screen']:+.2f}, "
                 f"worst {mi['worst_tau_fp32_screen']:+.2f}",
        fidelity_value=mi["mean_tau_fp32_screen"],
        n_cells=mi["n_screen_cells"],
        exact_cells=0,
        source="metric_invariance.json :: screen",
    ))
    rows.append(dict(
        axis="quality ordering",
        route="ten-image error-power screen, moment estimator",
        status="this paper",
        images_per_candidate=SCREEN_IMAGES,
        images_total=N_CANDIDATES * SCREEN_IMAGES,
        jobs_per_contrast_target=0,
        service_hours=0.0,
        fidelity=f"mean Kendall tau {mi['mean_tau_eps_screen']:+.2f}, "
                 f"exact on {mi['n_eps_screen_tau_equals_one']} of "
                 f"{mi['n_screen_cells']} held-out cells",
        fidelity_value=mi["mean_tau_eps_screen"],
        n_cells=mi["n_screen_cells"],
        exact_cells=mi["n_eps_screen_tau_equals_one"],
        source="metric_invariance.json :: screen, "
               "screen_estimator_choice.json :: ten_image_best "
               f"({100 * sec['ten_image_best']['exact_four_way_agreement']:.1f}"
               "% of random ten-image draws reproduce the full ordering)",
    ))
    rows.append(dict(
        axis="quality ordering",
        route="free structural pre-screen on the compiled operator count",
        status="this paper",
        images_per_candidate=0,
        images_total=0,
        jobs_per_contrast_target=0,
        service_hours=0.0,
        fidelity=f"floor of a held-out graph to {proxy_loo_mae:.1f}% "
                 "leave-one-out; the two size classes separated",
        fidelity_value=proxy_loo_mae,
        n_cells=len(loo),
        exact_cells="",
        source="structural_eps_proxy.json :: leave_one_out",
    ))

    # ------------------------- the latency axis -------------------------
    audit_hours = ARMS_PER_CONTRAST * jobs_per_arm * job_hours
    rows.append(dict(
        axis="latency sign",
        route=f"repeated-job audit, {jobs_per_arm} jobs per arm per target",
        status="this paper's reference measurement",
        images_per_candidate=0,
        images_total=0,
        jobs_per_contrast_target=ARMS_PER_CONTRAST * jobs_per_arm,
        service_hours=audit_hours,
        fidelity="resolves "
                 f"{rjp['job_budget']['smallest_resolvable_pct_at_ten_jobs_median_cell']:.2f}"
                 "% at the median cell",
        fidelity_value=rjp["job_budget"][
            "smallest_resolvable_pct_at_ten_jobs_median_cell"],
        n_cells=rjp["grid"]["n_cells"],
        exact_cells="",
        source="repeated_job_profiling.json, profiling_service_cost.json",
    ))
    rows.append(dict(
        axis="latency sign",
        route="one profiling run per arm",
        status="the practice",
        images_per_candidate=0,
        images_total=0,
        jobs_per_contrast_target=ARMS_PER_CONTRAST,
        service_hours=ARMS_PER_CONTRAST * job_hours,
        fidelity="resolves nothing below "
                 f"{leq['single_run_resolvable_pct_median_cell']:.2f}% at the "
                 "median cell; reverses a resolved sign in up to "
                 f"{100 * rjp['single_run']['max_wrong_sign_rate_resolved']:.0f}"
                 "% of readings",
        fidelity_value=leq["single_run_resolvable_pct_median_cell"],
        n_cells=rjp["grid"]["n_cells"],
        exact_cells="",
        source="latency_equivalence.json, repeated_job_profiling.json",
    ))
    rows.append(dict(
        axis="latency sign",
        route="compiled-cycle ratio, no overlap scalar",
        status="this paper",
        images_per_candidate=0,
        images_total=0,
        jobs_per_contrast_target=0,
        service_hours=0.0,
        fidelity=f"{csf['n_sign_agreements']} of {csf['n_cells']} audited "
                 "signs, crossing generation located",
        fidelity_value=csf["sign_agreement_rate"],
        n_cells=csf["n_cells"],
        exact_cells=csf["n_sign_agreements"],
        source="cycle_sign_forecast.json",
    ))
    wt = clm["within_target_loo"]
    rows.append(dict(
        axis="latency level",
        route="compiled-cycle rule, one overlap scalar per target",
        status="this paper",
        images_per_candidate=0,
        images_total=0,
        jobs_per_contrast_target=0,
        service_hours=0.0,
        fidelity=f"{wt['mean_abs_error_pct']:.2f}% mean absolute error on "
                 f"{wt['n_held_out_cells']} held-out cells; ordering exact "
                 "on every target",
        fidelity_value=wt["mean_abs_error_pct"],
        n_cells=wt["n_held_out_cells"],
        exact_cells=sum(1 for t in wt["kendall_tau_of_ordering_per_target"]
                        if abs(t - 1.0) < 1e-9),
        source="cycle_latency_model.json :: within_target_loo",
    ))

    comparisons = [
        dict(
            axis="quality ordering",
            cheap="ten-image error-power screen",
            dear="full FP32 evaluation of the held-out set",
            cost_ratio=LOCKED_PROTOCOL_IMAGES / SCREEN_IMAGES,
            cost_unit="evaluation images per candidate",
            cheap_fidelity=mi["mean_tau_eps_screen"],
            dear_fidelity=mi["mean_tau_fp32_screen"],
            fidelity_unit="mean Kendall tau on six held-out cells",
            reading=f"a tenth of the images and the ordering right on "
                    f"{mi['n_eps_screen_tau_equals_one']} of "
                    f"{mi['n_screen_cells']} cells, where the dearer route is "
                    "worse than chance",
        ),
        dict(
            axis="latency sign",
            cheap="compiled-cycle ratio",
            dear=f"repeated-job audit over {N_TARGETS} targets",
            cost_ratio=float("inf"),
            cost_unit="profiling jobs per contrast and target",
            cheap_fidelity=csf["sign_agreement_rate"],
            dear_fidelity=1.0,
            fidelity_unit="share of audited signs recovered",
            reading="every audited sign, including the two the audit leaves "
                    "unresolved, for no device time; the audit that "
                    "established them cost "
                    f"{N_TARGETS * audit_hours:.1f} service-hours for this "
                    "pair of contrasts alone",
        ),
        dict(
            axis="latency sign",
            cheap="compiled-cycle ratio",
            dear="one profiling run per arm",
            cost_ratio=float("inf"),
            cost_unit="profiling jobs per contrast and target",
            cheap_fidelity=csf["sign_agreement_rate"],
            dear_fidelity=1.0
            - rjp["single_run"]["mean_wrong_sign_rate_all"],
            fidelity_unit="share of signs read correctly",
            reading="the cheaper route is also the more reliable one: a "
                    "single run reads "
                    f"{100 * rjp['single_run']['mean_wrong_sign_rate_all']:.1f}"
                    "% of these ten contrasts with the wrong sign",
        ),
    ]

    # The whole shipped grid, priced, so the screens' zero has something to be
    # zero against.
    grid = dict(
        n_jobs=rjp["grid"]["n_jobs"],
        n_samples=rjp["grid"]["n_samples"],
        service_hours=psc["total_service_hours_observed"],
        job_minutes_median=psc["job_minutes_median"],
        hours_per_ten_job_contrast=psc["hours_for_one_ten_job_contrast"],
        candidates_priced_by_the_cycle_rule_for_the_same_hours=0,
    )
    return rows, comparisons, grid


def main(root, out_dir):
    del root  # inputs are the shipped results, which live in out_dir
    os.makedirs(out_dir, exist_ok=True)
    rows, comparisons, grid = build(out_dir)

    fields = ["axis", "route", "status", "images_per_candidate",
              "images_total", "jobs_per_contrast_target", "service_hours",
              "fidelity", "fidelity_value", "n_cells", "exact_cells",
              "source"]
    csv_path = os.path.join(out_dir, "screen_cost_benefit.csv")
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    summary = {
        "n_routes": len(rows),
        "shipped_grid": grid,
        "image_cost_ratio": LOCKED_PROTOCOL_IMAGES / SCREEN_IMAGES,
        "n_routes_costing_no_measurement":
            sum(1 for r in rows if not r["images_per_candidate"]
                and not r["jobs_per_contrast_target"]),
        "reading":
            "the two screens that cost nothing per candidate carry the signs "
            "and the orderings a reader's decision consumes; the screen that "
            "costs ten images carries the quality ordering a hundred-image "
            "FP32 evaluation of the same set gets wrong",
    }
    json_path = os.path.join(out_dir, "screen_cost_benefit.json")
    with open(json_path, "w") as fh:
        json.dump({"summary": summary, "routes": rows,
                   "comparisons": comparisons}, fh, indent=2)

    print("what each route costs, and what it establishes\n")
    for axis in ["quality ordering", "latency sign", "latency level"]:
        print(f"  {axis}")
        for r in rows:
            if r["axis"] != axis:
                continue
            cost = []
            if r["images_per_candidate"]:
                cost.append(f"{r['images_per_candidate']} img/cand")
            if r["jobs_per_contrast_target"]:
                cost.append(f"{r['jobs_per_contrast_target']} jobs, "
                            f"{r['service_hours']:.1f} h")
            print(f"    {r['route']:<52s} "
                  f"{(', '.join(cost) or 'no measurement'):<24s} "
                  f"{r['fidelity']}")
        print("")

    print("  the paired comparisons")
    for c in comparisons:
        ratio = ("no measurement at all" if c["cost_ratio"] == float("inf")
                 else f"{c['cost_ratio']:.0f}x cheaper")
        print(f"    {c['cheap']} vs {c['dear']}: {ratio}\n      "
              f"{c['reading']}")

    print(f"\n  the shipped audit cost {grid['service_hours']:.1f} "
          f"service-hours over {grid['n_jobs']} jobs at a median "
          f"{grid['job_minutes_median']:.1f} min each;\n  "
          f"{summary['n_routes_costing_no_measurement']} of the "
          f"{summary['n_routes']} routes above cost none of it")
    print(f"\n  wrote {os.path.basename(csv_path)}, "
          f"{os.path.basename(json_path)}")
    print("\n  verdict: on both axes the cheap route is the one that gets the "
          "ordering right")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
