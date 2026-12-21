#!/usr/bin/env python3
"""The controlled ablation, read as a negative result and sized as one.

Two architectural modifications were trained, exported, evaluated and profiled
under the locked protocol, and neither produced the gain it was built for. The
rest of ``analysis/`` reports their consequences one mechanism at a time: the
rank inversion, the error floor, the repeated-job audit, the memory ladder.
This file does the one thing none of those do, which is to read the two
modifications *as an ablation* -- every factor against every axis, in one
pre-specified family, with the nulls turned into bounds and the bounds turned
into a budget.

Why that is not a restatement
-----------------------------
An ablation table that prints a mean difference and a star answers "did this
change help?" with "we could not tell". The design here can say more, because
the noise of every axis has already been measured:

1.  Every contrast is reported as an interval and as an equivalence bound. The
    smallest margin two one-sided tests reject non-equivalence for is
    ``|mean| + t_{1-alpha,n-1} * se``, the same estimator
    ``equivalence_bounds.py`` uses, so a null reads "equivalent within
    +-delta_min" rather than "not significant".
2.  Each bound is compared with a *decision* margin fixed in advance per axis
    and derived from this project's own measurements, never chosen to suit the
    result. ``MARGINS`` carries each margin with its provenance. The PSNR
    margin is the critical FP32 margin the survival criterion gives at the
    locked operating point: below it an FP32 advantage does not survive
    quantization, so it cannot change a deployment ordering. The latency margin
    is the 2% the reporting ladder is priced at; the memory margin is the 12.67%
    ten jobs resolve.
3.  A verdict comes out of that comparison rather than out of a p-value alone,
    and separates a resolved effect from a *material* one: ``gain`` and ``harm``
    are resolved and at least as large as the decision margin,
    ``gain-immaterial`` and ``harm-immaterial`` are resolved and smaller than
    it, ``equivalent`` is a positive null, ``indeterminate`` means the design
    could not see an effect of decision size, and ``sign-unstable`` prefixes a
    contrast resolved with both signs across strata. The immaterial labels are
    the ones this ablation mostly earns, and they are the point: a hundred
    paired images resolve a difference two orders of magnitude below the margin
    at which an FP32 ordering survives quantization.
4.  Multiplicity is controlled over the ablation family as a whole -- 24
    pre-specified primary tests, 12 per factor -- not within each axis
    separately, which is what reporting one ablation table actually requires.
5.  Every axis also reports the minimum effect the achieved sample could detect
    at 80% power, so an ``indeterminate`` cell states what it failed to see.

The second contribution is the cross-axis reading. The same modification is a
resolved gain on one axis, a resolved harm on another and equivalent on a
third, and the global-skip latency contrast is resolved with opposite signs on
different silicon. The agreement table counts that explicitly: how many axes a
modification wins, loses and ties, and the widest disagreement it shows.

The third is a check on the ablation protocol itself rather than on the
modifications. The usual ablation trains one model per arm and profiles it
once. This grid holds three retrainings and ten independent jobs per cell, so
the single-shot reading can be enumerated rather than argued about: every
one-seed quality reading and every one-job latency reading is compared with the
pooled estimate of the same contrast, and the share that reports the opposite
sign is reported per factor and per axis. ``ablation_single_shot_risk.csv``.

Scope, stated here because it bounds every number below
------------------------------------------------------
This is a one-factor-at-a-time ablation of two factors at two levels, not a
factorial: no cell holds both modifications at once, so no interaction is
estimable. The global-skip contrast is parameter-matched exactly (143,744 both
arms, one added ADD operator). The depth contrast is *not*: 1 -> 2 blocks also
moves parameters 20,992 -> 38,528, so its effect is the effect of the block and
of the capacity it carries, and the two cannot be separated here. No
distillation factor exists in the evidence despite the baseline's ``NoKD``
name. ``ablation_dose_response.py`` carries the archived multi-level sweeps,
which are single-seed and on a different PSNR scale.

Usage:  python3 -I analysis/ablation_study.py <project_root> <out_dir>
"""

import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common_io as cio  # noqa: E402

ALPHA = 0.05
POWER = 0.80
# (z_{1-alpha/2} + z_{power}) for alpha = 0.05, power = 0.80.
Z_SUM = float(stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(POWER))

# The two controlled factors. ``low`` is the reference arm, ``high`` the arm
# carrying the modification, so a positive effect is high minus low.
FACTORS = {
    "global_skip": {
        "low": "Baseline",
        "high": "GlobalSkip",
        "description": "one global skip connection added, parameters matched",
        "held_fixed": "parameter count (143,744), width, block count, "
                      "training configuration, seeds, evaluation protocol",
        "varies": "one global skip connection (+1 ADD operator, "
                  "+1 INT8 tensor in the exported graph)",
        "confounded_with": "none",
        "parameter_matched": 1,
    },
    "depth_b1_b2": {
        "low": "B1",
        "high": "B2",
        "description": "residual blocks 1 -> 2",
        "held_fixed": "width (64 channels), training configuration, seeds, "
                      "evaluation protocol",
        "varies": "residual block count 1 -> 2 (+5 operators, "
                  "+8 INT8 tensors in the exported graph)",
        "confounded_with": "parameter count (20,992 -> 38,528, +83.5%)",
        "parameter_matched": 0,
    },
}
FACTOR_ORDER = ["global_skip", "depth_b1_b2"]

# Decision margins, fixed before the contrasts were read. Each is a measured
# quantity of this project, named with the file it comes from, except the two
# relative conventions, which are stated as conventions.
MARGINS = {
    "psnr_db": {
        "kind": "absolute",
        "source": "results/ranking_survival_criterion.json :: "
                  "critical_margin_db_at_29db_gap_1e5",
        "rationale": "the FP32 margin a candidate needs at the locked 29 dB "
                     "operating point for its sign to survive quantization; "
                     "below it an FP32 difference cannot change a deployment "
                     "ordering",
    },
    "ssim": {
        "kind": "arm_ptq_loss",
        "source": "the reference arm's own measured SSIM quantization loss",
        "rationale": "a change smaller than what quantization already costs "
                     "on the same axis cannot move a post-quantization "
                     "decision",
    },
    "relative_10pct": {
        "kind": "relative",
        "value": 0.10,
        "source": "convention",
        "rationale": "the error-power screen's limit is a ratio rather than an "
                     "image count, and 10% is the ratio it resolves with a "
                     "practical image budget",
    },
    "latency_pct": {
        "kind": "absolute",
        "value": 2.0,
        "source": "results/reporting_rules.csv :: the ladder is priced at a "
                  "2% relative difference",
        "rationale": "2% is the relative latency difference the reporting "
                     "ladder treats as the practical resolution of a "
                     "deployment claim",
    },
    "memory_pct": {
        "kind": "absolute",
        "value": 12.67,
        "source": "results/memory_reproducibility.json :: "
                  "job_budget.ten_jobs_resolve_memory_pct",
        "rationale": "the relative peak-memory difference ten jobs per arm "
                     "resolve at 80% power; nothing smaller is claimable from "
                     "this grid",
    },
}

# The pre-specified primary family: 12 tests per factor, 24 in all. Holm
# controls the family-wise error rate over all 24; Benjamini-Hochberg is
# reported beside it. Secondary rows are computed and labelled but excluded.
PRIMARY_AXES = [
    "fp32_psnr_image", "int8_psnr_image",
    "fp32_ssim_image", "int8_ssim_image",
    "ptq_psnr_image", "ptq_ssim_image",
    "log_eps_cell",
] + [f"latency_{soc}" for soc in cio.SOCS]

# The score the challenge derives from an INT8 PSNR and a latency.
SCORE_C = 100.0
SCORE_REF_DB = 30.0


def derived_score(psnr_db, latency_ms):
    """S = 100 * 2^(2 (PSNR_INT8 - 30)) / t_ms, the challenge's local score."""
    return SCORE_C * 2.0 ** (2.0 * (psnr_db - SCORE_REF_DB)) / latency_ms


def benjamini_hochberg(pvals):
    """BH-adjusted p-values, in the order given."""
    p = np.asarray(pvals, dtype=float)
    n = p.size
    order = np.argsort(p)
    adj = np.empty(n, dtype=float)
    running = 1.0
    for rank in range(n - 1, -1, -1):
        idx = order[rank]
        running = min(running, p[idx] * n / (rank + 1))
        adj[idx] = running
    return adj


def tost_bound(mean, se, n):
    """Smallest margin two one-sided tests reject non-equivalence for."""
    return abs(mean) + float(stats.t.ppf(1 - ALPHA, n - 1)) * se


def paired_effect(low, high, n_eff=None):
    """Paired contrast of two aligned arrays, high minus low."""
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    diff = high - low
    n = diff.size
    mean = float(diff.mean())
    sd = float(diff.std(ddof=1))
    se = sd / np.sqrt(n)
    t_half = float(stats.t.ppf(1 - ALPHA / 2, n - 1))
    out = {
        "n": int(n),
        "unit_n": int(n if n_eff is None else n_eff),
        "mean_low": float(low.mean()),
        "mean_high": float(high.mean()),
        "effect": mean,
        "sd": sd,
        "se": float(se),
        "ci95_low": mean - t_half * se,
        "ci95_high": mean + t_half * se,
        "tost_bound": tost_bound(mean, se, n),
        "mde80": float(Z_SUM * sd / np.sqrt(n)),
        "test": "paired t",
    }
    if sd == 0.0:
        out.update({"p_raw": 1.0, "p_wilcoxon": 1.0})
        return out
    out["p_raw"] = float(stats.ttest_rel(high, low).pvalue)
    try:
        out["p_wilcoxon"] = float(stats.wilcoxon(diff).pvalue)
    except ValueError:
        out["p_wilcoxon"] = float("nan")
    return out


def welch_effect(low, high):
    """Two-sample Welch contrast of independent arrays, high minus low."""
    low = np.asarray(low, dtype=float)
    high = np.asarray(high, dtype=float)
    na, nb = low.size, high.size
    ma, mb = float(low.mean()), float(high.mean())
    va = float(low.var(ddof=1))
    vb = float(high.var(ddof=1))
    se = float(np.sqrt(va / na + vb / nb))
    dof = (va / na + vb / nb) ** 2 / (
        (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    mean = mb - ma
    t_half = float(stats.t.ppf(1 - ALPHA / 2, dof))
    sd_pooled = float(np.sqrt((va * (na - 1) + vb * (nb - 1)) / (na + nb - 2)))
    return {
        "n": int(min(na, nb)),
        "unit_n": int(min(na, nb)),
        "mean_low": ma,
        "mean_high": mb,
        "effect": mean,
        "sd": sd_pooled,
        "se": se,
        "dof": float(dof),
        "ci95_low": mean - t_half * se,
        "ci95_high": mean + t_half * se,
        "tost_bound": abs(mean) + float(stats.t.ppf(1 - ALPHA, dof)) * se,
        "mde80": float(Z_SUM * sd_pooled * np.sqrt(1.0 / na + 1.0 / nb)),
        "p_raw": float(stats.ttest_ind(high, low, equal_var=False).pvalue),
        "p_wilcoxon": float(stats.mannwhitneyu(high, low).pvalue),
        "test": "Welch t",
    }


def verdict(row, margin, higher_is_better, resolved_key="p_holm"):
    """Pre-specified label for one ablation cell.

    A rejection gives ``gain`` or ``harm``, suffixed ``-immaterial`` when the
    effect is smaller than the decision margin -- resolved, but below the size
    at which it could change a deployment decision. No rejection gives
    ``equivalent`` when the achieved TOST bound sits at or below the margin and
    ``indeterminate`` otherwise, the latter reporting what it could not see.
    """
    p = row.get(resolved_key, row["p_raw"])
    has_margin = margin is not None and np.isfinite(margin)
    if p is not None and np.isfinite(p) and p < ALPHA:
        favours = (row["effect"] > 0) == bool(higher_is_better)
        label = "gain" if favours else "harm"
        if has_margin and abs(row["effect"]) < margin:
            label += "-immaterial"
        return label
    if has_margin and row["tost_bound"] <= margin:
        return "equivalent"
    return "indeterminate"


def main(root, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    survival = cio_json(os.path.join(root, "results",
                                     "ranking_survival_criterion.json"))
    psnr_margin = float(survival["critical_margin_db_at_29db_gap_1e5"])
    MARGINS["psnr_db"]["value"] = psnr_margin

    per_img = cio.load_div2k_per_image(root)
    pq = cio.load_per_seed_quality(root)
    psd = cio.load_per_seed_div2k(root)
    lp = cio.load_lpips_per_image(root)
    jobs = cio.load_repeated_jobs(root)
    cells = cio.repeated_cells(jobs)
    audits = cio.load_graph_audits(root)

    # ---- the (set, seed) cell grid, with eps on the same moment estimator ---
    cellq = {}
    for r in pq:
        cellq[(r["dataset"], r["model"], r["seed"])] = r
    for (model, seed), v in psd.items():
        cellq[("DIV2K", model, seed)] = {
            "dataset": "DIV2K", "model": model, "seed": seed,
            "fp32_psnr": v["fp32_psnr"], "int8_psnr": v["int8_psnr"],
            "psnr_drop": v["psnr_drop"],
            "eps": float(cio.mse_from_psnr(v["int8_psnr"])
                         - cio.mse_from_psnr(v["fp32_psnr"])),
        }

    rows = []

    for factor in FACTOR_ORDER:
        spec = FACTORS[factor]
        lo, hi = spec["low"], spec["high"]
        dlo, dhi = per_img[lo], per_img[hi]

        # ---------------- image level, locked DIV2K, seed 42 ---------------
        ssim_margin = float(np.mean(dlo["ssim_drop"]))
        image_axes = [
            ("fp32_psnr_image", dlo["fp32_psnr"], dhi["fp32_psnr"],
             "FP32 PSNR", "dB", True, psnr_margin),
            ("int8_psnr_image", dlo["int8_psnr"], dhi["int8_psnr"],
             "INT8 PSNR", "dB", True, psnr_margin),
            ("fp32_ssim_image", dlo["fp32_ssim"], dhi["fp32_ssim"],
             "FP32 SSIM", "-", True, ssim_margin),
            ("int8_ssim_image", dlo["int8_ssim"], dhi["int8_ssim"],
             "INT8 SSIM", "-", True, ssim_margin),
            ("ptq_psnr_image", dlo["psnr_drop"], dhi["psnr_drop"],
             "PTQ loss (PSNR)", "dB", False,
             MARGINS["relative_10pct"]["value"] * abs(float(np.mean(dlo["psnr_drop"])))),
            ("ptq_ssim_image", dlo["ssim_drop"], dhi["ssim_drop"],
             "PTQ loss (SSIM)", "-", False,
             MARGINS["relative_10pct"]["value"] * abs(float(np.mean(dlo["ssim_drop"])))),
        ]
        for axis, a, b, label, unit, hib, margin in image_axes:
            r = paired_effect(a, b)
            r.update({"factor": factor, "axis": axis, "axis_label": label,
                      "unit": unit, "stratum": "100 paired DIV2K images, seed 42",
                      "higher_is_better": int(hib), "margin": float(margin),
                      "family": "primary"})
            rows.append(r)

        # ---------------- the scale-free axis, all nine cells --------------
        pairs = [(st, sd) for st in cio.EVAL_SETS for sd in cio.SEEDS]
        lo_eps = np.array([cellq[(st, lo, sd)]["eps"] for st, sd in pairs])
        hi_eps = np.array([cellq[(st, hi, sd)]["eps"] for st, sd in pairs])
        r = paired_effect(np.log(lo_eps), np.log(hi_eps))
        n_same = int(np.sum(np.sign(hi_eps - lo_eps) == np.sign(r["effect"])))
        r.update({
            "factor": factor, "axis": "log_eps_cell",
            "axis_label": "log error floor eps", "unit": "log",
            "stratum": "9 (evaluation set, seed) cells, nothing averaged",
            "higher_is_better": 0,
            "margin": float(np.log1p(MARGINS["relative_10pct"]["value"])),
            "family": "primary",
            "ratio_high_over_low": float(np.exp(r["effect"])),
            "n_cells_same_sign": n_same,
            "sign_test_p": float(stats.binomtest(n_same, len(pairs), 0.5,
                                                 alternative="greater").pvalue),
        })
        rows.append(r)

        # ---------------- repeated-job latency, ten jobs per arm -----------
        for soc in cio.SOCS:
            a = np.array([j["samples_ms"].mean() for j in cells[(lo, soc)]])
            b = np.array([j["samples_ms"].mean() for j in cells[(hi, soc)]])
            r = welch_effect(a, b)
            base = float(a.mean())
            r.update({
                "factor": factor, "axis": f"latency_{soc}",
                "axis_label": f"mean latency, {soc}", "unit": "ms",
                "stratum": "10 independent profiling jobs per arm, seed 42",
                "higher_is_better": 0,
                "effect_pct": 100.0 * r["effect"] / base,
                "effect_pct_of_high_arm": 100.0 * r["effect"] / float(b.mean()),
                "ci95_low_pct": 100.0 * r["ci95_low"] / base,
                "ci95_high_pct": 100.0 * r["ci95_high"] / base,
                "tost_bound_pct": 100.0 * r["tost_bound"] / base,
                "mde80_pct": 100.0 * r["mde80"] / base,
                "margin": MARGINS["latency_pct"]["value"] * base / 100.0,
                "family": "primary",
            })
            rows.append(r)

        # ---------------- secondary: peak memory, min of ten jobs ----------
        rng = np.random.default_rng(20261206)
        for soc in cio.SOCS:
            a = np.array([j["peak_memory_mb"] for j in cells[(lo, soc)]], dtype=float)
            b = np.array([j["peak_memory_mb"] for j in cells[(hi, soc)]], dtype=float)
            eff = float(b.min() - a.min())
            boot = np.array([
                rng.choice(b, b.size, replace=True).min()
                - rng.choice(a, a.size, replace=True).min()
                for _ in range(20000)])
            base = float(a.min())
            se = float(boot.std(ddof=1))
            rows.append({
                "factor": factor, "axis": f"peak_memory_{soc}",
                "axis_label": f"peak memory (min of 10), {soc}", "unit": "MB",
                "stratum": "lower envelope of 10 jobs per arm, seed 42",
                "higher_is_better": 0, "n": 10, "unit_n": 10,
                "mean_low": base, "mean_high": float(b.min()),
                "effect": eff, "sd": float(np.sqrt(a.var(ddof=1) + b.var(ddof=1))),
                "se": se,
                "ci95_low": float(np.percentile(boot, 2.5)),
                "ci95_high": float(np.percentile(boot, 97.5)),
                "tost_bound": abs(eff) + 1.6448536269514722 * se,
                "mde80": float(Z_SUM * se),
                "p_raw": float(min(1.0, 2.0 * min((boot <= 0).mean(),
                                                  (boot >= 0).mean()))),
                "p_wilcoxon": float("nan"),
                "test": "bootstrap of the minimum, 20,000 resamples",
                "effect_pct": 100.0 * eff / base,
                "tost_bound_pct": 100.0 * (abs(eff) + 1.6448536269514722 * se) / base,
                "mde80_pct": 100.0 * Z_SUM * se / base,
                "margin": MARGINS["memory_pct"]["value"] * base / 100.0,
                "family": "secondary",
            })

        # ---------------- secondary: the derived deployment score ----------
        psnr = {m: float(per_img[m]["int8_psnr"].mean()) for m in (lo, hi)}
        for soc in cio.SOCS:
            a = np.array([derived_score(psnr[lo], j["samples_ms"].mean())
                          for j in cells[(lo, soc)]])
            b = np.array([derived_score(psnr[hi], j["samples_ms"].mean())
                          for j in cells[(hi, soc)]])
            r = welch_effect(a, b)
            base = float(a.mean())
            r.update({
                "factor": factor, "axis": f"score_{soc}",
                "axis_label": f"derived deployment score, {soc}", "unit": "score",
                "stratum": "10 jobs per arm with the seed-42 INT8 PSNR",
                "higher_is_better": 1,
                "effect_pct": 100.0 * r["effect"] / base,
                "tost_bound_pct": 100.0 * r["tost_bound"] / base,
                "mde80_pct": 100.0 * r["mde80"] / base,
                "margin": MARGINS["latency_pct"]["value"] * base / 100.0,
                "family": "secondary",
            })
            rows.append(r)

        # ---------------- secondary: perceptual loss, Urban100 -------------
        for seed in cio.SEEDS:
            la = lp[("Urban100", lo, seed)]
            lb = lp[("Urban100", hi, seed)]
            ids = sorted(set(la) & set(lb))
            da = np.array([la[i][1] - la[i][0] for i in ids])
            db = np.array([lb[i][1] - lb[i][0] for i in ids])
            r = paired_effect(da, db)
            r.update({
                "factor": factor, "axis": f"lpips_ptq_urban100_seed{seed}",
                "axis_label": f"perceptual PTQ change, Urban100, seed {seed}",
                "unit": "LPIPS", "stratum": f"{len(ids)} paired Urban100 images",
                "higher_is_better": 0,
                "margin": MARGINS["relative_10pct"]["value"] * abs(float(da.mean())),
                "family": "secondary",
            })
            rows.append(r)

        # ---------------- secondary: seed-level level axes, per set --------
        for st in cio.EVAL_SETS:
            for key, label, hib in (("fp32_psnr", "FP32 PSNR", True),
                                    ("int8_psnr", "INT8 PSNR", True),
                                    ("psnr_drop", "PTQ loss (PSNR)", False)):
                a = np.array([cellq[(st, lo, sd)][key] for sd in cio.SEEDS])
                b = np.array([cellq[(st, hi, sd)][key] for sd in cio.SEEDS])
                r = paired_effect(a, b)
                margin = (psnr_margin if key != "psnr_drop" else
                          MARGINS["relative_10pct"]["value"] * abs(float(a.mean())))
                r.update({
                    "factor": factor, "axis": f"{key}_seed_{st}",
                    "axis_label": f"{label}, {st}", "unit": "dB",
                    "stratum": "3 retrained seeds, set means",
                    "higher_is_better": int(hib), "margin": float(margin),
                    "family": "secondary",
                })
                rows.append(r)
            # the scale-free axis resolved per evaluation set
            a = np.log([cellq[(st, lo, sd)]["eps"] for sd in cio.SEEDS])
            b = np.log([cellq[(st, hi, sd)]["eps"] for sd in cio.SEEDS])
            r = paired_effect(a, b)
            r.update({
                "factor": factor, "axis": f"log_eps_seed_{st}",
                "axis_label": f"log error floor eps, {st}", "unit": "log",
                "stratum": "3 retrained seeds, set means",
                "higher_is_better": 0,
                "margin": float(np.log1p(MARGINS["relative_10pct"]["value"])),
                "ratio_high_over_low": float(np.exp(r["effect"])),
                "family": "secondary",
            })
            rows.append(r)

        # ---------------- deterministic structural cost --------------------
        fl = cio.graph_features(audits[lo])
        fh = cio.graph_features(audits[hi])
        for key, label in (("total_operators", "compiled operators"),
                           ("int8_tensors", "INT8 tensors"),
                           ("convolutions", "convolutions")):
            rows.append({
                "factor": factor, "axis": f"structure_{key}",
                "axis_label": label, "unit": "count",
                "stratum": "exported INT8 graph audit, exact",
                "higher_is_better": 0, "n": 1, "unit_n": 1,
                "mean_low": float(fl[key]), "mean_high": float(fh[key]),
                "effect": float(fh[key] - fl[key]), "sd": 0.0, "se": 0.0,
                "ci95_low": float(fh[key] - fl[key]),
                "ci95_high": float(fh[key] - fl[key]),
                "tost_bound": 0.0, "mde80": 0.0, "p_raw": float("nan"),
                "p_wilcoxon": float("nan"), "test": "exact count",
                "margin": float("nan"), "family": "deterministic",
            })
        rows.append({
            "factor": factor, "axis": "structure_parameters",
            "axis_label": "parameters", "unit": "count",
            "stratum": "pre-training architecture audit, exact",
            "higher_is_better": 0, "n": 1, "unit_n": 1,
            "mean_low": float(cio.PARAMS[lo]), "mean_high": float(cio.PARAMS[hi]),
            "effect": float(cio.PARAMS[hi] - cio.PARAMS[lo]),
            "sd": 0.0, "se": 0.0,
            "ci95_low": float(cio.PARAMS[hi] - cio.PARAMS[lo]),
            "ci95_high": float(cio.PARAMS[hi] - cio.PARAMS[lo]),
            "tost_bound": 0.0, "mde80": 0.0, "p_raw": float("nan"),
            "p_wilcoxon": float("nan"), "test": "exact count",
            "margin": float("nan"), "family": "deterministic",
        })

    # ---------------- multiplicity over the pre-specified family -----------
    primary = [r for r in rows if r["family"] == "primary"]
    assert len(primary) == len(FACTOR_ORDER) * len(PRIMARY_AXES), \
        f"primary family is {len(primary)} rows, expected " \
        f"{len(FACTOR_ORDER) * len(PRIMARY_AXES)}"
    praw = [r["p_raw"] for r in primary]
    for r, ph, pb in zip(primary, cio.holm(praw), benjamini_hochberg(praw)):
        r["p_holm"] = float(ph)
        r["p_bh"] = float(pb)
    for r in rows:
        if r["family"] != "primary":
            r["p_holm"] = float("nan")
            r["p_bh"] = float("nan")

    for r in rows:
        if r["family"] == "deterministic":
            r["verdict"] = "cost" if r["effect"] > 0 else (
                "saving" if r["effect"] < 0 else "none")
            continue
        key = "p_holm" if r["family"] == "primary" else "p_raw"
        r["verdict"] = verdict(r, r.get("margin"), r["higher_is_better"],
                               resolved_key=key)
        m = r.get("margin")
        r["material"] = int(r["verdict"].split("-")[0] in ("gain", "harm")
                            and m is not None and np.isfinite(m)
                            and abs(r["effect"]) >= m)

    # a contrast resolved with both signs across the targets of one axis family
    # is relabelled: the ablation's answer depends on the silicon it was read on
    for factor in FACTOR_ORDER:
        for prefix in ("latency_", "score_", "peak_memory_"):
            fam = [r for r in rows if r["factor"] == factor
                   and r["axis"].startswith(prefix)]
            resolved = [r for r in fam
                        if r["verdict"].split("-")[0] in ("gain", "harm")]
            directions = {r["verdict"].split("-")[0] for r in resolved}
            if directions == {"gain", "harm"}:
                for r in resolved:
                    r["verdict"] = f"sign-unstable ({r['verdict']})"

    # ---------------- would a single-shot ablation have agreed? ------------
    single = []
    for factor in FACTOR_ORDER:
        spec = FACTORS[factor]
        lo, hi = spec["low"], spec["high"]

        # one retraining per arm, quality: 3 seeds x 3 evaluation sets
        for key, label in (("fp32_psnr", "FP32 PSNR"),
                           ("int8_psnr", "INT8 PSNR")):
            readings, pooled = [], []
            for st in cio.EVAL_SETS:
                for sd in cio.SEEDS:
                    d = cellq[(st, hi, sd)][key] - cellq[(st, lo, sd)][key]
                    readings.append(d)
                    pooled.append(d)
            pooled_sign = np.sign(np.mean(pooled))
            wrong = int(np.sum(np.sign(readings) != pooled_sign))
            mags = np.abs(readings)
            ref = abs(float(np.mean(pooled)))
            single.append({
                "factor": factor, "axis": f"{key}_single_seed",
                "axis_label": f"{label}, one retraining per arm",
                "n_readings": len(readings),
                "pooled_effect": float(np.mean(pooled)),
                "n_sign_reversed": wrong,
                "sign_error_rate_pct": 100.0 * wrong / len(readings),
                "median_magnitude_error_pct": float(
                    np.median(100.0 * np.abs(mags - ref) / ref)) if ref else
                    float("nan"),
                "unit": "one (evaluation set, seed) reading",
            })

        # one profiling job per arm: 10 x 10 readings per target
        for soc in cio.SOCS:
            a = np.array([j["samples_ms"].mean() for j in cells[(lo, soc)]])
            b = np.array([j["samples_ms"].mean() for j in cells[(hi, soc)]])
            pooled_eff = float(b.mean() - a.mean())
            pooled_sign = np.sign(pooled_eff)
            grid = b[None, :] - a[:, None]
            wrong = int(np.sum(np.sign(grid) != pooled_sign))
            ref = abs(pooled_eff)
            single.append({
                "factor": factor, "axis": f"latency_{soc}_single_job",
                "axis_label": f"mean latency, {soc}, one job per arm",
                "n_readings": int(grid.size),
                "pooled_effect": pooled_eff,
                "n_sign_reversed": wrong,
                "sign_error_rate_pct": 100.0 * wrong / grid.size,
                "median_magnitude_error_pct": float(
                    np.median(100.0 * np.abs(np.abs(grid) - ref) / ref))
                    if ref else float("nan"),
                "unit": "one (job, job) reading",
            })

    # ---------------- cross-axis agreement ---------------------------------
    agreement = []
    for factor in FACTOR_ORDER:
        sel = [r for r in rows if r["factor"] == factor
               and r["family"] in ("primary", "secondary")]
        counts = {}
        for r in sel:
            v = r["verdict"].split(" ")[0]
            counts[v] = counts.get(v, 0) + 1
        lat = [r for r in sel if r["axis"].startswith("latency_")]
        pcts = [r["effect_pct"] for r in lat]
        material = [r for r in sel if r.get("material")]
        agreement.append({
            "factor": factor,
            "n_axes": len(sel),
            "n_gain": counts.get("gain", 0),
            "n_gain_immaterial": counts.get("gain-immaterial", 0),
            "n_harm": counts.get("harm", 0),
            "n_harm_immaterial": counts.get("harm-immaterial", 0),
            "n_equivalent": counts.get("equivalent", 0),
            "n_indeterminate": counts.get("indeterminate", 0),
            "n_sign_unstable": counts.get("sign-unstable", 0),
            "n_material": len(material),
            "material_axes": "; ".join(sorted(r["axis"] for r in material)),
            "latency_effect_pct_min": float(min(pcts)),
            "latency_effect_pct_max": float(max(pcts)),
            "latency_sign_changes": int(len({np.sign(p) for p in pcts})) - 1,
            "widest_disagreement_pct": float(max(pcts) - min(pcts)),
            "quality_verdict_primary": next(
                r["verdict"] for r in sel if r["axis"] == "int8_psnr_image"),
            "floor_verdict": next(
                r["verdict"] for r in sel if r["axis"] == "log_eps_cell"),
        })

    # ---------------- what the modification cost per unit bought -----------
    cost = []
    for factor in FACTOR_ORDER:
        spec = FACTORS[factor]
        lo, hi = spec["low"], spec["high"]
        d_psnr = float(per_img[hi]["int8_psnr"].mean()
                       - per_img[lo]["int8_psnr"].mean())
        d_par = cio.PARAMS[hi] - cio.PARAMS[lo]
        fl = cio.graph_features(audits[lo])["total_operators"]
        fh = cio.graph_features(audits[hi])["total_operators"]
        for soc in cio.SOCS:
            a = np.array([j["samples_ms"].mean() for j in cells[(lo, soc)]])
            b = np.array([j["samples_ms"].mean() for j in cells[(hi, soc)]])
            lat_factor = float(b.mean() / a.mean())
            permitted = 4.0 ** d_psnr          # iso-score latency budget
            cost.append({
                "factor": factor, "soc": soc,
                "int8_psnr_gain_db": d_psnr,
                "latency_factor": lat_factor,
                "latency_change_pct": 100.0 * (lat_factor - 1.0),
                "db_per_percent_latency": (
                    d_psnr / (100.0 * (lat_factor - 1.0))
                    if abs(lat_factor - 1.0) > 1e-12 else float("nan")),
                "score_permitted_latency_factor": float(permitted),
                "score_efficiency": float(permitted / lat_factor),
                "score_positive": int(permitted > lat_factor),
                "db_per_1k_parameters": (d_psnr / (d_par / 1000.0)
                                         if d_par else float("nan")),
                "db_per_added_operator": (d_psnr / (fh - fl)
                                          if fh != fl else float("nan")),
            })

    # ---------------- what the design could and could not see --------------
    power = []
    for r in rows:
        if r["family"] == "deterministic" or r["sd"] == 0.0:
            continue
        eff = abs(r["effect"])
        mde = r["mde80"]
        n_needed = (float(np.ceil(Z_SUM ** 2 * (r["sd"] / eff) ** 2))
                    if eff > 0 else float("inf"))
        if r["test"].startswith("Welch"):
            n_needed = (float(np.ceil(2.0 * Z_SUM ** 2 * (r["sd"] / eff) ** 2))
                        if eff > 0 else float("inf"))
        power.append({
            "factor": r["factor"], "axis": r["axis"], "unit": r["unit"],
            "n_achieved": r["n"], "observed_effect": r["effect"],
            "mde80": mde,
            "effect_over_mde": float(eff / mde) if mde > 0 else float("nan"),
            "n_for_observed_effect": n_needed,
            "detectable": int(eff >= mde),
            "verdict": r["verdict"],
        })

    # ---------------- write ------------------------------------------------
    eff_header = ["factor", "axis", "axis_label", "unit", "stratum", "family",
                  "test", "n", "mean_low", "mean_high", "effect", "effect_pct",
                  "effect_pct_of_high_arm", "ratio_high_over_low",
                  "sd", "se", "ci95_low", "ci95_high", "tost_bound",
                  "tost_bound_pct", "margin", "mde80", "mde80_pct",
                  "p_raw", "p_wilcoxon", "p_holm", "p_bh",
                  "n_cells_same_sign", "sign_test_p",
                  "higher_is_better", "material", "verdict"]
    cio.write_csv(os.path.join(out_dir, "ablation_effects.csv"), eff_header,
                  [[_fmt(r.get(k)) for k in eff_header] for r in rows])

    cio.write_csv(
        os.path.join(out_dir, "ablation_design.csv"),
        ["factor", "low_arm", "high_arm", "description", "varies",
         "held_fixed", "confounded_with", "parameter_matched",
         "params_low", "params_high", "operators_low", "operators_high",
         "n_seeds", "n_evaluation_sets", "n_images_locked", "n_targets",
         "n_jobs_per_cell", "protocol"],
        [[f, FACTORS[f]["low"], FACTORS[f]["high"], FACTORS[f]["description"],
          FACTORS[f]["varies"], FACTORS[f]["held_fixed"],
          FACTORS[f]["confounded_with"], FACTORS[f]["parameter_matched"],
          cio.PARAMS[FACTORS[f]["low"]], cio.PARAMS[FACTORS[f]["high"]],
          cio.graph_features(audits[FACTORS[f]["low"]])["total_operators"],
          cio.graph_features(audits[FACTORS[f]["high"]])["total_operators"],
          len(cio.SEEDS), len(cio.EVAL_SETS), 100, len(cio.SOCS),
          cio.N_JOBS_PER_CELL,
          "locked RGB 1280x720 -> 3840x2160, three-pixel shave"]
         for f in FACTOR_ORDER])

    agr_header = ["factor", "n_axes", "n_gain", "n_gain_immaterial", "n_harm",
                  "n_harm_immaterial", "n_equivalent", "n_indeterminate",
                  "n_sign_unstable", "n_material", "quality_verdict_primary",
                  "floor_verdict", "latency_effect_pct_min",
                  "latency_effect_pct_max", "latency_sign_changes",
                  "widest_disagreement_pct", "material_axes"]
    cio.write_csv(os.path.join(out_dir, "ablation_agreement.csv"), agr_header,
                  [[_fmt(a[k]) for k in agr_header] for a in agreement])

    single_header = ["factor", "axis", "axis_label", "unit", "n_readings",
                     "pooled_effect", "n_sign_reversed", "sign_error_rate_pct",
                     "median_magnitude_error_pct"]
    cio.write_csv(os.path.join(out_dir, "ablation_single_shot_risk.csv"),
                  single_header,
                  [[_fmt(s[k]) for k in single_header] for s in single])

    cost_header = ["factor", "soc", "int8_psnr_gain_db", "latency_factor",
                   "latency_change_pct", "db_per_percent_latency",
                   "score_permitted_latency_factor", "score_efficiency",
                   "score_positive", "db_per_1k_parameters",
                   "db_per_added_operator"]
    cio.write_csv(os.path.join(out_dir, "ablation_cost_effectiveness.csv"),
                  cost_header,
                  [[_fmt(c[k]) for k in cost_header] for c in cost])

    power_header = ["factor", "axis", "unit", "n_achieved", "observed_effect",
                    "mde80", "effect_over_mde", "n_for_observed_effect",
                    "detectable", "verdict"]
    cio.write_csv(os.path.join(out_dir, "ablation_power.csv"), power_header,
                  [[_fmt(p[k]) for k in power_header] for p in power])

    summary = {
        "design": {
            "kind": "one-factor-at-a-time, two factors, two levels each",
            "factorial": 0,
            "interaction_estimable": 0,
            "factors": {f: FACTORS[f] for f in FACTOR_ORDER},
            "n_seeds": len(cio.SEEDS),
            "n_evaluation_sets": len(cio.EVAL_SETS),
            "n_images_locked_protocol": 100,
            "n_targets": len(cio.SOCS),
            "n_jobs_per_cell": cio.N_JOBS_PER_CELL,
            "n_repeated_jobs": cio.N_REPEATED_JOBS,
        },
        "protocol": {
            "alpha": ALPHA, "power": POWER, "z_sum": Z_SUM,
            "primary_family_size": len(primary),
            "primary_axes_per_factor": PRIMARY_AXES,
            "multiplicity": "Holm over the 24 primary tests; "
                            "Benjamini-Hochberg reported beside it",
            "equivalence": "delta_min = |mean| + t_{1-alpha,n-1} * se, the "
                           "estimator of equivalence_bounds.py",
            "margins": MARGINS,
            "verdict_rule": {
                "gain": "Holm-controlled rejection in the favourable direction",
                "harm": "Holm-controlled rejection in the unfavourable direction",
                "equivalent": "no rejection and the achieved TOST bound sits "
                              "at or below the decision margin",
                "indeterminate": "no rejection and the TOST bound exceeds the "
                                 "margin, so the design could not see an "
                                 "effect of decision size",
                "sign-unstable": "the same contrast resolved with both signs "
                                 "across strata",
            },
        },
        "effects": rows,
        "agreement": agreement,
        "cost_effectiveness": cost,
        "power": power,
        "single_shot_risk": single,
        "limitations": [
            "one factor at a time: no cell carries both modifications, so no "
            "interaction is estimable",
            "two levels per factor in the confirmatory tier; the multi-level "
            "sweeps are archived, single-seed and on a different PSNR scale "
            "(ablation_dose_response.py)",
            "the depth contrast is confounded with parameter count "
            "(20,992 -> 38,528), so its effect is the block and its capacity "
            "together",
            "no distillation arm exists in the evidence, so the baseline's "
            "NoKD name cannot be ablated",
            "the latency, memory and score axes are the seed-42 checkpoints "
            "repeated on one vendor's profiling service, so they bound the "
            "reproducibility of a profile and not variation across retrainings",
            "the perceptual axis is one metric on one evaluation set",
        ],
    }
    cio.write_json(os.path.join(out_dir, "ablation_study.json"), summary)

    _report(rows, agreement, cost, power, single, psnr_margin)


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, float) and not np.isfinite(v):
        return ""
    if isinstance(v, (float, np.floating)):
        a = abs(float(v))
        if a and (a < 1e-4 or a >= 1e6):
            return f"{float(v):.6e}"
        return f"{float(v):.6f}"
    return str(v)


def cio_json(path):
    import json
    with open(path) as fh:
        return json.load(fh)


def _report(rows, agreement, cost, power, single, psnr_margin):
    print("Controlled ablation, read as a negative result")
    print(f"  design: one factor at a time, 2 factors x 2 levels; "
          f"no factorial cell, so no interaction is estimable")
    print(f"  primary family: 24 tests (12 per factor) under Holm")
    print(f"  PSNR decision margin: {psnr_margin:.4f} dB "
          f"(survival criterion at the locked operating point)")
    for factor in FACTOR_ORDER:
        spec = FACTORS[factor]
        print(f"\n{factor}: {spec['high']} - {spec['low']} "
              f"({spec['description']})")
        print(f"  confounded with: {spec['confounded_with']}")
        print(f"  {'axis':28s} {'effect':>12s} {'95% CI':>24s} "
              f"{'+-delta_min':>12s} {'p_Holm':>10s}  verdict")
        for r in rows:
            if r["factor"] != factor or r["family"] != "primary":
                continue
            p = r["p_holm"]
            pct = f" ({r['effect_pct']:+.2f}%)" if "effect_pct" in r else ""
            print(f"  {r['axis']:28s} {r['effect']:+12.6f} "
                  f"[{r['ci95_low']:+.5f},{r['ci95_high']:+.5f}] "
                  f"{r['tost_bound']:12.6f} "
                  f"{p:10.3e}  {r['verdict']}{pct}")
    print("\nCross-axis agreement")
    for a in agreement:
        print(f"  {a['factor']}: {a['n_axes']} axes -> "
              f"{a['n_gain']} material gain, "
              f"{a['n_gain_immaterial']} immaterial gain, "
              f"{a['n_harm']} material harm, "
              f"{a['n_harm_immaterial']} immaterial harm, "
              f"{a['n_equivalent']} equivalent, "
              f"{a['n_indeterminate']} indeterminate, "
              f"{a['n_sign_unstable']} sign-unstable "
              f"({a['n_material']} material in all, sign-unstable included)")
        print(f"      latency {a['latency_effect_pct_min']:+.2f}% to "
              f"{a['latency_effect_pct_max']:+.2f}% "
              f"(span {a['widest_disagreement_pct']:.2f} points); "
              f"material axes: {a['material_axes'] or 'none'}")
    print("\nWould a single-shot ablation have agreed?")
    for s in single:
        print(f"  {s['factor']:12s} {s['axis']:28s} "
              f"{s['n_sign_reversed']:4d}/{s['n_readings']:<4d} readings "
              f"reverse the sign ({s['sign_error_rate_pct']:5.1f}%), "
              f"magnitude error median {s['median_magnitude_error_pct']:.1f}%")
    print("\nWhat each modification cost for what it bought")
    for c in cost:
        print(f"  {c['factor']:12s} {c['soc']:7s} "
              f"dPSNR {c['int8_psnr_gain_db']:+.4f} dB, latency "
              f"{c['latency_change_pct']:+6.2f}%, iso-score efficiency "
              f"{c['score_efficiency']:.3f} "
              f"({'positive' if c['score_positive'] else 'negative'})")
    und = [p for p in power if p["verdict"] == "indeterminate"]
    print(f"\nIndeterminate cells: {len(und)} of {len(power)}; "
          f"each reports the effect it could not have seen")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} <project_root> <out_dir>")
    main(sys.argv[1], sys.argv[2])
