# Additive Quantization Error Power and Compiled-Cycle Screening for Super-Resolution on Mobile NPUs

How well does a floating-point ranking predict which super-resolution model will perform best after quantization? This repository evaluates two predictors for mobile deployment. One uses graph-specific error power to estimate image quality. The other uses existing cycle counts to compare latency on five Snapdragon targets.

| Evaluation | Result | Recorded evidence |
|---|---|---|
| INT8 quality across 24 held-out cases | Mean absolute error of 0.0084 dB with error power versus 0.0191 dB with transferred decibel loss | [Quality predictions](expected/floor_model_prediction_crossset.csv) |
| Pairwise INT8 ordering | 28 of 36 correct with the model versus 14 of 36 using FP32 order | [Held-out comparisons](expected/ranking_survival_heldout.csv) |
| Latency with target-specific calibration | 3.21% mean absolute percentage error across 20 cases | [Calibration results](expected/cycle_latency_within_target_loo.csv) |
| Direction of latency changes | All 10 observed directions matched the cycle ratios. The audit statistically resolved 8 of the 10 contrasts. | [Cycle ratios and audit](expected/cycle_sign_forecast.csv) |

The 111.9 service hours refer to the original 200-job profiling audit. The cycle analysis assumes access to existing profiles. Acquiring new profiles may take additional device time.

## Quick start

The repository runs independently from saved measurements. It requires no device account, model download or companion checkout. Training, conversion and device profiling are outside the scope of this release.

Tested with Python 3.12 on Linux. If you downloaded the ZIP, extract it and open the folder containing `run_all.sh`. Skip the first two commands below. For a private checkout, use an account with repository access.

```sh
git clone https://github.com/27Mohsin/SR-Quantization-Error-Power.git
cd SR-Quantization-Error-Power
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
sh run_all.sh
```

The [runner](run_all.sh) verifies input hashes, runs the [analysis scripts](analysis/) in the [listed order](list) and checks the results. Reruns replace generated files in `results/`, `figures/` and `logs/`. If a step fails, inspect its log in `logs/`.

**Expected final output**

```text
PASS 165 reference files
Figure files present
```

For a quick integrity check before installing dependencies, run `python3 -I verify_results.py --inputs` from the repository root. After a rebuild, run `python3 -I verify_results.py` to repeat the comparison without rerunning the analysis.

## Find a paper result

Links below open the archived reference files. Regenerated tables use the same filenames under `results/`.

| Paper item | Source |
|---|---|
| Table I | [Error power by dataset](expected/ptq_noise_floor_cross_dataset.csv) and [variance components](expected/eps_variance_three_way.csv) |
| Table II | [Six pairwise contrasts](expected/ranking_inversion.csv) |
| Table III | [Prediction ledger](expected/prediction_ledger.csv) and the held-out comparisons linked above |
| Figures 1–3 | [Main figure script](analysis/make_lead_figures.py) |
| Supplement | [Ablation effects](expected/ablation_effects.csv), [repeated jobs](expected/repeated_job_contrasts.csv) and [all reference results](expected/) |

The ten-image moment estimator recovered the four-model ordering in 91.7% of draws. The [sample-size calculation](expected/screen_sizing_rule.csv) concerns a different estimator, the arithmetic mean of paired differences. It gives about 8,232 images for B1 versus B2. See [sampling results](expected/screen_estimator_by_budget.csv).

Keep the script order intact. The main figure script generates the four-panel version of Figure 3 after an earlier plotting script uses the same filename. Supplementary Figure S-12 reads an [archived ledger](archive/abstract_claim_ledger.csv) from an earlier abstract.

## Data sources and measurement protocol

The primary evaluation uses four residual network variants and training seeds 42, 123 and 2026. The fixed 3× protocol uses 1280 × 720 inputs, 3840 × 2160 targets and RGB quality evaluation with a three-pixel border shave and no external padding. Device labels include representative targets. Historical sweeps use a separate protocol and are analyzed separately.

The [controlled experiments](reproducibility_package/) and [multi-seed evidence](multiseed_evidence/) contain 258 input files. The [shared manifest](SHARED_SHA256.txt) identifies 78 files also used by the [companion study](https://github.com/27Mohsin/QDP-Super-Resolution). Both studies draw on the same experimental series. Their results are correlated. The companion repository may require separate access.

Weights, exported model binaries, source images and calibration images are excluded. Archived paths are provenance metadata. Personal home directories are represented by `RESEARCH_HOME`.

## Verification

[SHA256SUMS](SHA256SUMS) covers the tracked inputs, reference results, scripts and documentation. The [verifier](verify_results.py) compares CSV rows in order and checks JSON structure and values. Numeric tolerances are 1e-8 relative and 1e-12 absolute, with a relative tolerance of 1e-7 for the functional-form fits in floor_model_validation.json. It checks the PNG signatures of [the 19 required figures](figures.txt). Fonts and rendering can vary across platforms.

## Citation

Use [CITATION.cff](CITATION.cff) for the software authors. When reporting a reproduction, include the Git commit or archived version you used.

```bibtex
@software{ikram_sr_power,
  author = {Ikram, Mohsin and Timofte, Radu and Ignatov, Dmitry},
  title = {{Additive Quantization Error Power and Compiled-Cycle Screening for Super-Resolution on Mobile NPUs}},
  year = {2026},
  url = {https://github.com/27Mohsin/SR-Quantization-Error-Power}
}
```

## License

The authors release the original code in [analysis/](analysis/), [run_all.sh](run_all.sh) and [verify_results.py](verify_results.py) under the [MIT License](LICENSE).

The authors release their original [reference results](expected/) and study measurements under [CC BY 4.0](LICENSE-DATA). Raw provider records and third-party inputs retain their own terms. See [data sources and exclusions](THIRD_PARTY.md) before redistributing any files.
