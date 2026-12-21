# Additive Quantization Error Power and Compiled-Cycle Screening for Super-Resolution on Mobile NPUs

Graph-specific quantization error power, held-out ordering, deployment costs and target-specific compiled-cycle screening.

## Rebuild from the saved measurements

Tested with Python 3.12 on Linux. From this directory, use a fresh environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -I verify_results.py --inputs
sh run_all.sh
```

The runner executes the scripts in list in order. Each run replaces generated results, figures and logs inside this copy. The expected directory contains frozen reference values and is never used as a source for the analysis. To recheck after a run, use `python3 -I verify_results.py`. On failure inspect logs for the named script. No sibling repository, device account, dataset download or model file is needed for analysis.

## Evidence map

| Output | Source in results/ or analysis/ |
|---|---|
| Table I | ptq_noise_floor_cross_dataset.csv, eps_variance_three_way.csv |
| Table II | ranking_inversion.csv |
| Table III | prediction_ledger.csv, ranking_survival_heldout.csv, cycle_sign_forecast.csv |
| Figures 1–3 | make_lead_figures.py, run last to select the four-panel budget plot |
| Supplemental results | ablation_effects.csv, repeated_job_contrasts.csv and other results identified in supplement Sections S-V and S-VII |

The 24-cell mean absolute errors are 0.00839 and 0.01912 dB. The held-out sign counts are 28/36 and 14/36. All 10 cycle signs matched but only 8 audit contrasts were resolved. Service hours describe audit cost. Zero incremental profiling in the cost table assumes existing cycles. The ten-image experiment and the normal approximation use different estimators. Historical sweeps stay separate from the locked evaluation. Fig. S-12 uses the archived ledger in archive/ as input. This ledger reflects an earlier abstract and is not a compliance test of current wording. Additional exploratory plots may be generated.

## Scope and checks

The package contains 258 input CSV and JSON files and 165 reference outputs. SHA256SUMS protects release inputs and scripts. CSV order, JSON structure and strings are checked. Numeric comparison allows relative differences of 1e-8 and absolute differences of 1e-12, with 1e-7 relative tolerance for functional-form fits in floor_model_validation.json due to solver precision. Figure presence is checked separately. Rendering varies with fonts and platform. The checks do not validate every sentence of the manuscript.

The 78 rows in SHARED_SHA256.txt identify identical files in the companion QDP package. Both studies reuse the same four model variants and measurements. Their results are correlated. The two archives support independent execution, not independent experimental replication. Personal home paths were replaced by RESEARCH_HOME in both copies. Historical paths and provider identifiers are provenance metadata.

The protocol uses three seeds, RGB evaluation, no external padding and a three-pixel shave. Adapted benchmarks use fixed mobile dimensions. Preserve provider labels, including proxy targets. This archive supports reanalysis only. It excludes weights, model binaries, training images and calibration images. It does not rerun training, conversion or profiling.

## Citation and rights

See CITATION.cff for proposed contributor order. Publication identifiers are pending. No reuse license is granted by this draft. Confirm author, institution and third-party permissions before distribution.
