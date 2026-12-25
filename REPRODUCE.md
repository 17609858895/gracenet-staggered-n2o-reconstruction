# Reproduction workflow and input contracts

The source scripts retain the project's original dated directory names. Run them from the repository root. They create separate `results/` subdirectories, which are excluded from Git. This release includes the important scientific code and small frozen parameter files; it does not contain the large intermediate data or saved neural-network weights.

## 1. Obtain the source observations

Download the GRACEnet/NATRES workbook from https://doi.org/10.15482/USDA.ADC/1235557 and place the unchanged `natres.xlsx` at `01_原始数据/natres.xlsx` relative to this repository. Preserve the source observation/interpolation flag. The code selects measured N₂O, retains negative and zero fluxes, and resolves treatment identifiers before constructing the model table.

The KBS external workbook is available through https://doi.org/10.5061/dryad.9cnp5hqv1. It can remain anywhere; pass its path to `scripts/run_kbs_external.py`.

## 2. Prepare the GRACEnet analysis table

The following are the actual upstream producers, not just imports inferred from the estimator:

```bash
python scripts/pilot_feasibility.py
python evidence/data_check/review_data.py
python evidence/data_check/candidate_observed_treatment_day.py
python evidence/data_check/validate_candidate_keys.py
python evidence/data_check/review_event_budget.py
python scripts/prepare_pulse_feasibility.py
python scripts/benchmark20.py --prepare
```

`pilot_feasibility.py` also runs historical pilot analyses when creating `results/pilot/site_location_clusters.csv`; those pilot scores are not the matched-task manuscript results. The review scripts produce the observed treatment-day table, key validation, weather source means and positive nitrogen-management records required by `prepare_pulse_feasibility.py`. The resulting model table and feature declarations are saved in `results/pulse_feasibility_20261017/`.

## 3. Create location-held-out priors and the matched design

```bash
python scripts/benchmark20.py --run --models HistGradientBoosting --workers 1
python scripts/benchmark_learned_event_gp.py --run --workers 1
python scripts/benchmark_cross_unit_design.py --prepare
python scripts/benchmark_cross_unit_design.py --run --workers 1
python scripts/summarize_cross_unit_design.py
python scripts/check_cross_unit_inputs.py
```

The matched task reads `results/benchmark20_20261017/data.parquet`, `dense_units.csv`, the HGB outer predictions and `learned_event_gp/outer_*/inner_oof_predictions.parquet` with their provenance files and stationary GP parameter files. These are generated upstream; copying only the main GP script cannot reproduce the fit. The released parameter files are available for inference and external validation, while a full new training run must preserve its own generated protocol and source hashes. To compute the separate twenty-regressor benchmark, omit `--models HistGradientBoosting` and allow the full model list.

The shared GP is trained only on the six other eligible locations within a matched-task fold. The HGB prior's broader training population differs; inspect the source protocol and manuscript methods before interpreting these as identical training sets. Support schedules are selected without reading flux magnitude. The primary common query excludes the union of the unit's supports across all three schedules.

## 4. Output-scale and information-sharing diagnostics

```bash
python scripts/evaluate_v6_outputs.py --prepare
python scripts/evaluate_v6_outputs.py --run --workers 1
python scripts/summarize_v6_outputs.py
python scripts/analyze_v6_information_borrowing.py
```

These stages consume the matched task's saved supports, query predictions, covariance parameters and model table. They do not create new independent observations. Definitions of strata, location aggregation and bootstrap intervals are embedded in the protocols and scripts. Signed-log performance, original-scale performance and measured-window integration are separate endpoints.

The archived event/association scripts `prepare_v8_mechanism.py`, `analyze_v8_event_performance.py` and `analyze_v8_observational_mechanism.py` are included as scientific source code. They also consume the original development framework/source hashes, earlier figure-result directories and the HGB SHAP summary (`results/v7_hgb_shap/global_importance.csv`). Those materials are not distributed in this compact code release, so the archived event-diagnostic chain is not a standalone runnable-from-raw pathway here. Full archived diagnostic execution requires those additional original caches; the portable external GP test and synthetic example do not require them.

## 5. Deep residual imputation and paired contrasts

```bash
python scripts/train_v9_deep_baselines.py --run --workers 1
python scripts/summarize_v9_deep.py
python scripts/revision20261021_matched_budget_analysis.py
```

The training CLI exposes the fixed outer-fold and method options; use it to run SAITS, BRITS and BRITS + MIT before summarizing. It requires the matched task's data/support manifests and nested HGB priors. The source records the fixed update budget, seed, scaling and label-perturbation checks. The twenty support allocations are not twenty independent neural-network training seeds. `analyze_v9_training_fit.py` is an optional fit-diagnostic stage after saved models exist.

## 6. KBS reproduction without retraining

```bash
python scripts/run_kbs_external.py --data /path/to/Dhaliwal_et_al_2024_JEQ_Data.xlsx
```

The portable wrapper reuses the unmodified external estimator, data adapter, frozen-parameter aggregation and statistics. It uses the released seven-fold covariance/noise parameters, four counted supports per plot-year, and the selected-support mean in place of the unavailable HGB prior. The same frozen parameters are applied to all plots; they are not fitted on KBS. Full-network and post hoc reduced-network comparisons are written separately.

The archived `external_validation_20261021.py` main routine additionally expects an EFELE dataset in the original sibling-project layout. That historical two-dataset main routine is preserved for traceability; the portable KBS wrapper avoids requiring that unrelated input for the experiment reported in this manuscript. The wrapper does not reclassify the post hoc subset comparison as pre-specified.

## 7. Treatment contrasts, visit cost and timing of measurements in other plots

```bash
python scripts/analyze_treatment_contrasts_20261126.py
python scripts/analyze_same_day_information_20261225.py
```

The first script compares reconstructed and reference budget differences between treatments (Table S12) and expresses the cost of each schedule relative to synchronized sampling (Table S8c). It reads `all_runs.parquet` and `sampling_costs.csv` of the matched task and `results/v6_output_scope_20261017/all_runs.parquet`. The second script classes each withheld measurement by the time to the nearest measurement in another unit (Table S13) and reads `data.parquet`, `contexts.parquet` and the `outer_*/query_predictions.parquet` files of the matched task. Neither script fits a model or changes a prediction. Both analyses were added after the main comparison.

## Verification scope

The release was checked by parsing every Python source, executing the synthetic information-use example and recomputing the KBS comparisons against the saved results. A complete GRACEnet or deep-model retraining was not repeated for this release. Numerical reproducibility of a fresh full fit also depends on the recorded library versions, CPU threading and input files. This document describes the dependencies and run order, rather than promising a one-command complete reproduction.
