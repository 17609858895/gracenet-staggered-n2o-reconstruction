# Staggered observations and cross-unit N₂O reconstruction

Core analysis code and supplementary tables accompanying **Measuring field plots on different dates improves gap-filling of soil nitrous oxide fluxes when plots are analysed jointly**, by Chong Liu.

The scientific question is how a fixed number of observations per field plot (called unit in the code and tables) should be distributed across dates when a reconstruction model can share information among units. The code implements the matched synchronized/staggered comparison, shared and unit-specific Gaussian processes, no-borrowing controls, deep residual imputers, measured-window integration, and location-level evaluation. The Gaussian-process family is established methodology; the study evaluates its interaction with observation allocation.

## Supplementary tables

The manuscript companion workbook is available at [supplementary/Supplementary_Tables.xlsx](supplementary/Supplementary_Tables.xlsx?raw=true). It contains full-precision results for Tables S1–S13 and copies of main Tables 1 and 2 across 64 worksheets. See the [workbook index and checksum](supplementary/README.md).

## What is included

- Unmodified core scientific scripts, with their original filenames and source hashes.
- Scripts for the treatment contrasts and visit costs (Tables S8c and S12) and for the timing of measurements in other plots (Table S13), which read saved predictions only.
- Fourteen frozen Joint GP / Independent GP parameter files from seven location-held-out folds.
- Frozen experimental settings and the recorded training environment.
- A runnable synthetic example of conditional reconstruction and two information-use checks.
- A portable KBS external-test entry point that reuses the original functions and frozen parameters.

This repository provides core code and supplementary result tables. It does not redistribute raw observations, full prediction caches, manuscripts, figures, or local working history. Source data remain at the repositories below. Full end-to-end recomputation requires downloading the data and creating the intermediate artifacts in [REPRODUCE.md](REPRODUCE.md); the small example is an execution check, not a reproduction of the manuscript's accuracy estimates.

## Quick start

Use Python 3.12. Install the scientific dependencies, then run:

```bash
python -m pip install -r requirements.txt
python examples/conditional_reconstruction.py
```

The example uses synthetic signals only. It verifies that perturbing unselected labels leaves predictions unchanged and that the no-borrowing control does not use another unit's selected labels.

For an external-data reproduction with the released frozen covariance parameters:

```bash
python scripts/run_kbs_external.py --data /path/to/Dhaliwal_et_al_2024_JEQ_Data.xlsx
```

This recomputes the KBS full-network comparison and the post hoc one-replicate-per-system subsets. It performs no model training. Reproduction outputs are written under `results/kbs_reproduction/` and are excluded from version control. The reduced subsets change network size as well as management similarity; they cannot isolate the fraction of gain attributable to within-system replication.

## Data sources and interpretation

- USDA GRACEnet/NATRES, version 1: https://doi.org/10.15482/USDA.ADC/1235557
- KBS cropping-system data: https://doi.org/10.5061/dryad.9cnp5hqv1

The primary GRACEnet task uses ten selected observations per unit, twenty fixed allocations, seven outer location groups, and identical common queries across schedules. Observation counts are fixed; visits and field costs are not. Table S8c gives relative costs for assumed visit-to-measurement cost ratios of 1–20. Integration is over the measured-date window and does not establish full-year emission totals or daily unmeasured truth. KBS is one external field experiment followed over seventeen years.

See [REPRODUCE.md](REPRODUCE.md) for the workflow and input contracts, `config/` for settings, and `source_manifest.json` for copied-source hashes. No full retraining was performed when preparing this release.

The SAITS/BRITS adaptations retain the upstream attribution and MIT notice in `results/v9_deep_baselines_20261019/model_sources/SAITS_LICENSE`. Original research data and cited third-party software retain their respective terms.
