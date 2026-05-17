# LiverProject — Modular Framework

A pipeline for predicting reported liver conditions from NHANES survey, lab,
and elastography data. The framework merges the 2020 and 2024 NHANES cycles
into a single dataset, then runs configurable preprocessing → resampling →
feature-selection → model training/tuning, optionally across every disease ×
model combination.

## Repository layout

```
.
├── config.py              # Single source of truth: paths, columns, model + sampler grids, flags
├── data_loader.py         # Loads NHANES .xpt modules, harmonizes 2020↔2024, builds processed CSV
├── main.py                # Trains one model on the configured target; writes result_table.csv
├── quick_showcase.py      # Runs every disease × model, renders per-run and summary figures
├── figs_all_diseases.py   # Cross-disease descriptive figures (prevalence, SMD heatmap, etc.)
├── estimate_cost.py       # Prints a rough fit-count estimate for the current config
│
├── data/
│   ├── raw/{2020,2024}/   # NHANES .xpt files per cycle
│   └── processed/         # nhanes_master.csv built by data_loader.py
│
├── notebooks/             # feature_selection.ipynb, test_prep.ipynb (exploration)
│
├── main_runs/             # output of main.py (model.pkl, result_table.csv)
├── per_disease_runs/      # output of quick_showcase.py (run_<timestamp>/ + latest symlink)
├── extra_figures/         # output of figs_all_diseases.py
├── test_folder/           # scratch model.pkl
├── output.csv             # legacy/extra output
│
├── Unused/                # leaderboard.py, SLURM job script, archived runs
└── README.md
```

## Data

- Source: NHANES public release files (`.xpt`) for cycles 2020 and 2024.
- `data_loader.py` defines per-module column lists (`COLUMNS_2020`, `COLUMNS_2024`),
  a `rename_2020_to_2024` map that harmonizes column names across cycles, and
  `preprocess_liver` which derives the binary `target` from `MCQ170L`/`MCQ160L`,
  flags each liver-condition subtype (`MCQ510A..F`), averages day‑1/day‑2
  nutrition into single columns, and adds an `AGP_missing` indicator.
- `build_master()` (or running `python data_loader.py` directly) produces
  `data/processed/nhanes_master.csv`. The raw paths in `DATA_2020` and
  `DATA_2024` at the top of the file may need adjusting for your environment.

## Configuration (`config.py`)

`config.py` controls every knob the rest of the pipeline reads at import time.
Key sections:

| Section | What it controls |
| --- | --- |
| `data_dir`, `output_dir` | Input CSV path and where artifacts are written |
| `target`, `select_columns`, `exclude_columns` | Label column and feature filtering |
| `NUMERICAL_COLUMNS`, `CATEGORICAL_COLUMNS` | Type assignments used by the `ColumnTransformer` |
| `enable_imputation`, `imputation_strategy`, `enable_scaling`, `scaler_type`, `enable_encoding`, `d_encoding_type`, `enable_polynomial` | Preprocessing toggles |
| `pipeline_type`, `sampling`, `hybrid_*_ratio`, `sampler_params` | Class-imbalance handling (sklearn vs imbalanced-learn, choice of sampler) |
| `feature_method`, `k_best_k`, `pca_components`, `rfe_n_features`, `percentile`, `enable_feature_tuning`, `kbest_grid`, `percentile_grid` | Feature-selection step + grid for tuning |
| `model`, `model_type`, `param_grids`, `default_params` | Estimator choice and its hyperparameter grid |
| `search_type`, `random_search_n_iter`, `cv_folds`, `random_state`, `refit`, `n_jobs` | Tuning / cross-validation behaviour |
| `enable_threshold_tuning`, `threshold_scoring`, `threshold_grid` | Post‑hoc decision-threshold tuning (`TunedThresholdClassifierCV`) |
| `use_sample_weight`, `positive_weight_factor`, `class_weight` | Sample- and class-weight knobs |
| `regression_metrics`, `classification_metrics`, `scoring_*` | What gets measured / which scorer drives the search |
| `save_model`, `model_file`, `plot_results` | Output flags |

Models supported (set via `model = ...`):

- Classification: `logistic_regression`, `svm`, `knn`, `random_forest`,
  `gradient_boosting`, `xgboost`, `naive_bayes`, `hist_gradient_boosting_classifier`
- Regression: `linear_regression`, `ridge`, `lasso`, `random_forest_regressor`,
  `gradient_boosting_regressor`, `xgboost_regressor`, `hist_gradient_boosting_regressor`

Samplers supported when `pipeline_type = "imbalanced_learn"`:
`smote`, `adasyn`, `random_over`, `random_under`, `smote_tomek`, `smote_enn`,
`borderline_smote`, `hybrid_under_smote`.

## Usage

### 1. Build the processed dataset

```
python data_loader.py
```

Reads the raw `.xpt` files from `DATA_2020` and `DATA_2024`, merges and
preprocesses them, and writes `data/processed/nhanes_master.csv`.

### 2. Train a single model

Edit `config.py` (target, model, sampler, etc.), then:

```
python main.py
```

`main.py`:

1. Loads the processed CSV.
2. Drops `exclude_columns`, optionally narrows to `select_columns`.
3. Builds a `ColumnTransformer` for numeric (`SimpleImputer` + scaler) and
   categorical (`SimpleImputer` + one‑hot / ordinal) columns.
4. Adds a sampler step if `sampling` is set.
5. Adds an optional feature-selection step (`SelectKBest`, `PCA`, `RFE`, or
   `SelectPercentile`).
6. Wraps the estimator in `TunedThresholdClassifierCV` if
   `enable_threshold_tuning` is true.
7. Runs `GridSearchCV` or `RandomizedSearchCV` (or just fits with defaults).
8. Cross-validates the final pipeline, prints a summary, and appends a row
   to `<output_dir>/result_table.csv` (and optionally pickles the fitted
   pipeline as `model.pkl`).

Also prints a `DummyClassifier` majority-class baseline for context.

### 3. Sweep diseases × models

```
python quick_showcase.py                                # default models: xgboost, logistic_regression, random_forest
python quick_showcase.py --models xgboost svm           # custom model list
python quick_showcase.py --only MCQ510A MCQ510C         # subset of disease targets
python quick_showcase.py --repeats 3                    # repeat the full sweep N times
```

For each (disease, model) it creates an isolated experiment folder
`per_disease_runs/run_<timestamp>/exp_<disease>__<model>/` containing a
patched `config.py`, a copy of `main.py`, captured stdout/stderr, and the
trained model + result table. Per-run figures (confusion matrix, ROC, PR,
calibration, score histogram, F1-vs-threshold sweep, top-feature importances,
hexbin pair plots) and run-level summary figures (`bar_f1_by_disease_by_model`,
`bar_metrics_best_model_per_disease`, `heatmap_labs_spearman`) are written to
`per_disease_runs/run_<timestamp>/figures/`. A `latest` symlink points at the
most recent run.

### 4. Cross-disease descriptive figures

```
python figs_all_diseases.py                    # writes to ./extra_figures
python figs_all_diseases.py --out my_figures
```

Generates:

- `elastography_by_condition.png` — LUXSMED (kPa) by reported liver condition
- `prevalence_by_condition.png` — counts and % per condition
- `heatmap_labs_SMD_by_condition.png` — standardized mean differences of labs (positives vs negatives) per condition
- `labs_by_condition_boxpanels.png` — multi-panel boxplots for key labs

### 5. Estimate the size of a tuning run

```
python estimate_cost.py
```

Prints a rough upper bound on the number of model fits implied by the current
`config.py` (search points × sampler grid × feature grid × CV × threshold tuner).

## Unused / archived

`Unused/` contains code that isn't part of the main pipeline anymore but is
kept for reference:

- `leaderboard.py` — earlier sweep harness that generates a grid of
  (model × sampler × feature-method × threshold × sample-weight) trials,
  runs each in an isolated config, and aggregates to
  `leaderboard_runs/leaderboard.csv` / `.jsonl`.
- `job_acl.sh` — SLURM batch script for running `main.py` (or `leaderboard.py`)
  on the CBICA cluster. The header comment inside the script documents how to
  switch scripts, request GPUs, and inspect logs.
- `leaderboard_runs/`, `per_disease_results.csv`, `results_fig_error.txt` —
  archived outputs from earlier runs.

## Dependencies

Python ≥ 3.10 with: `numpy`, `pandas`, `scikit-learn` (with
`TunedThresholdClassifierCV`, i.e. recent enough), `imbalanced-learn`,
`xgboost`, `matplotlib`, `joblib`. Notebooks additionally use Jupyter.
