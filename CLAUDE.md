# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Quantitative finance / hedge fund competition project. The goal is to predict financial time-series targets (`y_target`) for multiple securities identified by `code`, using weighted RMSE as the evaluation metric. Data lives in `train.parquet` (~776MB) and `test.parquet` (~146MB) at the project root.

## Running the Pipeline

The primary entrypoint is `driver.ipynb`, designed to run on Google Colab with Google Drive mounting. It imports `competition_lib` and calls `run_pipeline()` with an `argparse.Namespace` config object.

```python
from argparse import Namespace
import competition_lib as lib

args = Namespace(
    debug=False,
    max_codes=None,
    max_rows=None,
    models="Ridge,RandomForest,XGBoost,LightGBM,CatBoost",
    verbose=True,
    base_dir=".",
    rows_per_chunk=500_000,
    chunks_per_run=None,
    log_file="logs/log.txt",
)
lib.run_pipeline(args)
```

Key CLI-style args: `--debug` (tiny slice, 20 codes / 200k rows), `--models` (comma-separated), `--rows-per-chunk`, `--chunks-per-run` (stop early).

## Architecture

### Module layout (`competition_src/`)

- **config.py** — `LITE_MODELS` (sklearn-based) and `HEAVY_MODELS` (XGBoost/LightGBM/CatBoost/ARIMA/Chronos) lists; `EXPECTED_SUBMISSION_ROWS` constant.
- **utils.py** — `TeeStream` for dual stdout/log-file output, `parse_args()`, `print_ram_usage()`.
- **features.py** — `preprocess_data()`: StandardScaler fitting, feature interpolation per `code`, lag features (`y_lag_1/2/3`), rolling stats (`rolling_mean_7`, `rolling_std_7`), drops `feature_ce`/`feature_cf`. Uses a `context_buffer` (last 15 rows per code) to maintain continuity across streaming chunks. `limit_df()` for debug subsetting.
- **metrics.py** — `weighted_rmse_score()`, `verify_submission_df()`, `WeightedMSELoss` (torch, with CPU fallback stub).
- **validation.py** — `FeatureValidator`: NaN/Inf scan, lag consistency checks, temporal leakage detection, feature correlation checks, inference stress testing.
- **models.py** — `build_models()` instantiates all regressors; `select_models()` filters by `--models` arg (defaults to `LITE_MODELS`). Custom wrappers: `TabPFNRegressor` (subsamples 5k most-recent rows), `ChronosRegressor` (Autogluon TimeSeriesPredictor with per-code history buffer). Optional imports with graceful fallbacks for xgboost, lightgbm, catboost, tabpfn, autogluon.
- **pipeline.py** — `run_pipeline()` orchestrates everything in 5 phases:
  1. **Initialize** — build and select models
  2. **Incremental Training** — stream `train.parquet` in chunks; incremental fit for XGBoost/LightGBM/CatBoost/SGDRegressor, Chronos history updates; 80/20 temporal split per code per chunk for validation
  3. **Static Training** — fit remaining models (LinearRegression, Ridge, etc.) on the last row group only
  4. **Results** — compute cumulative weighted RMSE scores, save `meta.txt` and `val.png` per model under `models/<ModelName>/`
  5. **Inference** — stream `test.parquet`, write `submission.csv` per model

### Backward compatibility layer

`competition_lib.py` re-exports everything from `competition_src` as a flat namespace. `main.py` re-exports key symbols from `competition_lib`. Notebooks should `import competition_lib as lib`.

### Data flow

Training data is streamed via PyArrow `iter_batches` to control memory. Each chunk flows through: `limit_df` → `preprocess_data` (with scaler and context_buffer carried forward) → train/val split → model fitting. The `context_buffer` (15 trailing rows per code) bridges chunks for correct lag/rolling features. Time-weighted sample weights (`1 + 2*(normalized_ts)`) upweight recent observations.

## Environment

- Python 3.11 (local venvs at `.venv/` and `venv/`)
- Also runs on Google Colab (Python 3.12)
- Core deps: numpy, pandas, pyarrow, scikit-learn, tqdm, psutil, matplotlib
- Optional heavy deps: xgboost, lightgbm, catboost, tabpfn, autogluon.timeseries, torch
- No `requirements.txt` exists; install manually or via `%pip` in Colab
- Hard constraint: the only 2 things that cannot be changed are the scoring metrics for the models and the data.

## Output Artifacts

- `logs/log.txt` — full pipeline log
- `models/<ModelName>/meta.txt` — validation score
- `models/<ModelName>/val.png` — scatter plot (ground truth vs predictions by ts_index)
- `models/<ModelName>/submission.csv` — test predictions (`id,prediction`)
- `AutogluonModels/` — Chronos model artifacts
- `catboost_info/` — CatBoost training artifacts

## Local Testing

Local data lives in `data/` (copied from `~/Desktop/Personal_projects/Hedge_fund/`). Full model runs are slow — **only run on Colab**. Local testing is for **code correctness**, not model quality.

- Always use `debug=True, max_codes=3` and `base_dir="data"` for local runs.
- Use fast/trivial models for smoke tests (e.g. `Ridge-SGD`, `HistGradientBoosting` with tiny `max_iter`, or a simple Gaussian sampler matching train mean/variance). Don't wait for LightGBM/XGBoost/CatBoost locally.
- All test artifacts go under `data/models/`, `data/logs/` — the `data/` directory is the debug sandbox.
- Checks to verify: no crashes, non-zero scores, no NaNs, no duplicate IDs, predictions not all-zero/constant.

## Instructions
- Always list the changed files after you are done. I need to updated these manually on Google Drive and I need to know what files to change
- Always provide code updates by modifying the relevant files in the /memory or /skills directories instead of pasting full blocks in the chat message to manage token usage
- After making modifications, always add, commit with a descriptive message, and push to the GitHub repo
