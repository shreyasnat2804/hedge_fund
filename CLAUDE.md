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

## File Tree

```
hedge/
├── driver.ipynb              # Primary entrypoint (Google Colab)
├── local.ipynb               # Local testing notebook (debug=True, max_codes=3)
├── competition_lib.py        # Re-export layer: flat namespace for notebooks
├── main.py                   # Re-exports key symbols from competition_lib
├── requirements.txt          # Core + optional deps
├── CLAUDE.md
├── PLAN.md                   # Current implementation plan
├── train.parquet             # ~776MB training data
├── test.parquet              # ~146MB test data
├── data/                     # Local debug sandbox (gitignored)
│   ├── train.parquet
│   ├── test.parquet
│   ├── models/
│   └── logs/
├── competition_src/
│   ├── __init__.py           # Package exports
│   ├── config.py             # Model lists, constants (EXPECTED_SUBMISSION_ROWS, VAL_TS_CUTOFF_FRAC, etc.)
│   ├── utils.py              # TeeStream, setup_output(), print_ram_usage()
│   ├── features.py           # preprocess_data(), load_code_data(), encode_categoricals(), limit_df()
│   ├── metrics.py            # weighted_rmse_score(), verify_submission_df()
│   ├── validation.py         # FeatureValidator (NaN/Inf scan, leakage detection)
│   ├── models.py             # build_models(), select_models(), build_voting_regressor()
│   └── pipeline.py           # run_pipeline(), run_pipeline_per_code(), run_pipeline_global()
├── models/                   # Output artifacts (Colab)
│   └── <ModelName>/
│       ├── meta.txt          # score + timestamp
│       ├── val.png           # validation scatter plot
│       └── submission.csv    # test predictions
└── logs/
    └── log.txt
```

## Architecture

### Three pipeline modes (`pipeline.py`)

1. **`run_pipeline()`** — Legacy streaming pipeline. Streams train.parquet in chunks, SGD models via partial_fit, tree models on sliding window reservoir. Used by old driver configs.

2. **`run_pipeline_per_code()`** — Per-code pipeline (current best: 18% leaderboard). Trains independent models per code (23 groups). For each code: load all data → 3-way temporal split (train < 2700, tune 2700-3060, val >= 3060) → HP tune on tune set → retrain on train+tune → score on val → retrain on ALL → predict test. Key functions: `_preprocess_simple()`, `_get_model_class()`, `_TUNE_CONFIGS` dict (5 configs per model), `_score_fn()`.

3. **`run_pipeline_global()`** — Global pipeline with HP tuning. Same 3-way split but trains one model on all codes together. Processes one model at a time to manage memory.

### Module layout (`competition_src/`)

- **config.py** — `LITE_MODELS`, `HEAVY_MODELS`, `SGD_MODELS`, `TREE_MODELS` lists; `EXPECTED_SUBMISSION_ROWS=1447107`; `VAL_TS_CUTOFF_FRAC=0.85`; `RESERVOIR_SIZE=500000`; `CONTEXT_BUFFER_ROWS=15`; `SERIES_KEY=["code","sub_code","horizon"]`.
- **utils.py** — `TeeStream` for dual stdout/log-file output, `setup_output()`, `print_ram_usage()`.
- **features.py** — `preprocess_data()`: Welford's incremental z-score scaling, forward-only interpolation per series group, drops `feature_ce`/`feature_cf`, frequency-encodes categoricals. No lag features (removed — they derived from y_target, causing train/test mismatch). `load_code_data()`: PyArrow filtered read for per-code pipeline. `limit_df()`: debug subsetting.
- **metrics.py** — `weighted_rmse_score()`, `verify_submission_df()`, `WeightedMSELoss` (torch).
- **validation.py** — `FeatureValidator`: NaN/Inf scan, temporal leakage detection, feature correlation checks.
- **models.py** — `build_models()` instantiates regressors (Ridge-SGD, HistGradientBoosting, XGBoost, LightGBM, CatBoost with optional imports). `select_models()` filters by `--models` arg. `build_voting_regressor()` for ensemble.

### Backward compatibility layer

`competition_lib.py` re-exports everything from `competition_src` as a flat namespace. Notebooks should `import competition_lib as lib`.

### Data flow (per-code pipeline)

For each of 23 codes: `load_code_data()` (PyArrow filtered read) → `_preprocess_simple()` (downcast float64→float32, drop ce/cf, freq encode, fillna, clip) → temporal split → HP tune on tune set (5 configs) → train best config on train+tune → validate → retrain on ALL code data → predict test. Score: `sqrt(max(0, 1 - sum(w*(y-pred)²)/sum(w*y²)))`.

### Key data facts

- 23 codes, 4 horizons (1, 3, 10, 25), ~5.3M total train rows
- ts_index range: 1-3601 (train), 3602-4376 (test)
- Temporal splits: train < 2700 (75%), tune 2700-3060 (10%), val >= 3060 (15%)
- 84 feature columns after dropping feature_ce/cf
- 4 encoded features: horizon_ord, sub_code_freq, sub_category_freq, code_freq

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

## Autonomous Mode Guardrails

This repo is configured for dangerously permissive (no-confirm) Claude Code usage. These guardrails are **mandatory** — follow them even when running autonomously.

### Destructive Command Blocklist

NEVER run any of the following, regardless of context:
- `rm -rf /`, `rm -rf ~`, `rm -rf .` or any recursive delete outside `data/` or `models/`
- `git clean -fdx` (wipes untracked files including data)
- `git reset --hard` on main (use on feature branches only)
- `git push --force` to main/master
- Any `DROP TABLE`, `DROP DATABASE`, or equivalent
- `kill -9` on PIDs you didn't spawn
- `chmod -R 777` or any recursive permission change outside this repo
- Anything that writes to `/`, `/usr`, `/etc`, `/home` outside this project

Safe deletes (OK without asking): `data/models/*`, `data/logs/*`, `catboost_info/`, `__pycache__/`, `.pyc` files.

### Git Workflow (Branch-Test-Push-Merge)

When making changes autonomously, follow this full workflow in one shot:

1. **Branch**: Create or switch to a feature branch off main: `git checkout -b <descriptive-name>`
   - Never commit directly to main. Always branch first.
   - Use short descriptive names: `feat/vol-match`, `fix/nan-scores`, `refactor/pipeline`
2. **Implement**: Make the code changes.
3. **Smoke test**: Run a local debug test to verify no crashes:
   ```bash
   cd /Users/shreyasnatarajan/Desktop/Personal_projects/hedge
   python -c "
   from argparse import Namespace
   import competition_lib as lib
   args = Namespace(debug=True, max_codes=2, max_rows=None,
                    models='HistGradientBoosting', verbose=False,
                    base_dir='data', log_file='logs/log.txt',
                    grouping='code', time_weight=True, ensemble=False,
                    regime_adjust=False, volatility_match=False)
   lib.run_pipeline_per_code(args)
   print('SMOKE TEST PASSED')
   "
   ```
   If the smoke test fails, fix the issue before committing. Do NOT commit broken code.
4. **Commit**: Stage specific files (never `git add -A`), commit with descriptive message.
5. **Push**: `git push -u origin <branch-name>`
6. **Merge to main** (only if smoke test passed):
   ```bash
   git checkout main && git merge --no-ff <branch-name> && git push origin main
   ```
   If merge conflicts arise, resolve them and re-run the smoke test before pushing.
7. **Report**: List all changed files at the end (for manual Google Drive sync).

### Data Protection

- NEVER modify, delete, or overwrite `train.parquet` or `test.parquet` (root or `data/`)
- NEVER modify the scoring metric implementation in `metrics.py` (`weighted_rmse_score`, `_score_fn`)
- NEVER commit `.parquet` files, `.env`, credentials, or files > 10MB to git
- The `data/` directory is the local sandbox — safe to write models/logs there freely

### Code Safety

- Always read a file before editing it
- Never change function signatures in `competition_lib.py` or `competition_src/__init__.py` without updating all callers
- When adding new modules to `competition_src/`, add the import to `__init__.py`
- Prefer editing existing files over creating new ones
- Run the smoke test after any change to `pipeline.py`, `features.py`, `models.py`, or `metrics.py`

### Resource Safety

- Never run full (non-debug) pipeline locally — it will OOM or take hours. Full runs are Colab-only.
- Always use `debug=True, max_codes=2-3` for local testing
- Kill any process you spawn that runs longer than 5 minutes locally

## Instructions
- Always list the changed files after you are done. I need to update these manually on Google Drive and I need to know what files to change
- Prefer modifying files directly over pasting full blocks in chat to manage token usage
- After making modifications, always add, commit with a descriptive message, and push to the GitHub repo
