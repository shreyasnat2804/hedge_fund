# Per-Code Model Pipeline — Implementation Plan

## Motivation

The current pipeline trains a single global model on all 5.3M rows across 23 codes. This fails because:

1. **Target scale varies wildly by code**: std ranges from 0.001 (83EG83KQ) to 142.6 (W4S29LF4). A global model averages toward 0 — the safe bet when scales differ by 5 orders of magnitude.
2. **Weight scale varies by code**: weights range from ~0.01 (QAQDDTPJ) to ~520M (83EG83KQ). Global training is dominated by high-weight codes; low-weight codes get ignored.
3. **Feature distributions differ by code**: each code represents a different security/instrument with its own statistical regime.

**Solution**: Train independent models per `code` (23 models). Each model sees only its own code's data, learns its own scale, and specializes in its own feature relationships.

**Extension**: Optionally train per `(code, horizon)` (92 models) since horizon also changes target scale (std 11.7 at h=1 → 52.8 at h=25).

---

## Data Reference

| Dimension | Count | Notes |
|---|---|---|
| Codes | 23 | Min 74K rows, max 565K rows per code |
| Horizons | 4 | 1, 3, 10, 25 |
| (code, horizon) | 92 | Min 16K rows, median 55K rows |
| Train ts_index | 1–3601 | Val cutoff at 3061 (85%) |
| Test ts_index | 3602–4376 | Zero overlap with train |
| Features | 84 | After dropping feature_ce, feature_cf |
| Target | y_target | Heteroscedastic, heavy-tailed (kurtosis=290) |

---

## Memory Budget (12.7 GB Colab Free Tier)

The per-code approach is actually **more** memory-efficient than the global pipeline because we only hold one code's data at a time.

| Component | Global Pipeline | Per-Code Pipeline |
|---|---|---|
| Active data in memory | 500K reservoir = ~180MB | Largest code (565K) = ~200MB |
| Model objects | 1 set of 5 models | 1 set of 5 models (reused) |
| Context buffer | ~2,784 groups x 50 rows = ~50MB | ~100 groups x 50 rows = ~2MB |
| Scaler state | 1 global | 1 per code (tiny, dict of arrays) |
| Peak estimate | ~1.1 GB | **~0.8 GB** |

**Strategy**: Process one code at a time. Load only that code's data from parquet (column + row filtering via PyArrow), train all models, predict, write results, free memory, next code. Peak RAM never exceeds ~1GB.

---

## Architecture: How It Integrates with `competition_src`

The key insight: we don't need to rewrite the existing modules. We add a **new pipeline function** that wraps the existing building blocks in a per-code loop.

### What stays unchanged
- `config.py` — model lists, constants (add one new constant: `GROUPING_KEY`)
- `features.py` — `preprocess_data()`, `downcast_floats()`, `encode_categoricals()`, `_incremental_scale()`, `_build_lag_features()` all work as-is on filtered data
- `models.py` — `build_models()`, `select_models()`, `build_voting_regressor()` all work as-is
- `metrics.py` — `weighted_rmse_score()`, `verify_submission_df()` unchanged
- `utils.py` — `setup_output()`, `print_ram_usage()` unchanged
- `competition_lib.py` — re-export layer, just needs to pick up new exports

### What changes
- `config.py` — add `GROUPING_KEY = "code"` constant and `PER_CODE_MODELS` list
- `pipeline.py` — add `run_pipeline_per_code()` function alongside existing `run_pipeline()`
- `__init__.py` — export new function
- `driver.ipynb` — call new entry point

### New args
- `--grouping` flag: `"code"` (23 models) or `"code_horizon"` (92 models). Default: `"code"`.

---

## Implementation Phases

### Phase 1: Config & Data Loading Infrastructure

**Goal**: Add config constants and a helper to efficiently load one code's data from parquet without loading the full file.

**Files**: `competition_src/config.py`, `competition_src/features.py`

#### 1A. Config additions (`config.py`)

```python
# New constants
GROUPING_KEY = "code"                    # or "code_horizon" for 92-model variant
PER_CODE_MODELS = ["LightGBM"]          # default model set for per-code runs
PER_CODE_RESERVOIR_SIZE = 300_000        # per-code reservoir (most codes < 300K total)
```

#### 1B. Parquet filtered reader (`features.py`)

Add a function to read only rows for a specific code from parquet using PyArrow predicate pushdown. This avoids loading the full 776MB file.

```python
def load_code_data(
    parquet_path: Path,
    code: str,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load only rows matching a specific code from a parquet file.

    Uses PyArrow row-group filtering + predicate pushdown to avoid
    loading the full dataset into memory.

    Args:
        parquet_path: Path to the parquet file.
        code: The code value to filter on.
        columns: Optional list of columns to read. None = all columns.

    Returns:
        DataFrame containing only rows where code == the specified value.
    """
```

This is the memory-critical function. PyArrow's `filters` parameter in `read_table` or `ParquetDataset` pushes the predicate down to the file reader, so rows for other codes are never materialized in RAM.

**Verification**: Load one code, confirm row count matches the known counts (e.g., OSJL3A7Y should have 564,790 rows for train).

---

### Phase 2: Per-Code Pipeline Function

**Goal**: Implement the main `run_pipeline_per_code()` function in `pipeline.py`.

**Files**: `competition_src/pipeline.py`

This is the core change. The function:

1. Discovers all unique codes in train.parquet (metadata-only read, ~0 RAM)
2. Loops over each code
3. For each code: loads data, preprocesses, trains models, validates, predicts test, writes partial submission
4. After all codes: merges partial submissions into final `submission.csv`

#### Pseudocode

```python
def run_pipeline_per_code(args: argparse.Namespace) -> None:
    """Train independent models per code and merge predictions.

    For each code:
        1. Load train rows for this code (PyArrow filtered read)
        2. Preprocess (features, scaling, lags — all scoped to this code)
        3. Temporal split: ts_index < cutoff → train, >= cutoff → val
        4. Fit models on train split (no streaming needed — data fits in memory)
        5. Score on val split
        6. Load test rows for this code
        7. Predict and write partial submission

    After all codes:
        8. Concatenate partial submissions → final submission.csv
        9. Verify row count = EXPECTED_SUBMISSION_ROWS

    Memory management:
        - Only one code's data is in memory at a time
        - del + gc.collect() between codes
        - Peak RAM: ~200MB (largest code) + ~500MB (model) = ~700MB
    """
```

#### Detailed flow per code

```
For code_i in codes:
    ┌─────────────────────────────────────────────────────┐
    │ 1. LOAD: load_code_data(train_parquet, code_i)      │
    │    → df_code (~74K–565K rows x 94 cols)             │
    │    → ~40–200MB RAM                                   │
    │                                                      │
    │ 2. PREPROCESS: preprocess_data(df_code, is_train=T)  │
    │    → downcast, drop ce/cf, encode cats, interpolate, │
    │      scale, build lags                               │
    │    → Scaler state is PER-CODE (not global)           │
    │    → No streaming needed — full code fits in memory  │
    │    → No context_buffer needed — no chunk boundaries  │
    │                                                      │
    │ 3. SPLIT: temporal split at ts_cutoff                │
    │    → train_df = df_code[ts_index < cutoff]           │
    │    → val_df = df_code[ts_index >= cutoff]            │
    │                                                      │
    │ 4. TRAIN: fit all selected models on train_df        │
    │    → build_models() → fresh models for each code     │
    │    → model.fit(X_train, y_train, sample_weight=w)    │
    │    → Time-weighted sample weights as before           │
    │    → No reservoir needed — train_df IS the data       │
    │                                                      │
    │ 5. VALIDATE: predict val_df, compute weighted RMSE   │
    │    → Per-code score + accumulate global numerator/    │
    │      denominator for overall score                   │
    │                                                      │
    │ 6. PREDICT: load_code_data(test_parquet, code_i)     │
    │    → preprocess with frozen scaler_state & freq_maps │
    │    → predict → write (id, prediction) rows to buffer │
    │                                                      │
    │ 7. CLEANUP: del df_code, train_df, val_df, models    │
    │    → gc.collect()                                    │
    └─────────────────────────────────────────────────────┘

After all codes:
    8. MERGE: concatenate all partial predictions
    9. VERIFY: verify_submission_df(merged, EXPECTED_SUBMISSION_ROWS)
   10. SAVE: write final submission.csv per model type
   11. REPORT: print per-code scores + overall score
```

#### Key design decisions

**Fresh models per code vs shared models**: Each code gets **fresh model instances** from `build_models()`. No cross-code weight sharing. This is the whole point — each model specializes.

**No streaming/chunking within a code**: The largest code has 565K rows. At ~94 cols x 4 bytes (float32) = ~200MB. This fits easily in 12.7GB. So we load the entire code's data at once, eliminating the need for streaming, reservoir sampling, context buffers, and incremental scalers. This dramatically simplifies the pipeline.

**Per-code scaler**: Each code gets its own `scaler_state` from `_incremental_scale()`. Called once (not incrementally) since all data is present. This means features are normalized relative to the code's own distribution — exactly what we want.

**Per-code freq_maps**: Frequency encoding is computed per-code. `sub_code_freq` reflects how common a sub_code is within this code, not globally.

**Validation accumulation**: Per-code weighted RMSE components (numerator, denominator) accumulate across codes into a single global score, matching the competition metric.

---

### Phase 3: Per-(Code, Horizon) Extension

**Goal**: Support `--grouping code_horizon` for 92 models instead of 23.

**Files**: `competition_src/pipeline.py`, `competition_src/features.py`

This is a lightweight extension of Phase 2. Instead of looping over codes, loop over `(code, horizon)` pairs. Everything else is identical.

#### Changes

1. `load_code_data()` gains an optional `horizon` filter parameter
2. `run_pipeline_per_code()` checks `args.grouping`:
   - `"code"` → loop over 23 codes (Phase 2 behavior)
   - `"code_horizon"` → loop over 92 (code, horizon) pairs
3. The inner logic is unchanged — each group gets fresh models, fresh scaler, fresh freq_maps

#### Feasibility

Smallest (code, horizon) group has ~16K rows. This is enough for LightGBM/XGBoost (they perform well at 10K+). Marginal for CatBoost. Too small for deep learning but we're not using that.

92 iterations × ~30s each = ~45 minutes total. Acceptable for Colab.

#### When to use which

| Grouping | Models | Best when... |
|---|---|---|
| `code` (23) | More data per model (~230K avg) | Signal is primarily per-code; horizon effect is captured by `horizon_ord` feature |
| `code_horizon` (92) | Less data per model (~58K avg) | Target distribution differs meaningfully by horizon within the same code |

**Recommendation**: Start with `code` (Phase 2). Run the pipeline once, examine per-code scores. If scores are consistently better at some horizons than others, try `code_horizon` (Phase 3).

---

### Phase 4: Driver, Exports & CLI Integration

**Goal**: Wire everything up so `driver.ipynb` and CLI can use the new pipeline.

**Files**: `competition_src/config.py`, `competition_src/__init__.py`, `competition_lib.py`, `driver.ipynb`, `competition_src/utils.py`

#### 4A. CLI args (`utils.py`)

Add `--grouping` argument to `parse_args()`:

```python
parser.add_argument(
    "--grouping",
    choices=["global", "code", "code_horizon"],
    default="code",
    help="Model grouping strategy. 'global'=single model, 'code'=per-code, 'code_horizon'=per-(code,horizon).",
)
```

#### 4B. Exports (`__init__.py`)

Ensure `run_pipeline_per_code` is exported from `competition_src.__init__` so `competition_lib.py` picks it up.

#### 4C. Driver notebook (`driver.ipynb`)

Update the args cell:

```python
args = Namespace(
    debug=False,
    max_codes=None,
    max_rows=None,
    models="LightGBM",           # start with single best model
    grouping="code",             # NEW: per-code models
    verbose=True,
    base_dir=project_path,
    rows_per_chunk=200_000,      # not used in per-code mode, kept for compat
    chunks_per_run=None,
    log_file="logs/log.txt",
)

# Use the new per-code pipeline
lib.run_pipeline_per_code(args)
```

#### 4D. Output structure

Per-code run output:

```
models/
  LightGBM/
    submission.csv          ← merged final submission (all codes)
    meta.txt                ← overall validation score
    val.png                 ← overall scatter plot
    per_code/
      OSJL3A7Y_meta.txt    ← per-code validation score
      W2MW3G2L_meta.txt
      ...
```

---

### Phase 5: Validation & Tuning

**Goal**: Verify correctness, compare against global pipeline, and tune.

#### 5A. Correctness checks

1. Run with `debug=True, max_codes=3` — verify no crashes, non-zero scores
2. Verify `submission.csv` has exactly 1,447,107 rows
3. Verify every test `id` appears exactly once
4. Verify no predictions are all-zero or all-constant
5. Verify RAM stays under 4GB during full run (monitor via `print_ram_usage()`)

#### 5B. Compare against global pipeline

Run both:
```python
# Global (existing)
args_global = Namespace(..., grouping="global")
lib.run_pipeline(args_global)

# Per-code (new)
args_per_code = Namespace(..., grouping="code")
lib.run_pipeline_per_code(args_per_code)
```

Compare overall weighted RMSE scores. Per-code should be meaningfully better.

#### 5C. Model selection

Start with just `LightGBM` for speed. It's the best single model for tabular data at this scale. Once validated, try:

1. `LightGBM` only (baseline, ~15 min)
2. `LightGBM,XGBoost` ensemble (VotingRegressor per code)
3. `LightGBM,HistGradientBoosting` (no extra deps)
4. Per-code-horizon with `LightGBM`

#### 5D. Hyperparameter considerations

Per-code models see less data, so regularize more aggressively:

```python
# Suggested per-code hyperparams (vs global)
LGBMRegressor(
    n_estimators=500,          # more trees OK with less data
    num_leaves=31,             # REDUCED from 63 (less overfitting)
    learning_rate=0.03,        # slower learning
    min_child_samples=50,      # INCREASED from default 20
    subsample=0.8,
    colsample_bytree=0.7,
    reg_alpha=0.5,             # INCREASED regularization
    reg_lambda=1.0,            # added L2
)
```

These can be set via config or args. Not in scope for the initial implementation — use current hyperparams first, tune later.

---

## Summary of File Changes

| Phase | Files Modified | Files Created | Description |
|---|---|---|---|
| 1 | `config.py`, `features.py` | — | Add constants, filtered parquet reader |
| 2 | `pipeline.py` | — | Add `run_pipeline_per_code()` |
| 3 | `pipeline.py`, `features.py` | — | Extend for `code_horizon` grouping |
| 4 | `utils.py`, `__init__.py`, `competition_lib.py`, `driver.ipynb` | — | Wire up CLI, exports, notebook |
| 5 | — | — | Testing & validation (no code changes) |

**Total**: 7 existing files modified, 0 new files created. The existing global pipeline (`run_pipeline()`) is preserved and still works — the per-code pipeline is additive.

---

## Risk Assessment

| Risk | Likelihood | Mitigation |
|---|---|---|
| Some codes have too few rows for good tree models | Low (min 74K) | 74K is plenty for LightGBM |
| Test sub_codes are mostly unseen (35/47 new) | High | Per-code helps: models learn code-level patterns, sub_code identity is just a freq feature |
| Per-code scaler means features aren't comparable across codes | N/A | Doesn't matter — models never see cross-code data |
| 23 sequential model fits take too long on Colab | Low | ~30s per code × 23 = ~11 min. Acceptable. |
| Memory spikes during large codes (565K rows) | Low | 565K × 90 cols × 4 bytes = ~200MB. Fine. |
| Predictions for different codes have incompatible scales | N/A | Each model predicts in its own code's native scale — exactly what we want |
