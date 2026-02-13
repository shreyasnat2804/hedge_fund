# Performance Improvements: Ensemble, Time Weights, Regime Handling

## Context

Current best: LightGBM per-code scores 0.11 val / 18% leaderboard. Three improvements identified:
1. **Ensemble** LightGBM + XGBoost + CatBoost (different inductive biases, errors partially decorrelated)
2. **Time-weighted samples** missing from `run_pipeline_per_code` (streaming pipeline has them, per-code doesn't)
3. **4 codes score 0.0000** (660DZME0, EP12UF2K, MRV5UON2, W4S29LF4) due to regime shift — tune period has 1.5-2.7x lower volatility than train, so model predictions are worse than predicting zero

All changes must be **flag-togglable** so they can be independently enabled/disabled.

## Files to modify

- `competition_src/pipeline.py` — time weights, ensemble logic, regime handling
- `driver.ipynb` — config flags
- `local.ipynb` — config flags (debug defaults)
- `CLAUDE.md` — add codebase structure section

---

## Changes

### 1. Add time-weighted samples to `run_pipeline_per_code` (~line 718-720)

Currently `w_train = df_train["weight"]` uses raw competition weights. The streaming pipeline multiplies by `1 + 2*time_factor` to upweight recent data. Add the same to per-code.

In `run_pipeline_per_code`, after building `w_train` (~line 720), add:

```python
# Time-weighted samples (upweight recent data)
if getattr(args, "time_weight", True):
    min_ts = df_train["ts_index"].min()
    max_ts = df_train["ts_index"].max()
    diff = max_ts - min_ts
    if diff > 0:
        time_factor = (df_train["ts_index"] - min_ts) / diff
        w_train = w_train * (1.0 + 2.0 * time_factor)
```

Same for `w_tt` (train+tune combined, ~line 766):
```python
if getattr(args, "time_weight", True):
    ts_tt = pd.concat([df_train["ts_index"], df_tune["ts_index"]], ignore_index=True)
    min_ts = ts_tt.min(); max_ts = ts_tt.max(); diff = max_ts - min_ts
    if diff > 0:
        time_factor = (ts_tt - min_ts) / diff
        w_tt = w_tt * (1.0 + 2.0 * time_factor)
```

And for the final retrain on ALL data (~line 821):
```python
if getattr(args, "time_weight", True):
    min_ts = df_all["ts_index"].min(); max_ts = df_all["ts_index"].max()
    diff = max_ts - min_ts
    if diff > 0:
        time_factor = (df_all["ts_index"] - min_ts) / diff
        w_all = df_all["weight"] * (1.0 + 2.0 * time_factor)
    else:
        w_all = df_all["weight"]
else:
    w_all = df_all["weight"]
```

**Flag:** `args.time_weight` (default True). Set False to disable.

---

### 2. Ensemble: run multiple models per-code and average predictions

Currently per-code runs each requested model independently and writes separate submission.csv files. Add a post-processing step that averages predictions from all models into an ensemble submission.

#### 2a. Ensemble validation scoring (inside per-code val loop, ~line 789)

After scoring individual models, accumulate ensemble predictions:

```python
if getattr(args, "ensemble", True) and len(requested) > 1:
    code_preds = {}
    for model_name, (model, _) in code_models.items():
        try:
            code_preds[model_name] = model.predict(X_val)
        except Exception:
            code_preds[model_name] = np.zeros(len(df_val))

    if len(code_preds) >= 2:
        ens_pred = np.mean(list(code_preds.values()), axis=0)
        diff_sq = (y_val - ens_pred) ** 2
        if "Ensemble" not in val_stats:
            val_stats["Ensemble"] = {"num": 0.0, "den": 0.0}
        val_stats["Ensemble"]["num"] += np.sum(w_val * diff_sq)
        val_stats["Ensemble"]["den"] += np.sum(w_val * (y_val ** 2))
```

#### 2b. Ensemble submission merging (after per-code loop, ~line 875)

```python
if getattr(args, "ensemble", True) and len(requested) > 1:
    print("\nBuilding ensemble (simple average)...")
    ensemble_parts = []
    for name in requested:
        if partial_submissions[name]:
            sub = pd.concat(partial_submissions[name], ignore_index=True)
            sub = sub.rename(columns={"prediction": f"pred_{name}"})
            ensemble_parts.append(sub)

    if len(ensemble_parts) >= 2:
        merged = ensemble_parts[0]
        for part in ensemble_parts[1:]:
            merged = merged.merge(part, on="id", how="outer")

        pred_cols = [c for c in merged.columns if c.startswith("pred_")]
        merged["prediction"] = merged[pred_cols].mean(axis=1)

        ensemble_dir = root / "models" / "Ensemble"
        ensemble_dir.mkdir(parents=True, exist_ok=True)
        merged[["id", "prediction"]].to_csv(ensemble_dir / "submission.csv", index=False)

        try:
            verify_submission_df(merged[["id", "prediction"]], EXPECTED_SUBMISSION_ROWS)
            print(f"  Ensemble: OK ({len(merged)} rows)")
        except ValueError as e:
            print(f"  Ensemble: WARN — {e}")
```

**Flag:** `args.ensemble` (default True). Set False to disable. Requires `len(requested) > 1`.

---

### 3. Handle zero-score codes (regime shift detection)

The 4 zero-score codes fail because the tune period (ts 2700-3060) has much lower volatility than train. The model overpredicts variance → worse than predicting zero.

**Approach:** After tuning, if best_tune_score == 0, compute `regime_scale = tune_std / train_std`. If < 0.8, scale predictions down by that factor. Only activates for codes where the model already fails completely.

#### 3a. Detect regime shift (after tuning loop, ~line 760)

```python
regime_scale = None
if has_tune and best_tune_score == 0.0 and getattr(args, "regime_adjust", True):
    train_std = y_train.std()
    tune_std = y_tune.std()
    if train_std > 0 and tune_std > 0:
        regime_scale = float(tune_std / train_std)
        print(f"    Regime shift detected: train_std={train_std:.4f}, tune_std={tune_std:.4f}, scale={regime_scale:.4f}")
```

#### 3b. Apply scaling to predictions (val ~line 791, test ~line 837)

```python
preds = model.predict(X_val)
if regime_scale is not None and regime_scale < 0.8:
    preds = preds * regime_scale
```

**Flag:** `args.regime_adjust` (default True). Self-gating: only fires when tune_score == 0 AND regime_scale < 0.8.

---

### 4. Update driver.ipynb config

```python
CONFIG = {
    "DEBUG": False,
    "MODELS_TO_RUN": [
        "LightGBM",
        "XGBoost",
        "CatBoost",
    ],
    "GROUPING": "code",
    "RESULTS_DIR": "models",
}

args = Namespace(
    debug=CONFIG["DEBUG"],
    max_codes=None,
    max_rows=None,
    models=",".join(CONFIG["MODELS_TO_RUN"]),
    verbose=True,
    base_dir=".",
    log_file="logs/log.txt",
    grouping=CONFIG["GROUPING"],
    time_weight=True,      # upweight recent samples
    ensemble=True,          # average predictions across models
    regime_adjust=True,     # scale predictions for regime-shifted codes
)
```

---

## Verification

1. **Local smoke test** (`debug=True, max_codes=3`): all 3 models train, ensemble submission produced, no crashes
2. **Check ensemble val score** is reported alongside individual model scores
3. **Check time_weight** by comparing val scores with `time_weight=True` vs `False` on Colab
4. **Check regime handling** by looking for "Regime shift detected" log lines for the 4 known codes
5. **Toggle flags off** individually to verify each can be disabled without breaking the pipeline
