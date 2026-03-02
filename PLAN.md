# Feature Engineering, Model Pruning, Stacking Upgrade

## Context

Current best ensemble score: 0.131 (7-model ensemble). ExtraTrees/RandomForest/Ridge all scored 0.000 individually. XGBoost jumped to 0.130, CatBoost 0.098, HGB 0.115, LightGBM 0.111. Three changes to improve further.

## STATUS: ALL THREE CHANGES IMPLEMENTED
- Change 1: Row-level features added to `preprocessing.py` (plus temporal features)
- Change 2: `driver.ipynb` MODELS_TO_RUN updated to LightGBM/HGB/XGBoost/CatBoost
- Change 3: GradientBoosting stacking meta-learner in `pipeline.py`

---

## Change 1: Feature Engineering in `_preprocess_simple()`

**File:** `competition_src/pipeline.py`
**Location:** After the `fillna(0)` / `clip(-1e10, 1e10)` block, before `return df, freq_maps`

Add row-level aggregate statistics across all 84 feature columns. These are per-row, require no temporal ordering, no target info, and work identically on train and test.

**Insert this code:**
```python
    # --- Row-level aggregate features (leakage-free, order-independent) ---
    feat_mat = df[feature_cols].values  # float32, already fillna/clipped
    df["feature_row_mean"]  = feat_mat.mean(axis=1).astype(np.float32)
    df["feature_row_std"]   = feat_mat.std(axis=1).astype(np.float32)
    df["feature_row_min"]   = feat_mat.min(axis=1).astype(np.float32)
    df["feature_row_max"]   = feat_mat.max(axis=1).astype(np.float32)
    df["feature_row_range"] = (feat_mat.max(axis=1) - feat_mat.min(axis=1)).astype(np.float32)
```

**Why `feature_` prefix:** `_get_feature_cols()` at line 88 grabs all `feature_*` columns automatically. No changes needed to that function.

**Why after fillna/clip:** The `feature_cols` list is computed before these new columns exist, so no circularity.

---

## Change 2: Remove Zero-Score Models from `driver.ipynb`

**File:** `driver.ipynb`, cell id `a5df1fe9`

Change MODELS_TO_RUN back to 4 models:
```python
"MODELS_TO_RUN": [
    "LightGBM",
    "HistGradientBoosting",
    "XGBoost",
    "CatBoost",
],
```

Do NOT delete `_TUNE_CONFIGS` or `_get_model_class()` entries for ExtraTrees/RF/Ridge — they're harmless when not requested.

---

## Change 3: Upgrade Stacking Meta-Learner

**File:** `competition_src/pipeline.py`

### 3a: Replace Ridge stacker with GradientBoosting (training block, ~line 1047)

Replace the stacking training block with:
```python
stacking_model = None
if getattr(args, "stacking", False) and stacking_val_data:
    from sklearn.ensemble import GradientBoostingRegressor as _StackGB
    print("\nTraining stacking meta-learner (GradientBoosting)...")
    X_stack_all = np.vstack([x for x, _, _ in stacking_val_data])
    y_stack_all = np.concatenate([y for _, y, _ in stacking_val_data])
    w_stack_all = np.concatenate([w for _, _, w in stacking_val_data])

    # Augment with prediction dispersion metadata
    stack_mean = X_stack_all.mean(axis=1, keepdims=True)
    stack_std  = X_stack_all.std(axis=1, keepdims=True)
    stack_rng  = X_stack_all.max(axis=1, keepdims=True) - X_stack_all.min(axis=1, keepdims=True)
    X_stack_aug = np.hstack([X_stack_all, stack_mean, stack_std, stack_rng])

    stacking_model = _StackGB(
        n_estimators=50, max_depth=2, learning_rate=0.05,
        min_samples_leaf=50, subsample=0.8, random_state=42,
    )
    stacking_model.fit(X_stack_aug, y_stack_all, sample_weight=w_stack_all)

    stack_pred = stacking_model.predict(X_stack_aug)
    stack_score, _ = _score_fn(y_stack_all, stack_pred, w_stack_all)
    ordered_names = sorted(requested)
    meta_names = ordered_names + ["mean", "std", "range"]
    print(f"  Stacking val score (GB): {stack_score:.6f}")
    print(f"  Feature importances: {dict(zip(meta_names, stacking_model.feature_importances_))}")
    del X_stack_all, y_stack_all, w_stack_all
    gc.collect()
```

### 3b: Update test-time stacking prediction (~line 1089)

Replace the test-time stacking block with:
```python
if stacking_model is not None:
    ordered_names = sorted(requested)
    ordered_cols = [f"pred_{n}" for n in ordered_names]
    X_test_stack = merged[ordered_cols].values
    # Same augmentation as training
    test_mean = X_test_stack.mean(axis=1, keepdims=True)
    test_std  = X_test_stack.std(axis=1, keepdims=True)
    test_rng  = X_test_stack.max(axis=1, keepdims=True) - X_test_stack.min(axis=1, keepdims=True)
    X_test_stack_aug = np.hstack([X_test_stack, test_mean, test_std, test_rng])
    merged["prediction"] = stacking_model.predict(X_test_stack_aug)
```

### Why GradientBoosting over Ridge:
- `max_depth=2` captures pairwise interactions (e.g., "trust LightGBM more when model disagreement is high")
- `n_estimators=50, learning_rate=0.05, min_samples_leaf=50` is heavily regularized
- Prediction dispersion features (mean/std/range) let the stacker modulate confidence based on model agreement
- sklearn built-in, no new dependencies

---

## Files to modify
- `competition_src/pipeline.py` — `_preprocess_simple()`, stacking training block, stacking test block
- `driver.ipynb` — `CONFIG["MODELS_TO_RUN"]`

## Smoke test
```bash
python3 -c "
from argparse import Namespace
import competition_lib as lib
args = Namespace(debug=True, max_codes=2, max_rows=None,
                 models='HistGradientBoosting,LightGBM', verbose=False,
                 base_dir='data', log_file='logs/log.txt',
                 grouping='code', time_weight=True, ensemble=True,
                 regime_adjust=False, volatility_match=False,
                 stacking=True, softmax_temp=0.0)
lib.run_pipeline_per_code(args)
print('SMOKE TEST PASSED')
"
```

Verify: feature count increases from 88 to 93, stacking prints "GradientBoosting", no crashes.

## Rollback
If Colab score drops: revert stacking to Ridge (change 3) first, then remove row features (change 1). Changes are independent.
