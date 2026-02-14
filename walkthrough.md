# Pipeline Improvements Walkthrough

We have enhanced the machine learning pipeline in `competition_src/pipeline.py` with three advanced features to improve model performance and robustness. These features are now configurable via `driver.ipynb` and `local.ipynb`.

## 1. Time-Weighted Samples
**Goal:** Give more importance to recent data points during training, as financial time-series are often non-stationary.

**Implementation:**
- We calculate a linear time weight factor for each sample based on its timestamp (`ts_index`).
- Recent samples receive higher weights (up to 2x), while older samples are down-weighted.
- This logic is applied during:
    - **Training:** `w_train` is modified before fitting the model.
    - **Tuning:** Random search uses weighted dictionaries.
    - **Final Retraining:** The full dataset (`w_all`) is weighted before the final test prediction.

**Code Snippet:**
```python
if getattr(args, "time_weight", True):
    min_ts = df_train["ts_index"].min()
    max_ts = df_train["ts_index"].max()
    diff = max_ts - min_ts
    if diff > 0:
        time_factor = (df_train["ts_index"] - min_ts) / diff
        w_train = w_train * (1.0 + 2.0 * time_factor)
```

## 2. Ensemble Logic
**Goal:** Combine predictions from multiple models to reduce variance and improve generalization.

**Implementation:**
- Enabled when `ENSEMBLE` config is True and multiple models are run.
- **Dynamic Naming:** The ensemble results are saved in a folder named `Ensemble_<ModelA>_<ModelB>...` to clearly indicate which models were combined.
- **Validation:** predictions from different models on the validation set are averaged to calculate an "Ensemble Score", which is saved in `meta.txt` within the ensemble folder.
- **Submission:** Test predictions from all models are merged and averaged to create the final submission file.

**Output Structure:**
```
models/
  ├── LightGBM/
  │   ├── submission.csv
  │   └── meta.txt
  ├── HistGradientBoosting/
  │   ├── submission.csv
  │   └── meta.txt
  └── Ensemble_HistGradientBoosting_LightGBM/
      ├── submission.csv
      ├── meta.txt  <-- Contains ensemble validation score
      └── val.png   <-- Validation predictions vs ground truth plot (sampled)
```

## 3. Regime Shift Handling
**Goal:** Detect and adjust for significant changes in market volatility between training and testing periods.

**Implementation:**
- **Detection:** If the tuning score is 0.0 (indicating potential overfitting or failure to generalize), we compare the volatility (standard deviation of targets) between training and tuning sets.
- **Adjustment:** A scaling factor (`regime_scale = tune_std / train_std`) is calculated. If this factor is significant (< 0.8), predictions are scaled down to match the new lower-volatility regime.

**Code Snippet:**
```python
if has_tune and best_tune_score == 0.0 and getattr(args, "regime_adjust", True):
    train_std = y_train.std()
    tune_std = y_tune.std()
    if train_std > 0 and tune_std > 0:
        regime_scale = float(tune_std / train_std)
```

## 4. Volatility Matching (Optional)
**Goal:** Restore the variance of ensemble predictions to match the volatility of the target or component models. Regression models often predict near the mean (low volatility) to minimize RMSE, which can be undesirable for certain portfolio optimization strategies.

**Implementation:**
- **Validation:** We detect the standard deviation of the ground truth ($ \sigma_y $) and the ensemble predictions ($ \sigma_{\hat{y}} $). Scaled predictions are calculated as $ \hat{y}_{vol} = \hat{y} \times \frac{\sigma_y}{\sigma_{\hat{y}}} $. These are scored separately and tracked as `<EnsembleName>_VolMatch`.
- **Submission:** Since we don't have ground truth for the test set, we scale the final ensemble predictions to match the **average volatility of the component models** (which serves as a robust proxy).
- **Output:** A separate `submission_vol_matched.csv` is saved in the ensemble folder.

**Code Snippet:**
```python
if getattr(args, "volatility_match", False):
   scale = std_y / std_pred
   ens_pred_vol = ens_pred * scale
```

## Verification
We verified these changes by running a smoke test pipeline on a subset of the data (3 codes). The pipeline successfully:
1. Loaded data from the `data/` directory.
2. Trained `HistGradientBoosting` models.
3. Applied time-weighting, regime shift logic, and **volatility matching** without errors.
4. Generated predictions (`submission.csv` and `submission_vol_matched.csv`) and saved results.

## Configuration
You can now control these features in `driver.ipynb` and `local.ipynb` via the `CONFIG` dictionary:
```python
CONFIG = {
    # ...
    "TIME_WEIGHT": True,
    "ENSEMBLE": True,
    "REGIME_ADJUST": True,
    "VOLATILITY_MATCH": True,
}
```

## 5. Hyperparameter Relaxation (Underfitting Fix)
**Goal:** Addressed potential underfitting (high bias) by significantly relaxing regularization constraints. This allows models to capture more complex, non-linear patterns in the data.

**Changes:**
- **LightGBM:** Increased `num_leaves` (31 -> 63-127), reduced `min_child_samples` (100 -> 20-50), reduced `reg_lambda` (2.0 -> 0.1).
- **HistGradientBoosting:** Increased `max_depth` (3-4 -> 6-8), reduced `min_samples_leaf` (100 -> 20-50).
- **XGBoost/CatBoost:** Similar relaxations (deeper trees, less regularization).

