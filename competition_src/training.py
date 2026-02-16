
import gc
import time
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .tuning import _get_model_class, get_tune_configs, profile_code_signal, _TUNE_CONFIGS
from .preprocessing import _preprocess_simple, _get_feature_cols
from .features import load_code_data
from .utils import print_ram_usage


def _score_fn(y, pred, w):
    """Weighted RMSE competition score. Returns (score, ratio)."""
    y = np.asarray(y, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    denom = np.sum(w * y ** 2)
    if denom == 0:
        return 0.0, 1.0
    ratio = float(np.sum(w * (y - pred) ** 2) / denom)
    score = float(np.sqrt(max(0.0, 1.0 - min(ratio, 1.0))))
    return score, ratio


def _apply_time_weights(df, w, ts_col="ts_index"):
    """Upweight recent data using linear time factor."""
    min_ts = df[ts_col].min()
    max_ts = df[ts_col].max()
    diff = max_ts - min_ts
    if diff > 0:
        time_factor = (df[ts_col] - min_ts) / diff
        return w * (1.0 + 2.0 * time_factor)
    return w


def _fit_model(model, X, y, w):
    """Fit model with sample_weight, falling back to no weights if TypeError."""
    try:
        model.fit(X, y, sample_weight=w)
    except TypeError:
        model.fit(X, y)


def train_code(
    code: str,
    horizon: Optional[int],
    train_parquet: Path,
    test_parquet: Path,
    requested: List[str],
    train_cutoff: int,
    val_cutoff: int,
    args,
    freq_maps_out: Optional[dict] = None,
) -> Dict[str, Any]:
    """Train, validate, and predict for a single code group.

    Returns dict with keys:
        - submissions: {model_name: DataFrame(id, prediction)}
        - val_stats: {model_name: {num, den}}
        - val_scores: {model_name: score}
        - val_preds: {model_name: DataFrame(id, ts_index, y_target, weight, prediction)}
        - val_plot: {model_name: ndarray or None}
        - signal_profile: dict from profile_code_signal
    """
    group_tag = f"{code}_h{horizon}" if horizon is not None else code
    result = {
        "submissions": {},
        "val_stats": {},
        "val_scores": {},
        "val_preds": {},
        "val_plot": {},
        "signal_profile": None,
    }

    # ----- 1. LOAD & PREPROCESS -----
    df_all = load_code_data(train_parquet, code, horizon=horizon)
    if df_all.empty:
        print(f"  Skipping {group_tag}: no data")
        return result

    print(f"  Total rows: {len(df_all):,}")
    df_all, freq_maps = _preprocess_simple(df_all, is_train=True)
    if freq_maps_out is not None:
        freq_maps_out.update(freq_maps)
    features = _get_feature_cols(df_all)

    # ----- 2. THREE-WAY TEMPORAL SPLIT -----
    df_train = df_all[df_all["ts_index"] < train_cutoff]
    df_tune = df_all[(df_all["ts_index"] >= train_cutoff) & (df_all["ts_index"] < val_cutoff)]
    df_val = df_all[df_all["ts_index"] >= val_cutoff]

    print(f"  Train: {len(df_train):,} | Tune: {len(df_tune):,} | Val: {len(df_val):,}")

    if df_train.empty or len(df_train) < 100:
        print(f"  Skipping {group_tag}: insufficient train data")
        del df_all
        gc.collect()
        return result

    X_train = df_train[features]
    y_train = df_train["y_target"]
    w_train = df_train["weight"]

    has_tune = not df_tune.empty
    X_tune = df_tune[features] if has_tune else None
    y_tune = df_tune["y_target"].values if has_tune else None
    w_tune = df_tune["weight"].values if has_tune else None

    if getattr(args, "time_weight", True):
        w_train = _apply_time_weights(df_train, w_train)

    # ----- SIGNAL PROFILING -----
    profile = profile_code_signal(X_train.values, y_train.values, w_train.values)
    result["signal_profile"] = profile
    print(f"  Signal: tier={profile['tier']}, corr={profile['best_corr']}, ridge={profile['ridge_score']}, y_std={profile['y_std']}")

    # ----- 3. TUNE & TRAIN PER MODEL -----
    code_models = {}

    for model_name in requested:
        model_class = _get_model_class(model_name)
        if model_class is None:
            print(f"  {model_name}: not installed, skipping")
            continue

        configs = get_tune_configs(model_name, profile["tier"])
        if not configs:
            print(f"  {model_name}: no tuning configs, skipping")
            continue

        # Tune on tune set
        best_config = configs[0]
        best_tune_score = 0.0
        best_ratio = float("inf")

        skip_tune = getattr(args, "skip_tune", False)
        if has_tune and not skip_tune:
            for i, config in enumerate(configs):
                m = model_class(**config)
                _fit_model(m, X_train, y_train, w_train)
                preds = m.predict(X_tune)
                s, r = _score_fn(y_tune, preds, w_tune)
                if s > best_tune_score or (s == best_tune_score and r < best_ratio):
                    best_tune_score = s
                    best_ratio = r
                    best_config = config
                del m
                gc.collect()

        # Regime shift detection
        regime_scale = None
        if has_tune and best_tune_score == 0.0 and getattr(args, "regime_adjust", True):
            train_std = y_train.std()
            tune_std = y_tune.std()
            if train_std > 0 and tune_std > 0:
                regime_scale = float(tune_std / train_std)
                print(f"    Regime shift detected: scale={regime_scale:.4f}")

        # Train on train+tune with best config
        if has_tune:
            X_tt = pd.concat([X_train, df_tune[features]], ignore_index=True)
            y_tt = pd.concat([y_train, df_tune["y_target"]], ignore_index=True)
            w_tt = pd.concat([w_train, df_tune["weight"]], ignore_index=True)
            if getattr(args, "time_weight", True):
                ts_tt = pd.concat([df_train["ts_index"], df_tune["ts_index"]], ignore_index=True)
                w_tt = _apply_time_weights(pd.DataFrame({"ts_index": ts_tt}), w_tt)
        else:
            X_tt, y_tt, w_tt = X_train, y_train, w_train

        t0 = time.time()
        model = model_class(**best_config)
        _fit_model(model, X_tt, y_tt, w_tt)
        print(f"  {model_name}: trained ({time.time()-t0:.1f}s, tune={best_tune_score:.4f}, tier={profile['tier']})")

        code_models[model_name] = (model, best_config, regime_scale)
        del X_tt, y_tt, w_tt
        gc.collect()

    # ----- 4. VALIDATE -----
    if not df_val.empty:
        X_val = df_val[features]
        y_val = df_val["y_target"].values
        w_val = df_val["weight"].values
        ts_val = df_val["ts_index"].values

        for model_name, (model, _, reg_scale) in code_models.items():
            try:
                preds = model.predict(X_val)
            except Exception:
                preds = np.zeros(len(df_val))

            if hasattr(preds, "values"):
                preds = preds.values

            if reg_scale is not None and reg_scale < 0.8:
                preds = preds * reg_scale

            diff_sq = (y_val - preds) ** 2
            num = np.sum(w_val * diff_sq)
            den = np.sum(w_val * (y_val ** 2))
            result["val_stats"][model_name] = {"num": num, "den": den}

            code_score, _ = _score_fn(y_val, preds, w_val)
            result["val_scores"][model_name] = max(code_score, 0.0)

            # Plot sample
            mask = np.random.rand(len(preds)) < 0.1
            if mask.any():
                result["val_plot"][model_name] = np.column_stack(
                    (ts_val[mask], y_val[mask], preds[mask])
                )

            # Validation results
            val_res_df = df_val[["id", "ts_index", "y_target", "weight"]].copy()
            val_res_df["prediction"] = preds
            result["val_preds"][model_name] = val_res_df

    # ----- 5. PREDICT TEST (retrain on ALL code data) -----
    for model_name, (_, best_config, reg_scale) in code_models.items():
        model_class = _get_model_class(model_name)
        final_model = model_class(**best_config)

        if getattr(args, "time_weight", True):
            w_all = _apply_time_weights(df_all, df_all["weight"])
        else:
            w_all = df_all["weight"]

        _fit_model(final_model, df_all[features], df_all["y_target"], w_all)

        df_test = load_code_data(test_parquet, code, horizon=horizon)
        if not df_test.empty:
            df_test, _ = _preprocess_simple(df_test, freq_maps=freq_maps, is_train=False)
            test_features = _get_feature_cols(df_test)
            ids = df_test["id"].values if "id" in df_test.columns else df_test.index.values

            try:
                preds = final_model.predict(df_test[test_features])
            except Exception:
                preds = np.zeros(len(df_test))

            if hasattr(preds, "values"):
                preds = preds.values

            if reg_scale is not None and reg_scale < 0.8:
                preds = preds * reg_scale

            result["submissions"][model_name] = pd.DataFrame({"id": ids, "prediction": preds})

        del final_model, df_test
        gc.collect()

    del df_all, df_train, df_tune, df_val, code_models
    gc.collect()

    return result
