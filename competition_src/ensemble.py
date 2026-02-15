
import gc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Any, Dict, List, Optional

from .postprocess import apply_volatility_matching, match_ensemble_volatility
from .metrics import verify_submission_df
from .config import EXPECTED_SUBMISSION_ROWS


def _compute_ensemble_weights(scores: np.ndarray, softmax_temp: float = 0.0) -> np.ndarray:
    """Compute ensemble weights from validation scores.

    If softmax_temp > 0, uses softmax(scores * temp) to sharpen weights
    toward better models. Otherwise uses proportional weighting.
    """
    if scores.sum() <= 0:
        return np.ones(len(scores)) / len(scores)
    if softmax_temp > 0:
        scaled = scores * softmax_temp
        scaled = scaled - scaled.max()
        exp_s = np.exp(scaled)
        return exp_s / exp_s.sum()
    else:
        return scores / scores.sum()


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


def build_ensemble_submission(
    requested: List[str],
    partial_submissions: Dict[str, list],
    code_val_scores: Dict[str, dict],
    stacking_val_data: list,
    ensemble_name: str,
    root: Path,
    args,
):
    """Build ensemble submission from per-model partial submissions.

    Handles weighted averaging, stacking meta-learner, and volatility matching.
    """
    softmax_temp = getattr(args, "softmax_temp", 0.0)

    # Compute global model weights from validation scores
    global_model_scores = {}
    for name in requested:
        scores = code_val_scores.get(name, {})
        global_model_scores[name] = np.mean(list(scores.values())) if scores else 0.0
    raw_g = np.array([max(global_model_scores.get(n, 0.0), 0.0) for n in requested])
    g_weights = _compute_ensemble_weights(raw_g, softmax_temp)
    weight_str = ", ".join(f"{n}={w:.3f}" for n, w in zip(requested, g_weights))
    print(f"\nBuilding ensemble (weighted avg: {weight_str})...")

    # Stacking meta-learner
    stacking_model = None
    if getattr(args, "stacking", False) and stacking_val_data:
        from sklearn.ensemble import GradientBoostingRegressor as _StackGB
        print("\nTraining stacking meta-learner (GradientBoosting)...")
        X_stack_all = np.vstack([x for x, _, _ in stacking_val_data])
        y_stack_all = np.concatenate([y for _, y, _ in stacking_val_data])
        w_stack_all = np.concatenate([w for _, _, w in stacking_val_data])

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

    # Merge component submissions
    ensemble_parts = []
    for name in requested:
        if partial_submissions[name]:
            sub = pd.concat(partial_submissions[name], ignore_index=True)
            sub = sub.rename(columns={"prediction": f"pred_{name}"})
            ensemble_parts.append(sub)

    if len(ensemble_parts) < 2:
        print("  Not enough components for ensemble")
        return

    merged = ensemble_parts[0]
    for part in ensemble_parts[1:]:
        merged = merged.merge(part, on="id", how="outer")

    pred_cols = [c for c in merged.columns if c.startswith("pred_")]

    if stacking_model is not None:
        ordered_names = sorted(requested)
        ordered_cols = [f"pred_{n}" for n in ordered_names]
        X_test_stack = merged[ordered_cols].values
        test_mean = X_test_stack.mean(axis=1, keepdims=True)
        test_std  = X_test_stack.std(axis=1, keepdims=True)
        test_rng  = X_test_stack.max(axis=1, keepdims=True) - X_test_stack.min(axis=1, keepdims=True)
        X_test_stack_aug = np.hstack([X_test_stack, test_mean, test_std, test_rng])
        merged["prediction"] = stacking_model.predict(X_test_stack_aug)
        print(f"  Using stacking meta-learner for ensemble")
    else:
        weight_map = {f"pred_{n}": w for n, w in zip(requested, g_weights)}
        merged["prediction"] = sum(merged[col] * weight_map[col] for col in pred_cols)

    ensemble_dir = root / "models" / ensemble_name
    ensemble_dir.mkdir(parents=True, exist_ok=True)
    merged[["id", "prediction"]].to_csv(ensemble_dir / "submission.csv", index=False)

    if getattr(args, "volatility_match", False):
        try:
            matched_preds = match_ensemble_volatility(
                merged, component_cols=pred_cols, ensemble_col="prediction"
            )
            merged["prediction_vol"] = matched_preds
            vol_sub_path = ensemble_dir / "submission_vol_matched.csv"
            merged[["id", "prediction_vol"]].rename(
                columns={"prediction_vol": "prediction"}
            ).to_csv(vol_sub_path, index=False)
            scale_factor = matched_preds.std() / merged["prediction"].std() if merged["prediction"].std() > 1e-9 else 1.0
            print(f"  {ensemble_name} (VolMatched): OK (scale={scale_factor:.4f})")
            merged.drop(columns=["prediction_vol"], inplace=True)
        except Exception as e:
            print(f"  {ensemble_name} (VolMatched): FAILED — {e}")

    try:
        verify_submission_df(merged[["id", "prediction"]], EXPECTED_SUBMISSION_ROWS)
        print(f"  {ensemble_name}: OK ({len(merged)} rows)")
    except ValueError as e:
        print(f"  {ensemble_name}: WARN — {e}")


def compute_ensemble_val(
    code_models: dict,
    df_val: pd.DataFrame,
    features: list,
    code_val_scores: dict,
    group_tag: str,
    requested: list,
    args,
) -> Optional[dict]:
    """Compute ensemble validation predictions for a single code.

    Returns dict with 'pred', 'num', 'den', 'plot_data' or None.
    """
    if len(code_models) < 2:
        return None

    X_val = df_val[features]
    y_val = df_val["y_target"].values
    w_val = df_val["weight"].values
    ts_val = df_val["ts_index"].values

    code_preds = {}
    for model_name, (model, _, _) in code_models.items():
        try:
            code_preds[model_name] = model.predict(X_val)
        except Exception:
            code_preds[model_name] = np.zeros(len(df_val))

    if len(code_preds) < 2:
        return None

    raw_scores = np.array([code_val_scores.get(mn, {}).get(group_tag, 0.0)
                           for mn in code_preds.keys()])
    softmax_temp = getattr(args, "softmax_temp", 0.0)
    weights = _compute_ensemble_weights(raw_scores, softmax_temp)
    ens_pred = np.average(list(code_preds.values()), axis=0, weights=weights)

    diff_sq = (y_val - ens_pred) ** 2
    num = np.sum(w_val * diff_sq)
    den = np.sum(w_val * (y_val ** 2))

    mask = np.random.rand(len(ens_pred)) < 0.1
    plot_data = None
    if mask.any():
        plot_data = np.column_stack((ts_val[mask], y_val[mask], ens_pred[mask]))

    # Validation df
    val_df = df_val[["id", "ts_index", "y_target", "weight"]].copy()
    val_df["prediction"] = ens_pred

    result = {
        "pred": ens_pred,
        "num": num,
        "den": den,
        "plot_data": plot_data,
        "val_df": val_df,
    }

    # Volatility matching
    if getattr(args, "volatility_match", False):
        std_y = np.std(y_val)
        ens_pred_vol = apply_volatility_matching(ens_pred, target_std=std_y)
        diff_sq_vol = (y_val - ens_pred_vol) ** 2
        result["vol_num"] = np.sum(w_val * diff_sq_vol)
        result["vol_den"] = np.sum(w_val * (y_val ** 2))
        if mask.any():
            result["vol_plot_data"] = np.column_stack((ts_val[mask], y_val[mask], ens_pred_vol[mask]))
        vol_val_df = df_val[["id", "ts_index", "y_target", "weight"]].copy()
        vol_val_df["prediction"] = ens_pred_vol
        result["vol_val_df"] = vol_val_df

    return result
