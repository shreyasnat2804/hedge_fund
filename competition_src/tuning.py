
import copy
import subprocess
import numpy as np
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

def _detect_gpu() -> bool:
    """Return True if a CUDA GPU is available (nvidia-smi check)."""
    try:
        result = subprocess.run(
            ["nvidia-smi"], capture_output=True, timeout=5
        )
        return result.returncode == 0
    except Exception:
        return False


def _patch_gpu_config(config: dict, model_name: str) -> dict:
    """Return a copy of config with GPU device flags added."""
    c = copy.deepcopy(config)
    if model_name == "LightGBM":
        c["device"] = "gpu"
    elif model_name == "XGBoost":
        c["tree_method"] = "hist"
        c["device"] = "cuda"
    elif model_name == "CatBoost":
        c["task_type"] = "GPU"
        c.pop("n_jobs", None)  # CatBoost GPU ignores n_jobs
    return c


# ---------------------------------------------------------------------------
# Model class resolution
# ---------------------------------------------------------------------------

def _get_model_class(name: str):
    """Return the model class for a given name, or None if unavailable."""
    if name == "HistGradientBoosting":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor
    elif name == "LightGBM":
        try:
            from lightgbm import LGBMRegressor
            return LGBMRegressor
        except ImportError:
            return None
    elif name == "XGBoost":
        try:
            from xgboost import XGBRegressor
            return XGBRegressor
        except ImportError:
            return None
    elif name == "CatBoost":
        try:
            from catboost import CatBoostRegressor
            return CatBoostRegressor
        except ImportError:
            return None
    elif name == "ExtraTrees":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor
    elif name == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor
    elif name == "Ridge":
        from sklearn.linear_model import Ridge
        return Ridge
    elif name in ("LSTM", "GRU"):
        try:
            from .rnn import RNNRegressorWrapper
            return RNNRegressorWrapper
        except ImportError:
            return None
    return None


# ---------------------------------------------------------------------------
# Base tuning configs
# ---------------------------------------------------------------------------

_TUNE_CONFIGS = {
    "LightGBM": [
        dict(n_estimators=5000, num_leaves=127, learning_rate=0.02,
             min_child_samples=30, reg_alpha=0.1, reg_lambda=0.1,
             subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbose=-1, random_state=42),
    ],
    "HistGradientBoosting": [
        dict(max_iter=2000, max_depth=8, learning_rate=0.02, min_samples_leaf=30, random_state=42),
    ],
    "XGBoost": [
        dict(n_estimators=5000, max_depth=8, learning_rate=0.02,
             subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
             n_jobs=-1, verbosity=0, random_state=42),
    ],
    "CatBoost": [
        dict(iterations=5000, depth=8, learning_rate=0.02,
             subsample=0.8, reg_lambda=1.0, verbose=0, random_state=42),
    ],
    "ExtraTrees": [
        dict(n_estimators=500, max_depth=None, min_samples_leaf=20,
             max_features=0.8, n_jobs=-1, random_state=42),
    ],
    "RandomForest": [
        dict(n_estimators=500, max_depth=None, min_samples_leaf=20,
             max_features=0.6, n_jobs=-1, random_state=42),
    ],
    "Ridge": [
        dict(alpha=1.0),
    ],
    "LSTM": [
        dict(rnn_type="LSTM", hidden_size=32, num_layers=1, dropout=0.2,
             seq_len=5, lr=3e-3, batch_size=8192, epochs=10, patience=3,
             weight_decay=1e-4, top_k_features=10),
    ],
    "GRU": [
        dict(rnn_type="GRU", hidden_size=32, num_layers=1, dropout=0.2,
             seq_len=5, lr=3e-3, batch_size=8192, epochs=10, patience=3,
             weight_decay=1e-4, top_k_features=10),
    ],
}


# ---------------------------------------------------------------------------
# Signal profiling
# ---------------------------------------------------------------------------

def profile_code_signal(X_train, y_train, w_train) -> Dict[str, Any]:
    """Quick signal assessment for a code's training data.

    Returns dict with signal_tier ('weak', 'medium', 'strong') and diagnostics.
    """
    y = np.asarray(y_train, dtype=np.float64)
    w = np.asarray(w_train, dtype=np.float64)
    X = np.asarray(X_train, dtype=np.float64)

    # 1. Best feature-target weighted correlation
    best_corr = 0.0
    w_sum = w.sum()
    if w_sum > 0 and len(y) > 10:
        y_mean = np.average(y, weights=w)
        y_centered = y - y_mean
        for j in range(X.shape[1]):
            col = X[:, j]
            col_mean = np.average(col, weights=w)
            col_centered = col - col_mean
            cov = np.sum(w * col_centered * y_centered) / w_sum
            col_std = np.sqrt(np.sum(w * col_centered ** 2) / w_sum)
            y_std = np.sqrt(np.sum(w * y_centered ** 2) / w_sum)
            if col_std > 1e-12 and y_std > 1e-12:
                corr = abs(cov / (col_std * y_std))
                if corr > best_corr:
                    best_corr = corr

    # 2. Quick Ridge baseline score on held-out slice
    ridge_score = 0.0
    n = len(y)
    if n > 200:
        split = int(n * 0.8)
        from sklearn.linear_model import Ridge
        ridge = Ridge(alpha=1.0)
        try:
            ridge.fit(X[:split], y[:split], sample_weight=w[:split])
            preds = ridge.predict(X[split:])
            y_v = y[split:]
            w_v = w[split:]
            denom = np.sum(w_v * y_v ** 2)
            if denom > 0:
                ratio = np.sum(w_v * (y_v - preds) ** 2) / denom
                ridge_score = float(np.sqrt(max(0.0, 1.0 - min(ratio, 1.0))))
        except Exception:
            pass

    # 3. Target volatility
    y_std = float(np.sqrt(np.average(y ** 2, weights=w) - np.average(y, weights=w) ** 2)) if w_sum > 0 else 0.0

    # Classify
    if ridge_score < 0.02 or best_corr < 0.05:
        tier = "weak"
    elif ridge_score < 0.10:
        tier = "medium"
    else:
        tier = "strong"

    return {
        "tier": tier,
        "best_corr": round(best_corr, 4),
        "ridge_score": round(ridge_score, 4),
        "y_std": round(y_std, 6),
    }


# ---------------------------------------------------------------------------
# Adaptive config scaling
# ---------------------------------------------------------------------------

def _scale_config(config: dict, model_name: str,
                  n_estimators_mult: float = 1.0,
                  max_depth_add: int = 0,
                  reg_mult: float = 1.0) -> dict:
    """Return a copy of config with scaled hyperparameters."""
    c = copy.deepcopy(config)

    # n_estimators / max_iter / iterations
    for key in ("n_estimators", "max_iter", "iterations"):
        if key in c and isinstance(c[key], (int, float)):
            c[key] = max(50, int(c[key] * n_estimators_mult))

    # max_depth / depth
    for key in ("max_depth", "depth"):
        if key in c and c[key] is not None and isinstance(c[key], (int, float)):
            c[key] = max(2, int(c[key]) + max_depth_add)

    # Regularization
    for key in ("reg_alpha", "reg_lambda", "alpha"):
        if key in c and isinstance(c[key], (int, float)):
            c[key] = max(1e-6, c[key] * reg_mult)

    # num_leaves (LightGBM): scale with depth
    if "num_leaves" in c and isinstance(c["num_leaves"], (int, float)):
        if max_depth_add > 0:
            c["num_leaves"] = min(512, int(c["num_leaves"] * (2 ** max_depth_add)))
        elif max_depth_add < 0:
            c["num_leaves"] = max(15, int(c["num_leaves"] // (2 ** abs(max_depth_add))))

    return c


def get_tune_configs(model_name: str, signal_tier: str = "medium", use_gpu: bool = False) -> List[dict]:
    """Return HP configs adapted to signal strength, optionally with GPU flags."""
    base = _TUNE_CONFIGS.get(model_name, [])
    if not base:
        return base

    # RNN models: adjust dropout/capacity by signal tier
    if model_name in ("LSTM", "GRU"):
        configs = [copy.deepcopy(c) for c in base]
        if signal_tier == "weak":
            for c in configs:
                c["dropout"] = min(0.5, c.get("dropout", 0.2) + 0.1)
                c["hidden_size"] = max(16, c.get("hidden_size", 32) // 2)
                c["weight_decay"] = c.get("weight_decay", 1e-4) * 3
                c["top_k_features"] = max(5, c.get("top_k_features", 10) // 2)
        elif signal_tier == "strong":
            for c in configs:
                c["dropout"] = max(0.1, c.get("dropout", 0.2) - 0.05)
                c["hidden_size"] = min(64, c.get("hidden_size", 32) * 2)
                c["weight_decay"] = c.get("weight_decay", 1e-4) * 0.3
                c["top_k_features"] = min(20, c.get("top_k_features", 10) * 2)
        return configs

    if signal_tier == "weak":
        configs = [_scale_config(c, model_name, n_estimators_mult=2.0, max_depth_add=2, reg_mult=2.0) for c in base]
    elif signal_tier == "strong":
        configs = [_scale_config(c, model_name, n_estimators_mult=0.5, max_depth_add=-2, reg_mult=0.5) for c in base]
    else:
        configs = [copy.deepcopy(c) for c in base]

    if use_gpu and model_name in ("LightGBM", "XGBoost", "CatBoost"):
        configs = [_patch_gpu_config(c, model_name) for c in configs]

    return configs
