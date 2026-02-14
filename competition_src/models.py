
import numpy as np
import pandas as pd
from typing import Any, Dict, Optional
import argparse

from .config import LITE_MODELS, SGD_MODELS, TREE_MODELS

from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import SGDRegressor

# Optional heavy models
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

try:
    from lightgbm import LGBMRegressor
except ImportError:
    LGBMRegressor = None

try:
    from catboost import CatBoostRegressor
except ImportError:
    CatBoostRegressor = None


def build_models() -> Dict[str, Any]:
    """Build the active model roster (5 trainable + 1 ensemble).

    Model roster:
        Ridge-SGD: SGDRegressor with L2 penalty. Trained incrementally via
            partial_fit across all streaming chunks. Serves as linear baseline.
        HistGradientBoosting: sklearn HistGradientBoostingRegressor. Trained on
            reservoir sample. Fast, no extra deps, handles NaN natively.
        XGBoost (if installed): XGBRegressor. Trained on reservoir sample.
        LightGBM (if installed): LGBMRegressor. Trained on reservoir sample.
        CatBoost (if installed): CatBoostRegressor. Trained on reservoir sample.

    VotingRegressor is NOT built here -- it's assembled in pipeline.py
    after component models are trained.

    Returns:
        Dict mapping model name string to instantiated (unfitted) model object.
    """
    models: Dict[str, Any] = {
        "Ridge-SGD": SGDRegressor(
            penalty="l2", alpha=1e-4, max_iter=1000, tol=1e-3, random_state=42
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200, max_depth=8, learning_rate=0.05,
            min_samples_leaf=20, max_leaf_nodes=63, random_state=42,
        ),
    }

    if XGBRegressor is not None:
        models["XGBoost"] = XGBRegressor(
            n_estimators=300, max_depth=7, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.01,
            n_jobs=-1, random_state=42, verbosity=0,
        )

    if LGBMRegressor is not None:
        models["LightGBM"] = LGBMRegressor(
            n_estimators=300, num_leaves=63, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, reg_alpha=0.005,
            n_jobs=-1, random_state=42, verbose=-1,
        )

    if CatBoostRegressor is not None:
        models["CatBoost"] = CatBoostRegressor(
            iterations=300, depth=7, learning_rate=0.01,
            subsample=0.8, reg_lambda=0.5,
            verbose=0, random_state=42,
        )

    return models


def build_voting_regressor(
    models: Dict[str, Any],
    X_fit: "pd.DataFrame",
    y_fit: "pd.Series",
    sample_weight: Optional["pd.Series"] = None,
) -> Optional[VotingRegressor]:
    """Build and fit VotingRegressor from already-trained component models."""
    from sklearn.utils.validation import check_is_fitted

    voting_estimators = []
    for tag, key in [("xgb", "XGBoost"), ("lgbm", "LightGBM"), ("cat", "CatBoost"),
                     ("hist", "HistGradientBoosting")]:
        if key not in models:
            continue
        try:
            check_is_fitted(models[key])
            voting_estimators.append((tag, models[key]))
        except Exception:
            pass

    if not voting_estimators:
        return None

    voter = VotingRegressor(estimators=voting_estimators, n_jobs=-1)
    try:
        if sample_weight is not None:
            voter.fit(X_fit, y_fit, sample_weight=sample_weight)
        else:
            voter.fit(X_fit, y_fit)
    except Exception as e:
        print(f"VotingRegressor.fit() failed: {e}")
        return None
    return voter


def select_models(models: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    if args.models:
        requested = {m.strip() for m in args.models.split(",") if m.strip()}
        selected = {k: v for k, v in models.items() if k in requested}
    else:
        selected = {k: v for k, v in models.items() if k in LITE_MODELS}
    if not selected:
        raise ValueError("No models selected. Check --models names.")
    return selected
