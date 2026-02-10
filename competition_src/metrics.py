
import gc
import numpy as np
import pandas as pd
from typing import Sequence, Any
from .config import EXPECTED_SUBMISSION_ROWS

try:
    import torch
except ImportError:
    torch = None

def _clip01(x: float) -> float:
    return float(np.minimum(np.maximum(x, 0.0), 1.0))


def weighted_rmse_score(y_target: Sequence[float], y_pred: Sequence[float], w: Sequence[float]) -> float:
    y_target_arr = np.array(y_target)
    y_pred_arr = np.array(y_pred)
    w_arr = np.array(w)

    denom = np.sum(w_arr * y_target_arr ** 2)
    if denom == 0:
        return 0.0

    ratio = np.sum(w_arr * (y_target_arr - y_pred_arr) ** 2) / denom
    clipped = _clip01(ratio)
    val = 1.0 - clipped
    return float(np.sqrt(val))


def verify_submission_df(df: pd.DataFrame, expected_rows: int = EXPECTED_SUBMISSION_ROWS) -> None:
    required_cols = ["id", "prediction"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Submission missing required columns: {missing}")
    if len(df) != expected_rows:
        raise ValueError(f"Submission has {len(df)} rows, expected {expected_rows}.")
    dup_count = df["id"].duplicated().sum()
    if dup_count > 0:
        raise ValueError(f"Submission has {dup_count} duplicate ID values.")
    if df[required_cols].isna().any().any():
        raise ValueError("Submission contains NaNs in required columns.")


if torch:
    class WeightedMSELoss(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()

        def forward(self, input: Any, target: Any, weight: Any) -> Any:
            loss = weight * (input - target) ** 2
            return loss.sum() / weight.sum()

        def cleanup(self) -> None:
            gc.collect()
            if torch and torch.cuda.is_available():
                torch.cuda.empty_cache()
else:
    class WeightedMSELoss:  # type: ignore[no-redef]
        def __init__(self) -> None:
            pass
        
        def forward(self, input: Any, target: Any, weight: Any) -> Any:
             raise NotImplementedError("Torch not installed")

        def cleanup(self) -> None:
            gc.collect()
            if torch and torch.cuda.is_available():
                torch.cuda.empty_cache()
