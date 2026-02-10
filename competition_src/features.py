
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import CONTEXT_BUFFER_ROWS, SERIES_KEY


# ---------------------------------------------------------------------------
# Parquet filtered reader for per-code pipeline
# ---------------------------------------------------------------------------

def load_code_data(
    parquet_path: Path,
    code: str,
    horizon: Optional[int] = None,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load only rows matching a specific code (and optionally horizon) from parquet.

    Uses PyArrow row-group filtering + predicate pushdown to avoid
    loading the full dataset into memory.

    Args:
        parquet_path: Path to the parquet file.
        code: The code value to filter on.
        horizon: Optional horizon value to additionally filter on.
        columns: Optional list of columns to read. None = all columns.

    Returns:
        DataFrame containing only matching rows.
    """
    filters = [("code", "==", code)]
    if horizon is not None:
        filters.append(("horizon", "==", horizon))
    table = pq.read_table(
        str(parquet_path),
        filters=filters,
        columns=columns,
    )
    return table.to_pandas()


def get_unique_codes(parquet_path: Path) -> List[str]:
    """Read all unique code values from a parquet file without loading full data.

    Reads only the 'code' column and deduplicates in-memory.

    Args:
        parquet_path: Path to the parquet file.

    Returns:
        Sorted list of unique code strings.
    """
    table = pq.read_table(str(parquet_path), columns=["code"])
    codes = table.column("code").to_pylist()
    return sorted(set(codes))


def get_unique_code_horizons(parquet_path: Path) -> List[Tuple[str, int]]:
    """Read all unique (code, horizon) pairs from a parquet file.

    Args:
        parquet_path: Path to the parquet file.

    Returns:
        Sorted list of (code, horizon) tuples.
    """
    table = pq.read_table(str(parquet_path), columns=["code", "horizon"])
    df = table.to_pandas()
    pairs = df.drop_duplicates().values.tolist()
    return sorted((c, int(h)) for c, h in pairs)


def limit_df(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if getattr(args, "debug", False):
        max_codes = getattr(args, "max_codes", None) or 20
        max_rows = getattr(args, "max_rows", None) or 200000

        # Update args for consistent state if needed, though local vars are fine
        args.max_codes = max_codes
        args.max_rows = max_rows
    else:
        max_codes = getattr(args, "max_codes", None)
        max_rows = getattr(args, "max_rows", None)

    if max_codes is not None:
        codes = df["code"].unique()[: max_codes]
        df = df[df["code"].isin(codes)]

    if max_rows is not None and len(df) > max_rows:
        df = df.iloc[: max_rows]

    return df


# ---------------------------------------------------------------------------
# Helper 1: Memory optimization
# ---------------------------------------------------------------------------

def downcast_floats(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast all float64 columns to float32 to halve memory usage.

    Args:
        df: Input DataFrame with potential float64 columns.

    Returns:
        DataFrame with all float64 columns cast to float32.
        Non-float columns are left unchanged.
    """
    float64_cols = df.select_dtypes(include=["float64"]).columns
    if len(float64_cols) > 0:
        df[float64_cols] = df[float64_cols].astype(np.float32)
    return df


# ---------------------------------------------------------------------------
# Helper 2: Categorical encoding
# ---------------------------------------------------------------------------

def encode_categoricals(
    df: pd.DataFrame,
    freq_maps: Optional[Dict[str, Dict[str, float]]] = None,
    is_train: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Frequency-encode sub_code and sub_category. Pass horizon through as-is.

    For train data, builds frequency maps from the data.
    For test data, applies pre-built frequency maps (unseen values get 0).

    Adds columns:
        - 'horizon_ord': horizon values as-is (1, 3, 10, 25) -- already ordinal/numeric
        - 'sub_code_freq': frequency of sub_code within the full chunk
        - 'sub_category_freq': frequency of sub_category within the full chunk
        - 'code_freq': frequency of code within the full chunk

    Does NOT drop the original categorical columns (needed for groupby operations later).

    Args:
        df: DataFrame with 'code', 'sub_code', 'sub_category', 'horizon' columns.
        freq_maps: Pre-computed frequency maps from training. None on first train call.
        is_train: If True, compute/update freq_maps from df. If False, use provided maps.

    Returns:
        Tuple of (modified DataFrame with new columns, freq_maps dict for reuse).
    """
    cat_cols = ["sub_code", "sub_category", "code"]

    if is_train:
        if freq_maps is None:
            freq_maps = {}
        for col in cat_cols:
            if col in df.columns:
                counts = df[col].value_counts(normalize=True)
                freq_maps[col] = counts.to_dict()
    else:
        if freq_maps is None:
            raise ValueError("freq_maps must be provided for test data.")

    # Apply frequency encoding
    for col in cat_cols:
        if col in df.columns and col in freq_maps:
            df[f"{col}_freq"] = df[col].map(freq_maps[col]).fillna(0).astype(np.float32)

    # Horizon as ordinal feature (already numeric: 1, 3, 10, 25)
    if "horizon" in df.columns:
        df["horizon_ord"] = df["horizon"].astype(np.float32)

    return df, freq_maps


# ---------------------------------------------------------------------------
# Helper 3: Incremental scaling (Welford's online algorithm)
# ---------------------------------------------------------------------------

def _incremental_scale(
    df: pd.DataFrame,
    features: List[str],
    state: Optional[Dict],
    is_train: bool,
) -> Tuple[pd.DataFrame, Dict]:
    """Incremental standardization using Welford's online algorithm.

    On train chunks: updates running mean/variance/count from the chunk,
    then z-score transforms using the updated statistics.
    On test chunks: transforms using the frozen train statistics (no update).

    Args:
        df: DataFrame containing the feature columns to scale.
        features: List of feature column names to scale.
        state: Running statistics dict. None on first call (will be initialized).
        is_train: If True, update running stats before transforming.
                  If False, use frozen stats to transform only.

    Returns:
        Tuple of (DataFrame with scaled features, updated state dict).
    """
    vals = df[features].values.astype(np.float64)  # float64 for numerical stability

    if state is None:
        state = {
            "mean": np.zeros(len(features), dtype=np.float64),
            "var": np.ones(len(features), dtype=np.float64),
            "count": 0,
        }

    if is_train:
        n_old = state["count"]
        n_new = len(vals)
        n_total = n_old + n_new

        if n_total == 0:
            return df, state

        chunk_mean = np.nanmean(vals, axis=0)
        chunk_var = np.nanvar(vals, axis=0)

        # Welford's parallel/batch update
        delta = chunk_mean - state["mean"]
        new_mean = state["mean"] + delta * (n_new / n_total)
        new_var = (
            (state["var"] * n_old + chunk_var * n_new) / n_total
            + delta**2 * (n_old * n_new) / (n_total**2)
        )

        state["mean"] = new_mean
        state["var"] = new_var
        state["count"] = n_total

    # Z-score transform
    std = np.sqrt(state["var"] + 1e-8)  # epsilon to avoid division by zero
    scaled = (vals - state["mean"]) / std
    df[features] = scaled.astype(np.float32)

    return df, state


# ---------------------------------------------------------------------------
# Helper 4: Lag and rolling features with correct grouping
# ---------------------------------------------------------------------------

def _build_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build lag and rolling features grouped by the CORRECT series key.

    Groups by SERIES_KEY = (code, sub_code, horizon) -- the actual time-series
    unit. The previous code grouped by 'code' alone, which mixed rows from
    different sub_codes and horizons, producing noise instead of signal.

    Within each group, rows are sorted by ts_index before shifting.

    Features created:
        - y_lag_1, y_lag_2, y_lag_3: shifted y_target by 1, 2, 3 periods
        - rolling_mean_7: 7-period rolling mean of y_target
        - rolling_std_7: 7-period rolling std of y_target

    NaN handling:
        - Lag NaNs: filled with the per-group median of y_target
        - Rolling NaNs: backfilled within group, remainder filled with 0

    Args:
        df: DataFrame with columns: y_target, code, sub_code, horizon, ts_index.
            MUST contain context_buffer rows prepended for correct cross-chunk lags.

    Returns:
        DataFrame with 5 new columns added. Same row count as input.
    """
    if "y_target" not in df.columns:
        # Test data without y_target — fill lags with 0
        for col in ["y_lag_1", "y_lag_2", "y_lag_3", "rolling_mean_7", "rolling_std_7"]:
            df[col] = np.float32(0.0)
        return df

    # Ensure sorted within each series for correct shifting
    df = df.sort_values(SERIES_KEY + ["ts_index"]).reset_index(drop=True)

    g = df.groupby(SERIES_KEY, sort=False)["y_target"]

    df["y_lag_1"] = g.shift(1)
    df["y_lag_2"] = g.shift(2)
    df["y_lag_3"] = g.shift(3)

    df["rolling_mean_7"] = g.transform(lambda x: x.rolling(7, min_periods=1).mean())
    df["rolling_std_7"] = g.transform(lambda x: x.rolling(7, min_periods=1).std())

    # Fill lag NaNs with per-group median
    group_medians = df.groupby(SERIES_KEY)["y_target"].transform("median")
    for lag_col in ["y_lag_1", "y_lag_2", "y_lag_3"]:
        na_mask = df[lag_col].isna()
        if na_mask.any():
            df.loc[na_mask, lag_col] = group_medians[na_mask]
        # Final fallback: any remaining NaN -> 0
        df[lag_col] = df[lag_col].fillna(0).astype(np.float32)

    # Fill rolling NaNs
    rolling_cols = ["rolling_mean_7", "rolling_std_7"]
    for col in rolling_cols:
        df[col] = df[col].fillna(0).astype(np.float32)

    return df


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def preprocess_data(
    df: pd.DataFrame,
    is_train: bool = True,
    scaler_state: Optional[Dict] = None,
    context_buffer: Optional[pd.DataFrame] = None,
    freq_maps: Optional[Dict] = None,
) -> Tuple[pd.DataFrame, Optional[Dict], Optional[pd.DataFrame], Optional[Dict]]:
    """Preprocess a single chunk of data for model consumption.

    Processing pipeline:
        1. downcast_floats() -- float64 -> float32 to halve memory
        2. Prepend context_buffer for lag continuity across chunk boundaries
        3. Sort by (code, sub_code, horizon, ts_index) for correct groupby order
        4. Drop feature_ce, feature_cf (too many NaNs to interpolate)
        5. encode_categoricals() -- frequency-encode sub_code, sub_category, code;
           pass horizon as ordinal feature
        6. Interpolate missing feature values per (code, sub_code, horizon) group
        7. Sanitize: inf -> NaN -> 0, clip to [-1e10, 1e10]
        8. _incremental_scale() -- Welford's online z-score normalization
        9. _build_lag_features() -- lags and rolling stats per correct group
       10. Slice off context_buffer rows, return only current chunk's rows
       11. Build new context_buffer: last CONTEXT_BUFFER_ROWS rows per series group

    Args:
        df: Raw chunk from parquet. Must have all original columns.
        is_train: True for training data (has y_target), False for test.
        scaler_state: Dict for incremental scaler. None on first call.
        context_buffer: Tail rows from previous chunk for lag continuity.
        freq_maps: Categorical encoding maps from training. None on first call.

    Returns:
        Tuple of:
            - processed_df: Chunk ready for model consumption
            - scaler_state: Updated scaler statistics (pass to next chunk)
            - context_buffer: New buffer for next chunk (last N rows per series)
            - freq_maps: Categorical maps (pass to next chunk and to inference)
    """
    # 1. Downcast floats
    df = downcast_floats(df)

    # 2. Prepend context_buffer for lag continuity
    #    Tag rows so we can reliably separate them after sorting.
    df = df.copy()
    df["_is_current"] = True

    if context_buffer is not None and not context_buffer.empty:
        buf = context_buffer.copy()
        buf["_is_current"] = False
        common_cols = df.columns.intersection(buf.columns)
        combined = pd.concat(
            [buf[common_cols], df[common_cols]], axis=0, ignore_index=True
        )
    else:
        combined = df.copy()

    # Drop duplicate columns if any (defensive)
    combined = combined.loc[:, ~combined.columns.duplicated()]

    # 3. Sort by series key + time
    sort_cols = [c for c in SERIES_KEY + ["ts_index"] if c in combined.columns]
    if sort_cols:
        combined = combined.sort_values(sort_cols).reset_index(drop=True)

    # 4. Drop problematic feature columns
    drop_cols = ["feature_ce", "feature_cf"]
    existing_drop_cols = [c for c in drop_cols if c in combined.columns]
    if existing_drop_cols:
        combined = combined.drop(columns=existing_drop_cols)

    # 5. Encode categoricals
    combined, freq_maps = encode_categoricals(combined, freq_maps=freq_maps, is_train=is_train)

    # 6. Interpolate missing feature values per series group
    features = [c for c in combined.columns if c.startswith("feature_")]
    combined = combined.reset_index(drop=True)

    if features:
        group_cols = [c for c in SERIES_KEY if c in combined.columns]
        if group_cols:
            combined[features] = combined.groupby(group_cols)[features].transform(
                lambda x: x.interpolate(method="linear", limit_direction="both")
            )

    # 7. Sanitize
    if features:
        combined[features] = combined[features].replace([np.inf, -np.inf], np.nan)
        combined[features] = combined[features].fillna(0)
        combined[features] = combined[features].clip(-1e10, 1e10)

    # 8. Incremental scaling
    if features:
        combined, scaler_state = _incremental_scale(
            combined, features, scaler_state, is_train
        )

    # 9. Build lag features (uses SERIES_KEY grouping internally)
    combined = _build_lag_features(combined)

    # 10. Slice off context_buffer rows — return only current chunk
    #     Use the _is_current tag (not positional iloc) because sorting
    #     interleaves buffer and current rows, making iloc unreliable.
    processed_df = combined[combined["_is_current"]].drop(columns=["_is_current"]).copy()

    # 11. Build new context_buffer: last CONTEXT_BUFFER_ROWS per series group
    combined_for_buf = combined.drop(columns=["_is_current"])
    group_cols = [c for c in SERIES_KEY if c in combined_for_buf.columns]
    if group_cols:
        new_buffer = combined_for_buf.groupby(group_cols).tail(CONTEXT_BUFFER_ROWS)
    else:
        new_buffer = combined_for_buf.tail(CONTEXT_BUFFER_ROWS)

    return processed_df, scaler_state, new_buffer, freq_maps
