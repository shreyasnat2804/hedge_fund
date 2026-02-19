
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


def _get_feature_cols(df: pd.DataFrame) -> List[str]:
    """Return the list of feature columns used for model input."""
    encoded_cols = [
        "horizon_ord", "sub_code_freq", "sub_category_freq", "code_freq",
    ]
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    extra = [c for c in encoded_cols if c in df.columns]
    return feature_cols + extra


def _preprocess_simple(df, freq_maps=None, is_train=True):
    """Simple preprocessing for per-code / global pipeline. No z-score scaling.

    Steps: downcast float64->float32 first (halves memory), drop
    feature_ce/cf, frequency-encode categoricals, fillna(0), clip.
    Modifies df in-place to avoid doubling memory.
    """
    # Downcast FIRST to halve memory before any other operations
    float64_cols = df.select_dtypes(include=["float64"]).columns
    if len(float64_cols) > 0:
        df[float64_cols] = df[float64_cols].astype(np.float32)

    drop_cols = [c for c in ["feature_ce", "feature_cf"] if c in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    cat_cols = ["code", "sub_code", "sub_category"]
    if is_train:
        if freq_maps is None:
            freq_maps = {}
        for col in cat_cols:
            if col in df.columns:
                freq_maps[col] = df[col].value_counts(normalize=True).to_dict()

    if freq_maps:
        for col in cat_cols:
            if col in df.columns and col in freq_maps:
                df[f"{col}_freq"] = df[col].map(freq_maps[col]).fillna(0).astype(np.float32)

    if "horizon" in df.columns:
        df["horizon_ord"] = df["horizon"].astype(np.float32)

    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0)
    df[feature_cols] = df[feature_cols].clip(-1e10, 1e10)

    # --- Row-level aggregate features (leakage-free, order-independent) ---
    feat_mat = df[feature_cols].values  # float32, already fillna/clipped
    df["feature_row_mean"]  = feat_mat.mean(axis=1).astype(np.float32)
    df["feature_row_std"]   = feat_mat.std(axis=1).astype(np.float32)
    df["feature_row_min"]   = feat_mat.min(axis=1).astype(np.float32)
    df["feature_row_max"]   = feat_mat.max(axis=1).astype(np.float32)
    df["feature_row_range"] = (feat_mat.max(axis=1) - feat_mat.min(axis=1)).astype(np.float32)

    # --- Temporal features ---
    if "ts_index" in df.columns:
        # Absolute time position (consistent across train and test, max ts=4376)
        df["feature_ts_norm"] = (df["ts_index"].astype(np.float32) / 4376.0)

        # Cross-sectional features: rank and z-score vs peers at same ts_index
        cs_grp = df.groupby("ts_index")["feature_row_mean"]
        df["feature_cs_rank"] = cs_grp.rank(pct=True).astype(np.float32)
        cs_mean = cs_grp.transform("mean").astype(np.float32)
        cs_std = cs_grp.transform("std").fillna(1.0).clip(lower=1e-6).astype(np.float32)
        df["feature_cs_zscore"] = ((df["feature_row_mean"] - cs_mean) / cs_std).clip(-5, 5).astype(np.float32)

        # Per-series rolling features (true temporal: group by sub_code + horizon)
        group_cols = [c for c in ["sub_code", "horizon"] if c in df.columns]
        if group_cols:
            df = df.sort_values(group_cols + ["ts_index"]).reset_index(drop=True)
            grp = df.groupby(group_cols, sort=False)

            rm_g = grp["feature_row_mean"]
            df["feature_rm_roll5"]  = rm_g.transform(lambda x: x.rolling(5, min_periods=1).mean()).astype(np.float32)
            df["feature_rm_roll20"] = rm_g.transform(lambda x: x.rolling(20, min_periods=1).mean()).astype(np.float32)
            df["feature_rm_std20"]  = rm_g.transform(lambda x: x.rolling(20, min_periods=1).std().fillna(0)).astype(np.float32)
            df["feature_rm_diff1"]  = rm_g.transform(lambda x: x.diff(1).fillna(0)).astype(np.float32)

            rs_g = grp["feature_row_std"]
            df["feature_rs_roll10"] = rs_g.transform(lambda x: x.rolling(10, min_periods=1).mean()).astype(np.float32)
        else:
            # Fallback: cross-sectional rolling (when group cols unavailable)
            df = df.sort_values("ts_index").reset_index(drop=True)
            rm = df["feature_row_mean"]
            df["feature_rm_roll5"]  = rm.rolling(5, min_periods=1).mean().astype(np.float32)
            df["feature_rm_roll20"] = rm.rolling(20, min_periods=1).mean().astype(np.float32)
            df["feature_rm_std20"]  = rm.rolling(20, min_periods=1).std().fillna(0).astype(np.float32)
            df["feature_rm_diff1"]  = rm.diff(1).fillna(0).astype(np.float32)
            rs = df["feature_row_std"]
            df["feature_rs_roll10"] = rs.rolling(10, min_periods=1).mean().astype(np.float32)

    return df, freq_maps
