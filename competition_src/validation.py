
import numpy as np
import pandas as pd
import time
import tracemalloc
from typing import Any
from .config import EXPECTED_SUBMISSION_ROWS

class FeatureValidator:
    def __init__(self) -> None:
        pass

    def check_pipeline_integrity(self, df: pd.DataFrame, dataset_name: str = "Data") -> None:
        print(f"\n[Validation] Checking integrity for {dataset_name}...")

        # 1. NaN/Inf Scan
        print("Scaning for NaNs/Infs...")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if not numeric_cols.empty:
            nan_report = df[numeric_cols].isna().mean()
            # Handle potential object types or mixed types that might throw errors in isinf
            # But select_dtypes(include=[np.number]) should filter those out.
            # Convert to float to be safe if there are ints
            inf_report = df[numeric_cols].astype(float).apply(lambda x: np.isinf(x).mean())

            issues_found = False
            for col in numeric_cols:
                if nan_report[col] > 0:
                    print(f"Warning: Column {col} has {nan_report[col]:.2%} NaNs")
                    if col in ["ts_index", "code", "y_lag_1"]:
                        issues_found = True
                        print(f"CRITICAL: NaNs in {col}!")
                if inf_report[col] > 0:
                    print(f"Warning: Column {col} has {inf_report[col]:.2%} Infs")
                    issues_found = True

            if issues_found:
                if inf_report.sum() > 0:
                    raise ValueError("Found Infs in data! Stopping.")

        # 2. Lag Consistency
        if "y_target" in df.columns and "y_lag_1" in df.columns:
            print("Verifying Lag Consistency...")
            y_shifted = df.groupby("code")["y_target"].shift(1)
            mask = y_shifted.notna()
            # Align indices 
            if not mask.any():
                 print("Lag consistency check skipped (no shiftable data)")
            else:
                matches = np.isclose(df.loc[mask, "y_lag_1"], y_shifted[mask], equal_nan=True)
                if not matches.all():
                    mismatch_idx = df.loc[mask].index[~matches]
                    print(f"CRITICAL: Lag mismatch found at indices: {mismatch_idx[:5]}...")
                    print(df.loc[mismatch_idx[0], ["code", "ts_index", "y_target", "y_lag_1"]])
                    raise ValueError("Lag consistency check failed!")
                print("Lag consistency passed.")

        # 3. Shape Check (Test Set)
        if dataset_name == "Test":
            expected = EXPECTED_SUBMISSION_ROWS
            if len(df) != expected:
                print(f"CRITICAL: Test set rows {len(df)} != expected {expected}")
                raise ValueError("Test set shape mismatch!")
            print("Shape check passed.")

    def detect_data_leakage(self, train_df: pd.DataFrame, val_df: pd.DataFrame) -> None:
        print("\n[Validation] Detecting Data Leakage...")

        for code in train_df["code"].unique():
            if code in val_df["code"].values:
                train_max = train_df[train_df["code"] == code]["ts_index"].max()
                val_min = val_df[val_df["code"] == code]["ts_index"].min()

                if val_min <= train_max:
                    if val_min == train_max:
                        print(f"Warning: Code {code} has val_min == train_max ({val_min}). Duplicate indices?")
                    else:
                        print(f"CRITICAL: Code {code} Leakage! Train Max {train_max} >= Val Min {val_min}")
                        raise ValueError("Temporal Leakage detected!")
        print("Temporal split check passed.")

        print("Checking Feature Correlations...")
        features = [c for c in train_df.columns if c.startswith("feature_")]
        if features and "y_target" in train_df.columns:
            corrs = train_df[features].corrwith(train_df["y_target"]).abs()
            high_corr = corrs[corrs > 0.99]
            if not high_corr.empty:
                print(f"CRITICAL: Suspiciously high correlations found:\n{high_corr}")
                raise ValueError("Potential Feature Leakage detected (>0.99 correlation)!")
        print("Correlation check passed.")

    def stress_test_inference(self, model: Any, sample_X: pd.DataFrame, batch_size: int = 100000) -> None:
        print(f"\n[Validation] Stress Testing Inference ({type(model).__name__})...")
        if len(sample_X) < batch_size:
            if len(sample_X) == 0:
                 print("Stress test skipped (empty sample_X)")
                 return
            repeat = (batch_size // len(sample_X)) + 1
            # Careful with memory if repeat is huge
            sample_X = pd.concat([sample_X] * repeat).iloc[:batch_size]

        print(f"Sample size: {len(sample_X)} rows")
        tracemalloc.start()
        start_time = time.time()
        try:
            _ = model.predict(sample_X)
        except Exception as e:
            print(f"Stress test failed: {e}")
            tracemalloc.stop()
            return

        end_time = time.time()
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        latency = end_time - start_time
        peak_mb = peak / 10**6

        print(f"Peak RAM usage: {peak_mb:.2f} MB")
        if len(sample_X) > 0:
            print(f"Inference Time: {latency:.4f} sec ({latency/len(sample_X)*1000:.4f} ms/row)")

        if peak_mb > 10000:
            print("Warning: High Memory Usage!")
