
import sys
import time
import gc
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from tqdm.auto import tqdm
import argparse
import matplotlib.pyplot as plt
from typing import Any, Dict, List, Optional

from .utils import setup_output, print_ram_usage
from .metrics import weighted_rmse_score
from .features import preprocess_data, limit_df
from .models import build_models, select_models, build_voting_regressor
from .config import (
    HEAVY_MODELS, SGD_MODELS, TREE_MODELS, RESERVOIR_SIZE,
    VAL_TS_CUTOFF_FRAC, EXPECTED_SUBMISSION_ROWS,
)
from .features import load_code_data, get_unique_codes, get_unique_code_horizons
from .metrics import verify_submission_df


def _unscale_features(df: pd.DataFrame, scaler_state: Optional[Dict]) -> pd.DataFrame:
    """Reverse z-score on feature_* columns so tree models see raw values."""
    cols = [c for c in df.columns if c.startswith("feature_")]
    if not cols or scaler_state is None or scaler_state["count"] == 0:
        return df
    std = np.sqrt(scaler_state["var"] + 1e-8)
    mean = scaler_state["mean"]
    df = df.copy()
    df[cols] = (df[cols].values.astype(np.float64) * std + mean).astype(np.float32)
    return df


def log_model_stats(name: str, start_time: float, mem_current: int, mem_peak: int) -> None:
    elapsed = time.time() - start_time
    print(f"[Timing] {name}: {elapsed:.2f}s")
    print(f"[Memory] {name}: current={mem_current/1e6:.2f}MB peak={mem_peak/1e6:.2f}MB")


# ---------------------------------------------------------------------------
# Sliding window replaces uniform reservoir sampling
# ---------------------------------------------------------------------------

def _sliding_window_update(
    window: Optional[pd.DataFrame],
    new_rows: pd.DataFrame,
    max_size: int,
) -> pd.DataFrame:
    """Keep the most recent max_size rows seen so far.

    Unlike reservoir sampling (uniform random), this guarantees the training
    data for tree/boosting models is always the rows closest in time to the
    test period. For financial time-series where recent data is more
    predictive, this is strictly better than uniform sampling.
    """
    if window is None or len(window) == 0:
        return new_rows.tail(max_size).reset_index(drop=True)
    combined = pd.concat([window, new_rows], ignore_index=True)
    return combined.tail(max_size).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Feature column list builder
# ---------------------------------------------------------------------------

def _get_feature_cols(df: pd.DataFrame) -> List[str]:
    """Return the list of feature columns used for model input."""
    encoded_cols = [
        "horizon_ord", "sub_code_freq", "sub_category_freq", "code_freq",
    ]
    feature_cols = [c for c in df.columns if c.startswith("feature_")]
    extra = [c for c in encoded_cols if c in df.columns]
    return feature_cols + extra


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    verbose = getattr(args, "verbose", True)
    log_file = getattr(args, "log_file", "logs/log.txt")
    base_dir = getattr(args, "base_dir", None)

    original_stdout, original_stderr, log_handle = (None, None, None)

    try:
        root = Path(base_dir) if base_dir else Path.cwd()
        log_path = root / log_file

        original_stdout, original_stderr, log_handle = setup_output(str(log_path), verbose)

        train_parquet = root / "train.parquet"
        test_parquet = root / "test.parquet"

        if not train_parquet.exists() or not test_parquet.exists():
            print(f"Data files not found in {root}.")
            return

        # -----------------------------------------------------------------
        # PHASE 1: INITIALIZE MODELS
        # -----------------------------------------------------------------
        models = build_models()
        models = select_models(models, args)
        model_names = list(models.keys())
        print(f"Models: {model_names}")

        # Categorize: SGD streams via partial_fit; everything else uses reservoir
        sgd_models = [n for n in models if n in SGD_MODELS]
        reservoir_models = [n for n in models if n in TREE_MODELS + HEAVY_MODELS]

        print(f"  SGD (streaming): {sgd_models}")
        print(f"  Reservoir (batch): {reservoir_models}")

        # -----------------------------------------------------------------
        # PHASE 2: STREAMING PASS
        #   - SGD partial_fit on each chunk's train split
        #   - Sliding window accumulates train rows for reservoir models
        #   - Val rows (ts_index >= cutoff) accumulated for later scoring
        # -----------------------------------------------------------------
        scaler_state = None
        context_buffer = None
        freq_maps = None

        # Global temporal validation cutoff
        ts_cutoff = int(3601 * VAL_TS_CUTOFF_FRAC)  # 3061
        print(f"Validation cutoff: ts_index >= {ts_cutoff}")

        val_stats = {name: {"num": 0.0, "den": 0.0} for name in models}
        val_buffer_dir = root / "models" / "_val_buffer"
        # Clean stale data from interrupted previous runs
        if val_buffer_dir.exists():
            import shutil
            shutil.rmtree(val_buffer_dir)
        val_buffer_dir.mkdir(parents=True, exist_ok=True)
        val_buffer_counts = {name: 0 for name in models}

        reservoir = None
        reservoir_size = RESERVOIR_SIZE
        if getattr(args, "debug", False):
            reservoir_size = min(reservoir_size, 50_000)

        chunk_size = getattr(args, "rows_per_chunk", 200_000)
        if getattr(args, "debug", False):
            chunk_size = min(chunk_size, 10_000)

        parquet_file = pq.ParquetFile(train_parquet)
        total_rows = parquet_file.metadata.num_rows
        estimated_chunks = (total_rows // chunk_size) + 1
        chunks_per_run = getattr(args, "chunks_per_run", None)
        if chunks_per_run:
            estimated_chunks = min(estimated_chunks, chunks_per_run)

        iteration = 0
        train_start = time.time()

        pbar = tqdm(
            parquet_file.iter_batches(batch_size=chunk_size),
            total=estimated_chunks, desc="Training", unit="chunk",
        )

        for batch in pbar:
            if chunks_per_run and iteration >= chunks_per_run:
                break

            chunk_df = batch.to_pandas()
            chunk_df = limit_df(chunk_df, args)

            if chunk_df.empty:
                continue

            # Preprocess with new 4-return signature
            chunk_df, scaler_state, context_buffer, freq_maps = preprocess_data(
                chunk_df, is_train=True,
                scaler_state=scaler_state,
                context_buffer=context_buffer,
                freq_maps=freq_maps,
            )

            features = _get_feature_cols(chunk_df)
            target = "y_target"
            weight_col = "weight"

            # Global temporal split
            train_mask = chunk_df["ts_index"] < ts_cutoff
            val_mask = ~train_mask

            train_chunk = chunk_df[train_mask]
            val_chunk = chunk_df[val_mask]

            # --- Train split ---
            if not train_chunk.empty:
                min_ts = train_chunk["ts_index"].min()
                max_ts = train_chunk["ts_index"].max()
                diff = max_ts - min_ts
                if diff > 0:
                    time_factor = (train_chunk["ts_index"] - min_ts) / diff
                else:
                    time_factor = 0.0
                multiplier = 1.0 + (2.0 * time_factor)
                train_chunk = train_chunk.copy()
                train_chunk["weight_time"] = train_chunk[weight_col] * multiplier

                X_train = train_chunk[features]
                y_train = train_chunk[target]
                w_train = train_chunk["weight_time"]

                # SGD: partial_fit on this chunk
                for name in sgd_models:
                    models[name].partial_fit(X_train, y_train, sample_weight=w_train)

                # Sliding window: accumulate train rows for reservoir models
                # Un-scale feature_* columns so tree models see consistent raw values
                if reservoir_models:
                    reservoir_cols = features + [target, weight_col, "ts_index"]
                    reservoir_cols = [c for c in reservoir_cols if c in train_chunk.columns]
                    unscaled_train = _unscale_features(train_chunk, scaler_state)
                    reservoir = _sliding_window_update(
                        reservoir, unscaled_train[reservoir_cols], reservoir_size
                    )
                    del unscaled_train

            # --- Val split: score SGD models now, save data for later ---
            if not val_chunk.empty:
                X_val = val_chunk[features]
                y_val = val_chunk[target]
                w_val = val_chunk[weight_col]
                ts_val = val_chunk["ts_index"].values

                for name in sgd_models:
                    try:
                        preds = models[name].predict(X_val)
                    except Exception:
                        preds = np.zeros(len(X_val))

                    diff_sq = (y_val.values - preds) ** 2
                    val_stats[name]["num"] += np.sum(w_val.values * diff_sq)
                    val_stats[name]["den"] += np.sum(w_val.values * (y_val.values ** 2))

                    # Save sample for plotting
                    mask = np.random.rand(len(preds)) < 0.1
                    if mask.any():
                        batch_data = np.column_stack((ts_val[mask], y_val.values[mask], preds[mask]))
                        buf_path = val_buffer_dir / f"{name}_{val_buffer_counts[name]}.npy"
                        np.save(buf_path, batch_data)
                        val_buffer_counts[name] += 1

                # Save val features/targets for scoring reservoir models after Phase 3
                # Un-scale so tree models see consistent raw features
                val_save_cols = features + [target, weight_col, "ts_index"]
                val_save_cols = [c for c in val_save_cols if c in val_chunk.columns]
                val_path = val_buffer_dir / f"_val_data_{iteration}.npy"
                unscaled_val = _unscale_features(val_chunk, scaler_state)
                np.save(val_path, unscaled_val[val_save_cols].values)
                del unscaled_val
                # Save column names once
                if iteration == 0 or not (val_buffer_dir / "_val_columns.npy").exists():
                    np.save(val_buffer_dir / "_val_columns.npy", np.array(val_save_cols))

            iteration += 1
            pbar.set_postfix(
                reservoir=len(reservoir) if reservoir is not None else 0,
                sgd_fitted=iteration,
            )

            # Memory cleanup
            del train_chunk, val_chunk, chunk_df
            gc.collect()

        train_elapsed = time.time() - train_start
        print(f"Streaming pass complete ({train_elapsed:.0f}s, {iteration} chunks)")
        print_ram_usage()

        # -----------------------------------------------------------------
        # PHASE 3: RESERVOIR MODEL TRAINING + VOTING REGRESSOR
        # -----------------------------------------------------------------
        if reservoir_models and reservoir is not None and len(reservoir) > 0:
            print(f"\nFitting reservoir models on {len(reservoir)} rows...")

            features = _get_feature_cols(reservoir)

            min_ts = reservoir["ts_index"].min()
            max_ts = reservoir["ts_index"].max()
            diff = max_ts - min_ts
            time_factor = (reservoir["ts_index"] - min_ts) / diff if diff > 0 else 0.0
            multiplier = 1.0 + (2.0 * time_factor)

            X_res = reservoir[features]
            y_res = reservoir["y_target"]
            w_res = reservoir["weight"] * multiplier

            for name in reservoir_models:
                t0 = time.time()
                print(f"  {name}...", end=" ", flush=True)
                model = models[name]
                try:
                    model.fit(X_res, y_res, sample_weight=w_res)
                except TypeError:
                    model.fit(X_res, y_res)
                except Exception as e:
                    print(f"FAILED: {e}")
                    continue
                print(f"done ({time.time()-t0:.0f}s)")

            del X_res, y_res, w_res
            gc.collect()
        elif reservoir_models:
            print("[Warn] No reservoir data — reservoir models not trained.")

        # Build VotingRegressor
        want_voter = "VotingRegressor" in model_names or (
            hasattr(args, "models") and args.models and "VotingRegressor" in args.models
        )
        if want_voter:
            print("Building VotingRegressor...", end=" ", flush=True)
            if reservoir is not None and len(reservoir) > 0:
                features = _get_feature_cols(reservoir)
                fit_sample = reservoir.sample(n=min(1000, len(reservoir)), random_state=42)
                voter = build_voting_regressor(
                    models, fit_sample[features], fit_sample["y_target"],
                    sample_weight=fit_sample["weight"],
                )
                del fit_sample
            else:
                voter = None
            if voter is not None:
                models["VotingRegressor"] = voter
                print(f"done ({len(voter.estimators_)} estimators)")
                if "VotingRegressor" not in val_stats:
                    val_stats["VotingRegressor"] = {"num": 0.0, "den": 0.0}
                    val_buffer_counts["VotingRegressor"] = 0
            else:
                print("FAILED (no fitted components or no data)")
                models.pop("VotingRegressor", None)

        # Free reservoir
        del reservoir
        gc.collect()

        # -----------------------------------------------------------------
        # PHASE 4: INFERENCE  (run first so submission.csv is always written)
        # -----------------------------------------------------------------
        test_file = pq.ParquetFile(test_parquet)
        test_total_rows = test_file.metadata.num_rows
        test_estimated_chunks = (test_total_rows // chunk_size) + 1

        # Reset context_buffer for test streaming (use fresh buffer)
        test_context_buffer = None

        sub_handles = {}
        for name in models:
            p = root / "models" / name / "submission.csv"
            p.parent.mkdir(parents=True, exist_ok=True)
            f = open(p, "w")
            f.write("id,prediction\n")
            sub_handles[name] = f

        test_pbar = tqdm(
            test_file.iter_batches(batch_size=chunk_size),
            total=test_estimated_chunks, desc="Inference", unit="chunk",
        )

        try:
            for batch in test_pbar:
                test_chunk = batch.to_pandas()

                # Preprocess with frozen scaler_state and freq_maps from training
                test_chunk, _, test_context_buffer, _ = preprocess_data(
                    test_chunk, is_train=False,
                    scaler_state=scaler_state,
                    context_buffer=test_context_buffer,
                    freq_maps=freq_maps,
                )

                if test_chunk.empty:
                    continue

                features = _get_feature_cols(test_chunk)
                ids = test_chunk["id"] if "id" in test_chunk.columns else test_chunk.index
                unscaled_test = _unscale_features(test_chunk, scaler_state)

                for name, model in models.items():
                    # SGD models were trained on scaled features; tree models on raw
                    X_pred = test_chunk[features] if name in sgd_models else unscaled_test[features]
                    try:
                        preds = model.predict(X_pred)
                    except Exception:
                        preds = np.zeros(len(test_chunk))

                    if hasattr(preds, "values"):
                        preds = preds.values

                    for i, pred in zip(ids, preds):
                        sub_handles[name].write(f"{i},{pred}\n")

        finally:
            for f in sub_handles.values():
                f.close()

        # Verify submission files
        from .metrics import verify_submission_df
        from .config import EXPECTED_SUBMISSION_ROWS
        print("\nVerifying submissions...")
        for name in models:
            sub_path = root / "models" / name / "submission.csv"
            sub_df = pd.read_csv(sub_path)
            try:
                verify_submission_df(sub_df, EXPECTED_SUBMISSION_ROWS)
                print(f"  {name}: OK ({len(sub_df)} rows, {sub_df['id'].nunique()} unique IDs)")
            except ValueError as e:
                print(f"  {name}: FAILED — {e}")
            del sub_df

        print("Submission files written.")

        # -----------------------------------------------------------------
        # PHASE 5: VALIDATION — score reservoir models on saved val data
        # -----------------------------------------------------------------
        print("\nScoring models on validation set...")

        # Load saved val data
        val_cols_path = val_buffer_dir / "_val_columns.npy"
        if val_cols_path.exists():
            val_col_names = list(np.load(val_cols_path, allow_pickle=True))
            val_data_parts = []
            for vi in range(iteration):
                vp = val_buffer_dir / f"_val_data_{vi}.npy"
                if vp.exists():
                    val_data_parts.append(np.load(vp))

            if val_data_parts:
                all_val = np.vstack(val_data_parts)
                val_df = pd.DataFrame(all_val, columns=val_col_names)
                del all_val, val_data_parts

                features = _get_feature_cols(val_df)
                X_val_all = val_df[features]
                y_val_all = val_df["y_target"].values
                w_val_all = val_df["weight"].values
                ts_val_all = val_df["ts_index"].values

                # Score reservoir models + VotingRegressor on full val set
                models_to_score = reservoir_models[:]
                if "VotingRegressor" in models:
                    models_to_score.append("VotingRegressor")

                for name in models_to_score:
                    if name not in models:
                        continue
                    try:
                        preds = models[name].predict(X_val_all)
                    except Exception as e:
                        print(f"  {name}: predict failed ({e})")
                        preds = np.zeros(len(X_val_all))

                    diff_sq = (y_val_all - preds) ** 2
                    val_stats[name]["num"] += np.sum(w_val_all * diff_sq)
                    val_stats[name]["den"] += np.sum(w_val_all * (y_val_all ** 2))

                    # Save sample for plotting
                    mask = np.random.rand(len(preds)) < 0.1
                    if mask.any():
                        batch_data = np.column_stack((
                            ts_val_all[mask], y_val_all[mask], preds[mask]
                        ))
                        buf_path = val_buffer_dir / f"{name}_{val_buffer_counts.get(name, 0)}.npy"
                        np.save(buf_path, batch_data)
                        val_buffer_counts[name] = val_buffer_counts.get(name, 0) + 1

                del val_df, X_val_all, y_val_all, w_val_all, ts_val_all
                gc.collect()

        # Print scores and save results
        print("\nScores:")
        for name in models:
            num = val_stats.get(name, {}).get("num", 0.0)
            den = val_stats.get(name, {}).get("den", 0.0)
            if den > 0:
                ratio = num / den
                val = 1.0 - np.clip(ratio, 0.0, 1.0)
                final_score = np.sqrt(val)
            else:
                final_score = 0.0
            print(f"  {name}: {final_score:.6f}")

            model_dir = root / "models" / name
            model_dir.mkdir(parents=True, exist_ok=True)
            from datetime import datetime, timezone, timedelta
            central = timezone(timedelta(hours=-6))
            timestamp = datetime.now(central).strftime("%Y-%m-%d %H:%M:%S CT")
            (model_dir / "meta.txt").write_text(
                f"score: {final_score}\nrun_at: {timestamp}\n"
            )

            # Plotting
            buf_count = val_buffer_counts.get(name, 0)
            if buf_count > 0:
                try:
                    data_parts = []
                    for bi in range(buf_count):
                        buf_path = val_buffer_dir / f"{name}_{bi}.npy"
                        if buf_path.exists():
                            data_parts.append(np.load(buf_path))
                    if data_parts:
                        all_data = np.vstack(data_parts)

                        if len(all_data) > 100000:
                            idx = np.random.choice(len(all_data), 100000, replace=False)
                            all_data = all_data[idx]

                        sort_idx = np.argsort(all_data[:, 0])
                        all_data = all_data[sort_idx]

                        plt.figure(figsize=(14, 5))
                        plt.plot(all_data[:, 0], all_data[:, 1], color="#1f77b4",
                                 alpha=0.8, linewidth=0.6, label="Ground Truth")
                        plt.plot(all_data[:, 0], all_data[:, 2], color="#d62728",
                                 alpha=0.8, linewidth=0.6, label="Prediction")

                        plt.title(f"Validation: {name} (Score: {final_score:.4f})")
                        plt.xlabel("ts_index")
                        plt.ylabel("y_target")
                        plt.legend()
                        plt.tight_layout()
                        plt.savefig(model_dir / "val.png", dpi=150)
                        plt.close()
                        del all_data, data_parts
                except Exception as e:
                    print(f"Failed to plot for {name}: {e}")

        # Clean up val buffer files
        try:
            import shutil
            shutil.rmtree(val_buffer_dir)
        except Exception:
            pass

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Pipeline failed: {e}")
    finally:
        if original_stdout is not None:
            sys.stdout = original_stdout
        if original_stderr is not None:
            sys.stderr = original_stderr
        if log_handle:
            log_handle.close()


def run_pipeline_per_model(args: argparse.Namespace) -> None:
    """Run the full pipeline one model at a time. Each model is fully
    completed before the next one starts, so partial results survive
    Colab crashes. VotingRegressor is always run last.
    """
    import copy

    requested = [m.strip() for m in args.models.split(",") if m.strip()]

    # VotingRegressor must come last
    ordered = [m for m in requested if m != "VotingRegressor"]
    if "VotingRegressor" in requested:
        ordered.append("VotingRegressor")

    total = len(ordered)
    pipeline_start = time.time()

    for idx, model_name in enumerate(ordered, 1):
        print(f"\n{'='*60}")
        print(f"  [{idx}/{total}] {model_name}")
        print(f"{'='*60}\n")

        model_args = copy.copy(args)
        if model_name == "VotingRegressor":
            # VotingRegressor needs component models trained first
            components = ["HistGradientBoosting", "XGBoost", "LightGBM", "CatBoost"]
            model_args.models = ",".join(components) + ",VotingRegressor"
        else:
            model_args.models = model_name

        model_start = time.time()
        run_pipeline(model_args)
        gc.collect()

        elapsed = time.time() - model_start
        total_elapsed = time.time() - pipeline_start
        remaining = total - idx
        avg_per_model = total_elapsed / idx
        eta = avg_per_model * remaining

        print(f"  Done: {model_name} ({elapsed:.0f}s)")
        if remaining > 0:
            print(f"  Progress: {idx}/{total} models | ETA: ~{eta/60:.0f}min for remaining {remaining}")


# ---------------------------------------------------------------------------
# Per-code pipeline
# ---------------------------------------------------------------------------

def run_pipeline_per_code(args: argparse.Namespace) -> None:
    """Train independent models per code and merge predictions.

    For each code:
        1. Load train rows for this code (PyArrow filtered read)
        2. Preprocess (features, scaling, lags — all scoped to this code)
        3. Temporal split: ts_index < cutoff -> train, >= cutoff -> val
        4. Fit models on train split (no streaming needed — data fits in memory)
        5. Score on val split
        6. Load test rows for this code
        7. Predict and write partial submission

    After all codes:
        8. Concatenate partial submissions -> final submission.csv
        9. Verify row count = EXPECTED_SUBMISSION_ROWS

    Memory management:
        - Only one code's data is in memory at a time
        - del + gc.collect() between codes
        - Peak RAM: ~200MB (largest code) + ~500MB (model) = ~700MB
    """
    verbose = getattr(args, "verbose", True)
    log_file = getattr(args, "log_file", "logs/log.txt")
    base_dir = getattr(args, "base_dir", None)

    original_stdout, original_stderr, log_handle = (None, None, None)

    try:
        root = Path(base_dir) if base_dir else Path.cwd()
        log_path = root / log_file

        original_stdout, original_stderr, log_handle = setup_output(str(log_path), verbose)

        train_parquet = root / "train.parquet"
        test_parquet = root / "test.parquet"

        if not train_parquet.exists() or not test_parquet.exists():
            print(f"Data files not found in {root}.")
            return

        # =================================================================
        # PHASE 1: DISCOVER GROUPS & INITIALIZE
        # =================================================================
        grouping = getattr(args, "grouping", "code")

        if grouping == "code_horizon":
            groups = get_unique_code_horizons(train_parquet)  # [(code, horizon), ...]
        else:
            groups = [(c, None) for c in get_unique_codes(train_parquet)]

        if getattr(args, "debug", False):
            max_codes = getattr(args, "max_codes", None) or 20
            groups = groups[:max_codes]

        # Determine which model types to use (just to get names)
        models_template = build_models()
        models_template = select_models(models_template, args)
        model_names = list(models_template.keys())
        del models_template

        sgd_names = set(n for n in model_names if n in SGD_MODELS)

        group_label = "code_horizon" if grouping == "code_horizon" else "code"
        print(f"Per-{group_label} pipeline: {len(groups)} groups")
        print(f"Models per group: {model_names}")

        # Global temporal validation cutoff
        ts_cutoff = int(3601 * VAL_TS_CUTOFF_FRAC)  # 3061
        print(f"Validation cutoff: ts_index >= {ts_cutoff}")

        # Accumulators across codes
        val_stats = {name: {"num": 0.0, "den": 0.0} for name in model_names}
        partial_submissions = {name: [] for name in model_names}
        val_plot_data = {name: [] for name in model_names}

        pipeline_start = time.time()

        # =================================================================
        # PHASE 2: PER-GROUP LOOP
        # =================================================================
        for group_idx, (code, horizon) in enumerate(groups):
            group_start = time.time()
            group_tag = f"{code}_h{horizon}" if horizon is not None else code
            print(f"\n--- [{group_idx+1}/{len(groups)}] {group_tag} ---")

            # ----- 1. LOAD -----
            df_all = load_code_data(train_parquet, code, horizon=horizon)
            print(f"  Total rows: {len(df_all):,}")

            if df_all.empty:
                print(f"  Skipping {group_tag}: no train data")
                continue

            # ----- 2. SPLIT FIRST (on raw data, before any preprocessing) -----
            train_mask = df_all["ts_index"] < ts_cutoff
            df_train_raw = df_all[train_mask].copy()
            df_val_raw = df_all[~train_mask].copy()
            del df_all

            print(f"  Train split: {len(df_train_raw):,} | Val split: {len(df_val_raw):,}")

            if df_train_raw.empty:
                print(f"  Skipping {group_tag}: no train rows before cutoff")
                del df_train_raw, df_val_raw
                gc.collect()
                continue

            # ----- 3. PREPROCESS (scaler/freq learned from train only) -----
            train_split, scaler_state, _, freq_maps = preprocess_data(
                df_train_raw, is_train=True,
                scaler_state=None,
                context_buffer=None,
                freq_maps=None,
            )
            del df_train_raw

            # Leakage guard: verify no future data leaked into train
            assert train_split["ts_index"].max() < ts_cutoff, \
                f"Leakage: train contains rows at ts_index >= {ts_cutoff}"

            if not df_val_raw.empty:
                val_split, _, _, _ = preprocess_data(
                    df_val_raw, is_train=False,
                    scaler_state=scaler_state,
                    context_buffer=None,
                    freq_maps=freq_maps,
                )
            else:
                val_split = df_val_raw
            del df_val_raw

            # ----- 4. BUILD FRESH MODELS & TRAIN -----
            models = build_models()
            models = select_models(models, args)

            features = _get_feature_cols(train_split)
            target = "y_target"
            weight_col = "weight"

            # Time-weighted sample weights
            min_ts = train_split["ts_index"].min()
            max_ts = train_split["ts_index"].max()
            ts_range = max_ts - min_ts
            if ts_range > 0:
                time_factor = (train_split["ts_index"] - min_ts) / ts_range
            else:
                time_factor = 0.0
            multiplier = 1.0 + (2.0 * time_factor)

            train_split = train_split.copy()
            train_split["weight_time"] = train_split[weight_col] * multiplier

            # Unscaled features for tree models
            unscaled_train = _unscale_features(train_split, scaler_state)

            y_train = train_split[target]
            w_train = train_split["weight_time"]

            for name in model_names:
                if name == "VotingRegressor":
                    continue
                t0 = time.time()
                X_fit = train_split[features] if name in sgd_names else unscaled_train[features]
                try:
                    models[name].fit(X_fit, y_train, sample_weight=w_train)
                except TypeError:
                    models[name].fit(X_fit, y_train)
                except Exception as e:
                    print(f"  {name}: FAILED ({e})")
                    continue
                print(f"  {name}: trained ({time.time()-t0:.1f}s)")

            # Build VotingRegressor if requested
            if "VotingRegressor" in model_names:
                voter = build_voting_regressor(
                    models, unscaled_train[features], y_train,
                    sample_weight=w_train,
                )
                if voter is not None:
                    models["VotingRegressor"] = voter
                    print(f"  VotingRegressor: built ({len(voter.estimators_)} estimators)")

            del unscaled_train
            gc.collect()

            # ----- 5. VALIDATE -----
            if not val_split.empty:
                unscaled_val = _unscale_features(val_split, scaler_state)
                y_val = val_split[target].values
                w_val = val_split[weight_col].values
                ts_val = val_split["ts_index"].values

                for name in model_names:
                    if name not in models:
                        continue
                    X_pred = val_split[features] if name in sgd_names else unscaled_val[features]
                    try:
                        preds = models[name].predict(X_pred)
                    except Exception:
                        preds = np.zeros(len(val_split))

                    if hasattr(preds, "values"):
                        preds = preds.values

                    # Accumulate global weighted RMSE components
                    diff_sq = (y_val - preds) ** 2
                    val_stats[name]["num"] += np.sum(w_val * diff_sq)
                    val_stats[name]["den"] += np.sum(w_val * (y_val ** 2))

                    # Per-code score
                    code_den = np.sum(w_val * (y_val ** 2))
                    if code_den > 0:
                        code_score = np.sqrt(1.0 - np.clip(
                            np.sum(w_val * diff_sq) / code_den, 0.0, 1.0
                        ))
                    else:
                        code_score = 0.0

                    # Save per-group meta
                    group_dir = root / "models" / name / f"per_{group_label}"
                    group_dir.mkdir(parents=True, exist_ok=True)
                    (group_dir / f"{group_tag}_meta.txt").write_text(
                        f"score: {code_score:.6f}\n"
                    )

                    # Sample for plotting
                    mask = np.random.rand(len(preds)) < 0.1
                    if mask.any():
                        val_plot_data[name].append(
                            np.column_stack((ts_val[mask], y_val[mask], preds[mask]))
                        )

                del unscaled_val

            # ----- 6. PREDICT TEST -----
            df_test = load_code_data(test_parquet, code, horizon=horizon)
            if not df_test.empty:
                df_test, _, _, _ = preprocess_data(
                    df_test, is_train=False,
                    scaler_state=scaler_state,
                    context_buffer=None,
                    freq_maps=freq_maps,
                )

                test_features = _get_feature_cols(df_test)

                # Leakage guard: feature parity between train and test
                train_feats = set(features)
                test_feats = set(test_features)
                train_only = train_feats - test_feats
                if train_only:
                    raise ValueError(f"Features in train but not test: {train_only}")

                ids = df_test["id"].values if "id" in df_test.columns else df_test.index.values
                unscaled_test = _unscale_features(df_test, scaler_state)

                for name in model_names:
                    if name not in models:
                        continue
                    X_pred = df_test[test_features] if name in sgd_names else unscaled_test[test_features]
                    try:
                        preds = models[name].predict(X_pred)
                    except Exception:
                        preds = np.zeros(len(df_test))

                    if hasattr(preds, "values"):
                        preds = preds.values

                    partial_submissions[name].append(
                        pd.DataFrame({"id": ids, "prediction": preds})
                    )

                del unscaled_test

            # ----- 7. CLEANUP -----
            elapsed = time.time() - group_start
            print(f"  {group_tag} done ({elapsed:.1f}s)")
            print_ram_usage()

            del train_split, val_split, df_test, models
            gc.collect()

        # =================================================================
        # PHASE 3: MERGE SUBMISSIONS & SAVE RESULTS
        # =================================================================
        print(f"\n{'='*60}")
        print("Merging submissions and saving results...")
        print(f"{'='*60}")

        for name in model_names:
            if not partial_submissions[name]:
                print(f"  {name}: no predictions")
                continue

            merged = pd.concat(partial_submissions[name], ignore_index=True)

            model_dir = root / "models" / name
            model_dir.mkdir(parents=True, exist_ok=True)
            merged.to_csv(model_dir / "submission.csv", index=False)

            try:
                verify_submission_df(merged, EXPECTED_SUBMISSION_ROWS)
                print(f"  {name}: OK ({len(merged)} rows, {merged['id'].nunique()} unique IDs)")
            except ValueError as e:
                print(f"  {name}: WARN — {e}")

            del merged

        # Compute and save overall scores + plots
        print("\nScores:")
        for name in model_names:
            num = val_stats[name]["num"]
            den = val_stats[name]["den"]
            if den > 0:
                final_score = np.sqrt(1.0 - np.clip(num / den, 0.0, 1.0))
            else:
                final_score = 0.0
            print(f"  {name}: {final_score:.6f}")

            model_dir = root / "models" / name
            model_dir.mkdir(parents=True, exist_ok=True)
            from datetime import datetime, timezone, timedelta
            central = timezone(timedelta(hours=-6))
            timestamp = datetime.now(central).strftime("%Y-%m-%d %H:%M:%S CT")
            (model_dir / "meta.txt").write_text(
                f"score: {final_score}\nrun_at: {timestamp}\n"
            )

            # Plot
            if val_plot_data[name]:
                try:
                    all_data = np.vstack(val_plot_data[name])
                    if len(all_data) > 100_000:
                        idx = np.random.choice(len(all_data), 100_000, replace=False)
                        all_data = all_data[idx]
                    sort_idx = np.argsort(all_data[:, 0])
                    all_data = all_data[sort_idx]

                    plt.figure(figsize=(14, 5))
                    plt.plot(all_data[:, 0], all_data[:, 1], color="#1f77b4",
                             alpha=0.8, linewidth=0.6, label="Ground Truth")
                    plt.plot(all_data[:, 0], all_data[:, 2], color="#d62728",
                             alpha=0.8, linewidth=0.6, label="Prediction")
                    plt.title(f"Validation: {name} — Per-{group_label} (Score: {final_score:.4f})")
                    plt.xlabel("ts_index")
                    plt.ylabel("y_target")
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(model_dir / "val.png", dpi=150)
                    plt.close()
                    del all_data
                except Exception as e:
                    print(f"  Failed to plot for {name}: {e}")

        total_elapsed = time.time() - pipeline_start
        print(f"\nPer-{group_label} pipeline complete ({total_elapsed:.0f}s)")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"Pipeline failed: {e}")
    finally:
        if original_stdout is not None:
            sys.stdout = original_stdout
        if original_stderr is not None:
            sys.stderr = original_stderr
        if log_handle:
            log_handle.close()
