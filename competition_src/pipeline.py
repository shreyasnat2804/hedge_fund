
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
from .postprocess import apply_volatility_matching, match_ensemble_volatility


def _compute_ensemble_weights(scores: np.ndarray, softmax_temp: float = 0.0) -> np.ndarray:
    """Compute ensemble weights from validation scores.

    If softmax_temp > 0, uses softmax(scores * temp) to sharpen weights
    toward better models. Otherwise uses proportional weighting.
    """
    if scores.sum() <= 0:
        return np.ones(len(scores)) / len(scores)
    if softmax_temp > 0:
        scaled = scores * softmax_temp
        scaled = scaled - scaled.max()  # numerical stability
        exp_s = np.exp(scaled)
        return exp_s / exp_s.sum()
    else:
        return scores / scores.sum()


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
    """Train independent models per code with hyperparameter tuning.

    For each code:
        1. Load train rows (PyArrow filtered read)
        2. Simple preprocess (fillna, freq encode, no z-score)
        3. Three-way temporal split: train / tune / val
        4. Tune hyperparameters on tune set
        5. Train best config on train+tune, score on val
        6. Retrain on ALL code data, predict test

    Results saved to models/<ModelName>/.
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
            groups = get_unique_code_horizons(train_parquet)
        else:
            groups = [(c, None) for c in get_unique_codes(train_parquet)]

        if getattr(args, "debug", False):
            max_codes = getattr(args, "max_codes", None) or 20
            groups = groups[:max_codes]

        requested = [m.strip() for m in args.models.split(",") if m.strip()]

        group_label = "code_horizon" if grouping == "code_horizon" else "code"

        train_cutoff = int(3601 * 0.75)
        val_cutoff = int(3601 * VAL_TS_CUTOFF_FRAC)

        # Dynamic ensemble name
        ensemble_name = "Ensemble"
        if len(requested) > 1:
            # Sort to ensure consistent naming regardless of input order
            sorted_models = sorted(requested)
            # Create a name like Ensemble_ModelA_ModelB
            ensemble_name = f"Ensemble_{'_'.join(sorted_models)}"
            # Truncate if too long (filesystem limits)
            if len(ensemble_name) > 200:
                ensemble_name = ensemble_name[:200]

        print(f"Per-{group_label} pipeline: {len(groups)} groups")
        print(f"Models: {requested}")
        if getattr(args, "ensemble", True) and len(requested) > 1:
            print(f"Ensemble: {ensemble_name}")

        print(f"Splits: train < {train_cutoff} | tune {train_cutoff}-{val_cutoff} | val >= {val_cutoff}")

        # Track models AND ensemble
        track_models = list(requested)
        if getattr(args, "ensemble", True) and len(requested) > 1:
            track_models.append(ensemble_name)

        val_stats = {name: {"num": 0.0, "den": 0.0} for name in track_models}
        partial_submissions = {name: [] for name in track_models}
        partial_validation = {name: [] for name in track_models}
        val_plot_data = {name: [] for name in track_models}

        # Per-model per-code validation scores for weighted ensembling
        code_val_scores = {name: {} for name in requested}
        # Stacking data: per-code val predictions and targets
        stacking_val_data = []  # list of (X_stack, y, w) per code

        pipeline_start = time.time()

        # =================================================================
        # PHASE 2: PER-GROUP LOOP
        # =================================================================
        for group_idx, (code, horizon) in enumerate(groups):
            group_start = time.time()
            group_tag = f"{code}_h{horizon}" if horizon is not None else code
            print(f"\n--- [{group_idx+1}/{len(groups)}] {group_tag} ---")


            # ----- 1. LOAD & PREPROCESS -----
            df_all = load_code_data(train_parquet, code, horizon=horizon)
            print(f"  Total rows: {len(df_all):,}")

            if df_all.empty:
                print(f"  Skipping {group_tag}: no data")
                continue

            df_all, freq_maps = _preprocess_simple(df_all, is_train=True)
            features = _get_feature_cols(df_all)

            # ----- 2. THREE-WAY TEMPORAL SPLIT -----
            train_mask = df_all["ts_index"] < train_cutoff
            tune_mask = (df_all["ts_index"] >= train_cutoff) & (df_all["ts_index"] < val_cutoff)
            val_mask = df_all["ts_index"] >= val_cutoff

            df_train = df_all[train_mask]
            df_tune = df_all[tune_mask]
            df_val = df_all[val_mask]

            print(f"  Train: {len(df_train):,} | Tune: {len(df_tune):,} | Val: {len(df_val):,}")

            if df_train.empty or len(df_train) < 100:
                print(f"  Skipping {group_tag}: insufficient train data")
                del df_all
                gc.collect()
                continue

            X_train = df_train[features]
            y_train = df_train["y_target"]
            w_train = df_train["weight"]

            has_tune = not df_tune.empty
            X_tune = df_tune[features] if has_tune else None
            y_tune = df_tune["y_target"].values if has_tune else None
            w_tune = df_tune["weight"].values if has_tune else None

            # Time-weighted samples (upweight recent data)
            if getattr(args, "time_weight", True):
                min_ts = df_train["ts_index"].min()
                max_ts = df_train["ts_index"].max()
                diff = max_ts - min_ts
                if diff > 0:
                    time_factor = (df_train["ts_index"] - min_ts) / diff
                    w_train = w_train * (1.0 + 2.0 * time_factor)


            # ----- 3. TUNE & TRAIN PER MODEL -----
            code_models = {}

            for model_name in requested:
                model_class = _get_model_class(model_name)
                if model_class is None:
                    print(f"  {model_name}: not installed, skipping")
                    continue

                configs = _TUNE_CONFIGS.get(model_name, [])
                if not configs:
                    print(f"  {model_name}: no tuning configs, skipping")
                    continue

                # Tune on tune set
                best_config = configs[0]
                best_tune_score = 0.0
                best_ratio = float("inf")

                if has_tune:
                    for i, config in enumerate(configs):
                        m = model_class(**config)
                        try:
                            m.fit(X_train, y_train, sample_weight=w_train)
                        except TypeError:
                            m.fit(X_train, y_train)
                        preds = m.predict(X_tune)
                        s, r = _score_fn(y_tune, preds, w_tune)
                        if s > best_tune_score or (s == best_tune_score and r < best_ratio):
                            best_tune_score = s
                            best_ratio = r
                            best_config = config
                        del m
                        gc.collect()

                # Regime shift detection: if tune score is 0, check volatility
                regime_scale = None
                if has_tune and best_tune_score == 0.0 and getattr(args, "regime_adjust", True):
                    train_std = y_train.std()
                    tune_std = y_tune.std()
                    if train_std > 0 and tune_std > 0:
                        regime_scale = float(tune_std / train_std)
                        print(f"    Regime shift detected: train_std={train_std:.4f}, tune_std={tune_std:.4f}, scale={regime_scale:.4f}")

                # Train on train+tune with best config

                if has_tune:
                    X_tt = pd.concat([X_train, df_tune[features]], ignore_index=True)
                    y_tt = pd.concat([y_train, df_tune["y_target"]], ignore_index=True)
                    w_tt = pd.concat([w_train, df_tune["weight"]], ignore_index=True)
                else:
                    X_tt, y_tt, w_tt = X_train, y_train, w_train

                if getattr(args, "time_weight", True) and has_tune:
                     ts_tt = pd.concat([df_train["ts_index"], df_tune["ts_index"]], ignore_index=True)
                     min_ts = ts_tt.min()
                     max_ts = ts_tt.max()
                     diff = max_ts - min_ts
                     if diff > 0:
                         time_factor = (ts_tt - min_ts) / diff
                         w_tt = w_tt * (1.0 + 2.0 * time_factor)


                t0 = time.time()
                model = model_class(**best_config)
                try:
                    model.fit(X_tt, y_tt, sample_weight=w_tt)
                except TypeError:
                    model.fit(X_tt, y_tt)
                print(f"  {model_name}: trained ({time.time()-t0:.1f}s, tune={best_tune_score:.4f})")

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
                    val_stats[model_name]["num"] += np.sum(w_val * diff_sq)
                    val_stats[model_name]["den"] += np.sum(w_val * (y_val ** 2))

                    code_score, _ = _score_fn(y_val, preds, w_val)
                    code_val_scores[model_name][group_tag] = max(code_score, 0.0)

                    group_dir = root / "models" / model_name / f"per_{group_label}"
                    group_dir.mkdir(parents=True, exist_ok=True)
                    (group_dir / f"{group_tag}_meta.txt").write_text(
                        f"score: {code_score:.6f}\n"
                    )


                    mask = np.random.rand(len(preds)) < 0.1
                    if mask.any():
                        val_plot_data[model_name].append(
                            np.column_stack((ts_val[mask], y_val[mask], preds[mask]))
                        )

                    # Collect validation results for saving
                    val_res_df = df_val[["id", "ts_index", "y_target", "weight"]].copy()
                    val_res_df["prediction"] = preds
                    partial_validation[model_name].append(val_res_df)



                # Collect stacking data (val predictions from each model)
                if getattr(args, "stacking", False) and len(code_models) >= 2:
                    stack_cols = {}
                    for model_name, (model, _, _) in code_models.items():
                        try:
                            stack_cols[model_name] = model.predict(X_val)
                        except Exception:
                            stack_cols[model_name] = np.zeros(len(df_val))
                    if len(stack_cols) >= 2:
                        ordered_names = sorted(stack_cols.keys())
                        X_stack = np.column_stack([stack_cols[n] for n in ordered_names])
                        stacking_val_data.append((X_stack, y_val.copy(), w_val.copy()))

                # Ensemble validation scoring
                if getattr(args, "ensemble", True) and len(requested) > 1:
                    code_preds = {}
                    for model_name, (model, _, _) in code_models.items():
                        try:
                            code_preds[model_name] = model.predict(X_val)
                        except Exception:
                            code_preds[model_name] = np.zeros(len(df_val))

                    if len(code_preds) >= 2:
                        # Weighted average using per-code validation scores
                        raw_scores = np.array([code_val_scores.get(mn, {}).get(group_tag, 0.0)
                                               for mn in code_preds.keys()])
                        softmax_temp = getattr(args, "softmax_temp", 0.0)
                        weights = _compute_ensemble_weights(raw_scores, softmax_temp)
                        ens_pred = np.average(list(code_preds.values()), axis=0, weights=weights)
                        diff_sq = (y_val - ens_pred) ** 2
                        
                        val_stats[ensemble_name]["num"] += np.sum(w_val * diff_sq)
                        val_stats[ensemble_name]["den"] += np.sum(w_val * (y_val ** 2))

                        # Volatility Matching (Validation)
                        if getattr(args, "volatility_match", False):
                            vol_name = f"{ensemble_name}_VolMatch"
                            if vol_name not in val_stats:
                                val_stats[vol_name] = {"num": 0.0, "den": 0.0}
                                track_models.append(vol_name)
                                val_plot_data[vol_name] = []
                                partial_validation[vol_name] = []

                            # Apply volatility matching using helper
                            std_y = np.std(y_val)
                            ens_pred_vol = apply_volatility_matching(ens_pred, target_std=std_y)

                            diff_sq_vol = (y_val - ens_pred_vol) ** 2
                            val_stats[vol_name]["num"] += np.sum(w_val * diff_sq_vol)
                            val_stats[vol_name]["den"] += np.sum(w_val * (y_val ** 2))

                        mask = np.random.rand(len(ens_pred)) < 0.1
                        if mask.any():
                            val_plot_data[ensemble_name].append(
                                np.column_stack((ts_val[mask], y_val[mask], ens_pred[mask]))
                            )
                            if getattr(args, "volatility_match", False):
                                val_plot_data[vol_name].append(
                                    np.column_stack((ts_val[mask], y_val[mask], ens_pred_vol[mask]))
                                )

                        # Collect ensemble validation results for saving
                        ens_val_df = df_val[["id", "ts_index", "y_target", "weight"]].copy()
                        ens_val_df["prediction"] = ens_pred
                        partial_validation[ensemble_name].append(ens_val_df)

                        if getattr(args, "volatility_match", False):
                            vol_val_df = df_val[["id", "ts_index", "y_target", "weight"]].copy()
                            vol_val_df["prediction"] = ens_pred_vol
                            partial_validation[vol_name].append(vol_val_df)


            # ----- 5. PREDICT TEST (retrain on ALL code data) -----

            for model_name, (_, best_config, reg_scale) in code_models.items():
                model_class = _get_model_class(model_name)
                final_model = model_class(**best_config)

                
                # Time-weighted samples for final retrain
                if getattr(args, "time_weight", True):
                    min_ts = df_all["ts_index"].min()
                    max_ts = df_all["ts_index"].max()
                    diff = max_ts - min_ts
                    if diff > 0:
                        time_factor = (df_all["ts_index"] - min_ts) / diff
                        w_all = df_all["weight"] * (1.0 + 2.0 * time_factor)
                    else:
                        w_all = df_all["weight"]
                else:
                    w_all = df_all["weight"]

                try:
                    final_model.fit(
                        df_all[features], df_all["y_target"],
                        sample_weight=w_all,
                    )

                except TypeError:
                    final_model.fit(df_all[features], df_all["y_target"])

                df_test = load_code_data(test_parquet, code, horizon=horizon)
                if not df_test.empty:
                    df_test, _ = _preprocess_simple(
                        df_test, freq_maps=freq_maps, is_train=False
                    )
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

                    partial_submissions[model_name].append(
                        pd.DataFrame({"id": ids, "prediction": preds})
                    )


                del final_model, df_test
                gc.collect()

            # ----- 6. CLEANUP -----
            elapsed = time.time() - group_start
            print(f"  {group_tag} done ({elapsed:.1f}s)")
            print_ram_usage()

            del df_all, df_train, df_tune, df_val, code_models
            gc.collect()

        # =================================================================
        # PHASE 3: MERGE SUBMISSIONS & SAVE RESULTS
        # =================================================================
        print(f"\n{'='*60}")
        print("Merging submissions and saving results...")
        print(f"{'='*60}")

        # --- Stacking meta-learner ---
        stacking_model = None
        if getattr(args, "stacking", False) and stacking_val_data:
            from sklearn.ensemble import GradientBoostingRegressor as _StackGB
            print("\nTraining stacking meta-learner (GradientBoosting)...")
            X_stack_all = np.vstack([x for x, _, _ in stacking_val_data])
            y_stack_all = np.concatenate([y for _, y, _ in stacking_val_data])
            w_stack_all = np.concatenate([w for _, _, w in stacking_val_data])

            # Augment with prediction dispersion metadata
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

        if getattr(args, "ensemble", True) and len(requested) > 1:
            # Compute global model weights from validation scores
            global_model_scores = {}
            for name in requested:
                scores = code_val_scores.get(name, {})
                global_model_scores[name] = np.mean(list(scores.values())) if scores else 0.0
            raw_g = np.array([max(global_model_scores.get(n, 0.0), 0.0) for n in requested])
            softmax_temp = getattr(args, "softmax_temp", 0.0)
            g_weights = _compute_ensemble_weights(raw_g, softmax_temp)
            weight_str = ", ".join(f"{n}={w:.3f}" for n, w in zip(requested, g_weights))
            print(f"\nBuilding ensemble (weighted avg: {weight_str})...")

            ensemble_parts = []
            for name in requested:
                if partial_submissions[name]:
                    sub = pd.concat(partial_submissions[name], ignore_index=True)
                    sub = sub.rename(columns={"prediction": f"pred_{name}"})
                    ensemble_parts.append(sub)

            if len(ensemble_parts) >= 2:
                merged = ensemble_parts[0]
                for part in ensemble_parts[1:]:
                    merged = merged.merge(part, on="id", how="outer")

                pred_cols = [c for c in merged.columns if c.startswith("pred_")]

                if stacking_model is not None:
                    # Use stacking meta-learner for final predictions
                    ordered_names = sorted(requested)
                    ordered_cols = [f"pred_{n}" for n in ordered_names]
                    X_test_stack = merged[ordered_cols].values
                    # Same augmentation as training
                    test_mean = X_test_stack.mean(axis=1, keepdims=True)
                    test_std  = X_test_stack.std(axis=1, keepdims=True)
                    test_rng  = X_test_stack.max(axis=1, keepdims=True) - X_test_stack.min(axis=1, keepdims=True)
                    X_test_stack_aug = np.hstack([X_test_stack, test_mean, test_std, test_rng])
                    merged["prediction"] = stacking_model.predict(X_test_stack_aug)
                    print(f"  Using stacking meta-learner for ensemble")
                else:
                    # Weighted average
                    weight_map = {f"pred_{n}": w for n, w in zip(requested, g_weights)}
                    merged["prediction"] = sum(merged[col] * weight_map[col] for col in pred_cols)

                ensemble_dir = root / "models" / ensemble_name
                ensemble_dir.mkdir(parents=True, exist_ok=True)
                merged[["id", "prediction"]].to_csv(ensemble_dir / "submission.csv", index=False)

                if getattr(args, "volatility_match", False):
                    # Use helper function for ensemble volatility matching
                    # Calculate global std of the ENSEMBLE PREDICTIONS and scale to typical target std (~2.15 for z-score data)
                    # Or simpler: Just re-scale the final prediction column to have std=1.0 if the target is z-scored
                    
                    # We create a temporary DataFrame to use the helper function logic easily or just pass arrays
                    # Since we only have the merged DataFrame here, let's just calculate component stds manually 
                    # or replicate the helper logic inline for efficiency, OR import the helper.
                    
                    try:
                        matched_preds = match_ensemble_volatility(
                            merged, 
                            component_cols=pred_cols, 
                            ensemble_col="prediction"
                        )
                        merged["prediction_vol"] = matched_preds
                        
                        vol_sub_path = ensemble_dir / "submission_vol_matched.csv"
                        merged[["id", "prediction_vol"]].rename(columns={"prediction_vol": "prediction"}).to_csv(vol_sub_path, index=False)
                        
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

        for name in requested:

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

        print("\nScores:")
        for name in track_models:
            if name not in val_stats:
                continue
            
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

            if partial_validation[name]:
                val_merged = pd.concat(partial_validation[name], ignore_index=True)
                val_merged.to_csv(model_dir / "validation.csv", index=False)
                del val_merged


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

                    # For VolMatch plots, also show original ensemble predictions
                    if name.endswith("_VolMatch"):
                        base_name = name.replace("_VolMatch", "")
                        if base_name in val_plot_data and val_plot_data[base_name]:
                            base_data = np.vstack(val_plot_data[base_name])
                            if len(base_data) > 100_000:
                                base_idx = np.random.choice(len(base_data), 100_000, replace=False)
                                base_data = base_data[base_idx]
                            base_sort = np.argsort(base_data[:, 0])
                            base_data = base_data[base_sort]
                            plt.plot(base_data[:, 0], base_data[:, 2], color="#ff7f0e",
                                     alpha=0.4, linewidth=0.6, label="Prediction (Original)")
                            del base_data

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


# ---------------------------------------------------------------------------
# Global pipeline with hyperparameter tuning
# ---------------------------------------------------------------------------

_TUNE_CONFIGS = {
    "LightGBM": [
        dict(n_estimators=500, num_leaves=63, learning_rate=0.05,
             min_child_samples=50, reg_alpha=0.1, reg_lambda=0.1,
             subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbose=-1, random_state=42),
        dict(n_estimators=1000, num_leaves=127, learning_rate=0.03,
             min_child_samples=20, reg_alpha=0.5, reg_lambda=0.5,
             subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbose=-1, random_state=42),
        dict(n_estimators=500, num_leaves=255, learning_rate=0.05,
             min_child_samples=30, reg_alpha=0.01, reg_lambda=0.01,
             subsample=0.7, colsample_bytree=0.7, n_jobs=-1, verbose=-1, random_state=42),
    ],
    "HistGradientBoosting": [
        dict(max_iter=500, max_depth=8, learning_rate=0.05, min_samples_leaf=50, random_state=42),
        dict(max_iter=1000, max_depth=10, learning_rate=0.03, min_samples_leaf=20, random_state=42),
        dict(max_iter=500, max_depth=6, learning_rate=0.05, min_samples_leaf=30, random_state=42),
    ],
    "XGBoost": [
        dict(n_estimators=500, max_depth=8, learning_rate=0.05,
             subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
             n_jobs=-1, verbosity=0, random_state=42),
        dict(n_estimators=1000, max_depth=10, learning_rate=0.03,
             subsample=0.8, colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=0.5,
             n_jobs=-1, verbosity=0, random_state=42),
        dict(n_estimators=500, max_depth=6, learning_rate=0.05,
             subsample=0.7, colsample_bytree=0.7, reg_alpha=0.01, reg_lambda=0.01,
             n_jobs=-1, verbosity=0, random_state=42),
    ],
    "CatBoost": [
        dict(iterations=500, depth=8, learning_rate=0.05,
             subsample=0.8, reg_lambda=1.0, verbose=0, random_state=42),
        dict(iterations=1000, depth=10, learning_rate=0.03,
             subsample=0.8, reg_lambda=0.5, verbose=0, random_state=42),
        dict(iterations=500, depth=6, learning_rate=0.05,
             subsample=0.7, reg_lambda=2.0, verbose=0, random_state=42),
    ],
    "ExtraTrees": [
        dict(n_estimators=200, max_depth=12, min_samples_leaf=20,
             max_features=0.8, n_jobs=-1, random_state=42),
        dict(n_estimators=300, max_depth=16, min_samples_leaf=10,
             max_features=0.7, n_jobs=-1, random_state=42),
        dict(n_estimators=500, max_depth=None, min_samples_leaf=50,
             max_features=0.6, n_jobs=-1, random_state=42),
    ],
    "RandomForest": [
        dict(n_estimators=200, max_depth=12, min_samples_leaf=20,
             max_features=0.8, n_jobs=-1, random_state=42),
        dict(n_estimators=300, max_depth=16, min_samples_leaf=10,
             max_features="sqrt", n_jobs=-1, random_state=42),
        dict(n_estimators=500, max_depth=None, min_samples_leaf=50,
             max_features=0.6, n_jobs=-1, random_state=42),
    ],
    "Ridge": [
        dict(alpha=0.1),
        dict(alpha=1.0),
        dict(alpha=10.0),
    ],
}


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
    return None


def _preprocess_simple(df, freq_maps=None, is_train=True):
    """Simple preprocessing for global pipeline. No z-score scaling.

    Steps: downcast float64→float32 first (halves memory), drop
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

    # --- Temporal lag features (causal, per-code) ---
    # Data is per-code in run_pipeline_per_code; sort by ts_index for rolling
    if "ts_index" in df.columns:
        df = df.sort_values("ts_index").reset_index(drop=True)

        rm = df["feature_row_mean"]
        df["feature_rm_roll5"]  = rm.rolling(5, min_periods=1).mean().astype(np.float32)
        df["feature_rm_roll20"] = rm.rolling(20, min_periods=1).mean().astype(np.float32)
        df["feature_rm_std20"]  = rm.rolling(20, min_periods=1).std().fillna(0).astype(np.float32)
        df["feature_rm_diff1"]  = rm.diff(1).fillna(0).astype(np.float32)

        rs = df["feature_row_std"]
        df["feature_rs_roll10"] = rs.rolling(10, min_periods=1).mean().astype(np.float32)

        ts = df["ts_index"].astype(np.float32)
        df["feature_ts_norm"] = ((ts - ts.min()) / max(ts.max() - ts.min(), 1)).astype(np.float32)

    return df, freq_maps


def run_pipeline_global(args: argparse.Namespace) -> None:
    """Global model pipeline with hyperparameter tuning.

    Architecture:
        - Single global model trained on ALL codes together
        - Three-way temporal split: train / tune / val
        - Hyperparameter tuning on tune set
        - Final model retrained on all training data for submission
        - Results saved to models/global_<ModelName>/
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
        # PHASE 1: LOAD & PREPROCESS
        # =================================================================
        print("Loading training data...")
        df = pq.read_table(str(train_parquet)).to_pandas()

        if getattr(args, "debug", False):
            df = limit_df(df, args)

        print(f"Total rows: {len(df):,}")
        print_ram_usage()

        pipeline_start = time.time()

        df, freq_maps = _preprocess_simple(df, is_train=True)

        features = _get_feature_cols(df)
        print(f"Features: {len(features)}")

        # =================================================================
        # PHASE 2: THREE-WAY TEMPORAL SPLIT
        # =================================================================
        train_cutoff = int(3601 * 0.75)   # ~2700
        val_cutoff = int(3601 * VAL_TS_CUTOFF_FRAC)  # ~3060

        train_mask = df["ts_index"] < train_cutoff
        tune_mask = (df["ts_index"] >= train_cutoff) & (df["ts_index"] < val_cutoff)
        val_mask = df["ts_index"] >= val_cutoff

        df_train = df[train_mask]
        df_tune = df[tune_mask]
        df_val = df[val_mask]

        print(f"Train: {len(df_train):,} (ts < {train_cutoff})")
        print(f"Tune:  {len(df_tune):,} ({train_cutoff} <= ts < {val_cutoff})")
        print(f"Val:   {len(df_val):,} (ts >= {val_cutoff})")

        X_train = df_train[features]
        y_train = df_train["y_target"]
        w_train = df_train["weight"]

        X_tune = df_tune[features]
        y_tune = df_tune["y_target"]
        w_tune = df_tune["weight"]

        X_val = df_val[features]
        y_val = df_val["y_target"]
        w_val = df_val["weight"]

        # Combined train+tune for final val evaluation
        train_tune_mask = df["ts_index"] < val_cutoff
        X_train_tune = df[train_tune_mask][features]
        y_train_tune = df[train_tune_mask]["y_target"]
        w_train_tune = df[train_tune_mask]["weight"]

        # =================================================================
        # PHASE 3: TUNE, TRAIN, PREDICT — one model at a time
        # =================================================================
        requested = [m.strip() for m in args.models.split(",") if m.strip()]
        summary = []  # [(name, val_score, config)]

        for model_name in requested:
            print(f"\n{'=' * 60}")
            print(f"  {model_name}")
            print(f"{'=' * 60}")

            configs = _TUNE_CONFIGS.get(model_name, [])
            if not configs:
                print(f"  No tuning configs for {model_name}, skipping")
                continue

            model_class = _get_model_class(model_name)
            if model_class is None:
                print(f"  {model_name} not installed, skipping")
                continue

            # ----- TUNE on tune set -----
            print(f"  Tuning ({len(configs)} configs)...")
            best_score = -1.0
            best_ratio = float("inf")
            best_config = None
            best_idx = -1

            for i, config in enumerate(configs):
                t0 = time.time()
                model = model_class(**config)
                try:
                    model.fit(X_train, y_train, sample_weight=w_train)
                except TypeError:
                    model.fit(X_train, y_train)

                preds = model.predict(X_tune)
                s, r = _score_fn(y_tune.values, preds, w_tune.values)
                elapsed = time.time() - t0

                print(f"    Config {i}: tune_score={s:.6f}  ratio={r:.6f} ({elapsed:.1f}s)")

                if s > best_score or (s == best_score and r < best_ratio):
                    best_score = s
                    best_ratio = r
                    best_config = config
                    best_idx = i

                del model
                gc.collect()

            if best_config is None:
                best_config = configs[0]
                best_idx = 0

            print(f"  Best: config {best_idx} (tune_score={best_score:.6f}, ratio={best_ratio:.6f})")

            # ----- TRAIN on train+tune, EVALUATE on val -----
            print(f"  Training on train+tune ({len(X_train_tune):,} rows)...")
            t0 = time.time()
            model = model_class(**best_config)
            try:
                model.fit(X_train_tune, y_train_tune, sample_weight=w_train_tune)
            except TypeError:
                model.fit(X_train_tune, y_train_tune)

            val_preds = model.predict(X_val)
            val_score, val_ratio = _score_fn(y_val.values, val_preds, w_val.values)
            elapsed = time.time() - t0
            print(f"  Val score: {val_score:.6f}  ratio={val_ratio:.6f} ({elapsed:.1f}s)")

            # Save val plot
            model_dir = root / "models" / f"global_{model_name}"
            model_dir.mkdir(parents=True, exist_ok=True)

            try:
                ts_val = df_val["ts_index"].values
                mask = np.random.rand(len(val_preds)) < 0.1
                if mask.any():
                    plot_data = np.column_stack((
                        ts_val[mask], y_val.values[mask], val_preds[mask]
                    ))
                    sort_idx = np.argsort(plot_data[:, 0])
                    plot_data = plot_data[sort_idx]

                    plt.figure(figsize=(14, 5))
                    plt.plot(plot_data[:, 0], plot_data[:, 1], color="#1f77b4",
                             alpha=0.8, linewidth=0.6, label="Ground Truth")
                    plt.plot(plot_data[:, 0], plot_data[:, 2], color="#d62728",
                             alpha=0.8, linewidth=0.6, label="Prediction")
                    plt.title(f"Validation: global_{model_name} (Score: {val_score:.4f})")
                    plt.xlabel("ts_index")
                    plt.ylabel("y_target")
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(model_dir / "val.png", dpi=150)
                    plt.close()
                    del plot_data
            except Exception as e:
                print(f"  Failed to plot: {e}")

            del model, val_preds
            gc.collect()

            # ----- RETRAIN on ALL data for submission -----
            print(f"  Retraining on ALL data ({len(df):,} rows) for submission...")
            t0 = time.time()
            final_model = model_class(**best_config)
            try:
                final_model.fit(df[features], df["y_target"], sample_weight=df["weight"])
            except TypeError:
                final_model.fit(df[features], df["y_target"])
            elapsed = time.time() - t0
            print(f"  Done ({elapsed:.1f}s)")
            print_ram_usage()

            # ----- PREDICT TEST (load once per model, then free) -----
            print(f"  Loading test data & predicting...")
            test_df = pq.read_table(str(test_parquet)).to_pandas()
            if getattr(args, "debug", False):
                test_df = limit_df(test_df, args)
            test_df, _ = _preprocess_simple(test_df, freq_maps=freq_maps, is_train=False)
            test_features = _get_feature_cols(test_df)

            ids = test_df["id"].values if "id" in test_df.columns else test_df.index.values

            try:
                preds = final_model.predict(test_df[test_features])
            except Exception as e:
                print(f"  FAILED: {e}")
                preds = np.zeros(len(test_df))
            if hasattr(preds, "values"):
                preds = preds.values

            sub_df = pd.DataFrame({"id": ids, "prediction": preds})
            sub_df.to_csv(model_dir / "submission.csv", index=False)

            try:
                verify_submission_df(sub_df, EXPECTED_SUBMISSION_ROWS)
                print(f"    OK ({len(sub_df)} rows, {sub_df['id'].nunique()} unique IDs)")
            except ValueError as e:
                print(f"    WARN — {e}")

            # Save meta
            from datetime import datetime, timezone, timedelta
            central = timezone(timedelta(hours=-6))
            timestamp = datetime.now(central).strftime("%Y-%m-%d %H:%M:%S CT")
            (model_dir / "meta.txt").write_text(
                f"score: {val_score}\nconfig: {best_config}\nrun_at: {timestamp}\n"
            )

            summary.append((model_name, val_score, best_config))

            # Free model + test data before next model
            del final_model, test_df, sub_df, preds
            gc.collect()
            print_ram_usage()

        # =================================================================
        # SUMMARY
        # =================================================================
        print(f"\n{'=' * 60}")
        print("Results")
        print(f"{'=' * 60}")
        for name, score, _ in summary:
            print(f"  global_{name}: val_score={score:.6f}")

        total_elapsed = time.time() - pipeline_start
        print(f"\nGlobal pipeline complete ({total_elapsed:.0f}s)")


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


# ---------------------------------------------------------------------------
# Post-processing (Volatility Matching)
# ---------------------------------------------------------------------------

def run_postprocessing(args: argparse.Namespace) -> None:
    """Run post-processing (volatility matching) on existing submission files.

    Scans models/ for Ensemble* directories, loads component submissions,
    applies volatility matching, saves submission_vol_matched.csv, and
    optionally plots validation results.

    Returns a dict mapping ensemble name -> scale factor applied.
    """
    from .postprocess import match_ensemble_volatility

    base_dir = getattr(args, "base_dir", None)
    root = Path(base_dir) if base_dir else Path.cwd()
    models_dir = root / "models"

    if not models_dir.exists():
        print(f"Models directory not found: {models_dir}")
        return

    ensemble_dirs = [d for d in models_dir.iterdir()
                     if d.is_dir() and d.name.startswith("Ensemble")]

    if not ensemble_dirs:
        print("No ensemble directories found.")
        return

    results = {}

    for ens_dir in ensemble_dirs:
        print(f"\nProcessing {ens_dir.name}...")

        sub_path = ens_dir / "submission.csv"
        if not sub_path.exists():
            print(f"  Skipping: submission.csv not found.")
            continue

        ens_df = pd.read_csv(sub_path)
        if "prediction" not in ens_df.columns:
            print(f"  Skipping: 'prediction' column missing.")
            continue

        ens_df = ens_df.rename(columns={"prediction": "ensemble_pred"})

        # Parse component names from Ensemble_ModelA_ModelB
        components = ens_dir.name.split("_")[1:]
        if not components:
            print(f"  Skipping: cannot infer components from name.")
            continue

        # Load component submissions
        component_cols = []
        valid = True
        for comp in components:
            for candidate in [models_dir / comp, models_dir / f"global_{comp}"]:
                cp = candidate / "submission.csv"
                if cp.exists():
                    cdf = pd.read_csv(cp)
                    col = f"pred_{comp}"
                    ens_df = ens_df.merge(
                        cdf[["id", "prediction"]].rename(columns={"prediction": col}),
                        on="id", how="left",
                    )
                    component_cols.append(col)
                    break
            else:
                print(f"  Warning: component {comp} submission not found.")
                valid = False
                break

        if not valid:
            continue

        # Apply volatility matching
        matched = match_ensemble_volatility(
            ens_df, component_cols, ensemble_col="ensemble_pred"
        )

        orig_std = ens_df["ensemble_pred"].std()
        new_std = matched.std()
        scale = new_std / orig_std if orig_std > 1e-9 else 1.0

        out_df = ens_df[["id"]].copy()
        out_df["prediction"] = matched
        out_df.to_csv(ens_dir / "submission_vol_matched.csv", index=False)

        print(f"  Saved submission_vol_matched.csv  (std {orig_std:.4f} -> {new_std:.4f}, scale={scale:.4f})")
        results[ens_dir.name] = scale

        # Apply same scale to validation predictions and plot
        val_path = ens_dir / "validation.csv"
        if val_path.exists():
            try:
                val_df = pd.read_csv(val_path)
                if all(c in val_df.columns for c in ["ts_index", "y_target", "prediction"]):
                    val_df["prediction_vol"] = val_df["prediction"] * scale

                    # Score original vs vol-matched
                    if "weight" not in val_df.columns:
                        # Load weights from train.parquet for backward compat
                        train_path = root / "train.parquet"
                        if train_path.exists():
                            import pyarrow.parquet as pq
                            train_w = pq.read_table(str(train_path), columns=["id", "weight"]).to_pandas()
                            val_df = val_df.merge(train_w, on="id", how="left")
                            val_df["weight"] = val_df["weight"].fillna(1.0)
                            del train_w
                    w = val_df["weight"].values
                    orig_score, _ = _score_fn(val_df["y_target"].values, val_df["prediction"].values, w)
                    vol_score, _ = _score_fn(val_df["y_target"].values, val_df["prediction_vol"].values, w)
                    print(f"  Validation score: {orig_score:.6f} (original) -> {vol_score:.6f} (vol-matched)")

                    plot_df = val_df
                    if len(plot_df) > 100_000:
                        plot_df = plot_df.sample(n=100_000, random_state=42)
                    plot_df = plot_df.sort_values("ts_index")

                    plt.figure(figsize=(14, 5))
                    plt.plot(plot_df["ts_index"], plot_df["y_target"],
                             color="#1f77b4", alpha=0.6, linewidth=0.6, label="Ground Truth")
                    plt.plot(plot_df["ts_index"], plot_df["prediction"],
                             color="#ff7f0e", alpha=0.4, linewidth=0.6, label="Prediction (Original)")
                    plt.plot(plot_df["ts_index"], plot_df["prediction_vol"],
                             color="#d62728", alpha=0.6, linewidth=0.6,
                             label=f"Prediction (VolMatched, scale={scale:.4f})")
                    plt.title(f"Validation: {ens_dir.name} — Original: {orig_score:.4f} | VolMatched: {vol_score:.4f}")
                    plt.xlabel("ts_index")
                    plt.ylabel("y_target")
                    plt.legend()
                    plt.tight_layout()
                    plt.savefig(ens_dir / "val_vol_matched.png", dpi=150)
                    plt.close()
                    print(f"  Saved val_vol_matched.png")
            except Exception as e:
                print(f"  Plotting failed: {e}")

    return results

