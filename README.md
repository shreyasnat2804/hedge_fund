# Quantitative Finance: Time-Series Prediction Pipeline

A modular ML pipeline for predicting financial time-series targets across 23 securities, built for a quantitative finance competition. Achieves top-18% leaderboard placement using per-security temporal modeling with gradient-boosted tree ensembles.

## Results

- **Leaderboard**: Top 18%
- **Best single model**: CatBoost (~0.35 validation score)
- **Evaluation metric**: Weighted RMSE with a custom scoring function: `sqrt(max(0, 1 - sum(w*(y-pred)^2) / sum(w*y^2)))`

## Approach

### Per-Security Temporal Modeling

Rather than training a single global model, the pipeline trains independent models for each of the 23 securities. This captures security-specific dynamics that a global model would average over.

Each security follows a strict temporal split to prevent data leakage:
1. **Train** (ts < 2700): model fitting
2. **Tune** (2700 to 3060): hyperparameter selection across multiple configurations
3. **Validate** (ts >= 3060): final scoring
4. **Retrain on all data** before generating test predictions

### Feature Engineering

Starting from 84 raw features, the pipeline adds:
- Per-series rolling statistics (mean, std, min, max over multiple windows)
- Cross-sectional z-scores for relative positioning across securities
- Momentum and trend indicators (rolling diffs, moving average crossovers)
- Interaction features (momentum x volatility, normalized momentum, volatility regime)
- Frequency-encoded categoricals for horizon, sub_code, sub_category, and code

### Models and Ensembling

**Base models**: LightGBM, XGBoost, CatBoost, HistGradientBoosting, Ridge (SGD), LSTM, GRU

**Ensemble strategy**: Stacked generalization with a GradientBoosting meta-learner. Meta-features include component predictions, prediction statistics (mean, std, range), and pairwise model disagreement scores.

**Hyperparameter tuning**: Per-model config search on the tune set, selecting the best configuration by tune-set score before retraining on train+tune.

### Post-Processing

- Quantile clipping to reduce outsized penalty from extreme predictions under weighted RMSE
- Per-code prediction calibration

## Tech Stack

| Category | Tools |
|----------|-------|
| Core | Python, NumPy, Pandas, PyArrow, scikit-learn |
| Boosting | XGBoost, LightGBM, CatBoost |
| Deep Learning | PyTorch (LSTM, GRU) |
| Infrastructure | Google Colab (training), Git (version control) |

## Architecture

```
competition_src/
├── config.py          # Model lists, constants, split parameters
├── features.py        # Data loading, preprocessing, feature encoding
├── preprocessing.py   # Rolling stats, cross-sectional features, interactions
├── tuning.py          # Per-model HP config search
├── training.py        # Model fitting logic
├── ensemble.py        # Stacked generalization meta-learner
├── postprocess.py     # Quantile clipping, calibration
├── models.py          # Model instantiation and selection
├── pipeline.py        # Orchestration: per-code and global pipelines
├── rnn.py             # LSTM/GRU sequence models
├── metrics.py         # Weighted RMSE scoring, submission verification
├── validation.py      # NaN/Inf checks, leakage detection
└── utils.py           # Logging, memory monitoring
```

**Entrypoints**: `driver.ipynb` (Colab) and `local.ipynb` (debug)

## Key Design Decisions

- **Per-code over global**: Securities have heterogeneous dynamics. Per-code models improved scores over a single global model.
- **Three-way temporal split**: Separating tune and validation sets prevents overfitting hyperparameters to the validation set.
- **No lag features from target**: Early iterations used lagged y_target features, but these caused train/test distribution mismatch and were removed.
- **Float32 throughout**: All features downcast to float32 to halve memory usage, enabling full dataset processing on Colab's 12GB RAM.
- **Checkpoint resume**: Partial results saved per code, so Colab session crashes do not lose completed work.

## Running Locally

```python
from argparse import Namespace
import competition_lib as lib

args = Namespace(
    debug=True, max_codes=3, max_rows=None,
    models="HistGradientBoosting", verbose=True,
    base_dir="data", log_file="logs/log.txt",
    grouping="code", time_weight=True, ensemble=False,
    regime_adjust=False, volatility_match=False
)
lib.run_pipeline_per_code(args)
```

Full training runs on Google Colab with the complete model suite.
