# Hedge Fund Competition

Quantitative finance competition project: predict `y_target` for multiple financial time-series identified by `code`, evaluated with weighted RMSE.

## Data

| File | Size | Description |
|------|------|-------------|
| `train.parquet` | ~776 MB | Training data, ts_index 1–3601 |
| `test.parquet` | ~146 MB | Test data, ts_index 3602–4376 |

- 23 codes, 4 horizons (1, 3, 10, 25), ~5.3M total train rows
- 84 feature columns after preprocessing

## Quick Start

### Colab (full run)

Open `driver.ipynb` in Google Colab with Google Drive mounted. Configure the `args` Namespace and run all cells.

### Local (debug/smoke test)

```bash
python -c "
from argparse import Namespace
import competition_lib as lib

args = Namespace(
    debug=True, max_codes=2, max_rows=None,
    models='HistGradientBoosting', verbose=True,
    base_dir='data', log_file='logs/log.txt',
    grouping='code', time_weight=True, ensemble=False,
    regime_adjust=False, volatility_match=False
)
lib.run_pipeline_per_code(args)
"
```

## Project Structure

```
hedge/
├── driver.ipynb              # Primary entrypoint (Google Colab)
├── local.ipynb               # Local testing notebook
├── competition_lib.py        # Flat re-export namespace for notebooks
├── competition_src/
│   ├── config.py             # Constants and model lists
│   ├── features.py           # Preprocessing and feature engineering
│   ├── metrics.py            # weighted_rmse_score(), verify_submission_df()
│   ├── models.py             # Model builders (Ridge, HGBT, XGB, LGB, CatBoost)
│   ├── pipeline.py           # run_pipeline_per_code(), run_pipeline_global()
│   ├── utils.py              # Logging utilities
│   └── validation.py        # NaN/leakage checks
├── models/                   # Output: scores, plots, submission CSVs
└── logs/                     # Pipeline logs
```

## Pipeline Modes

| Mode | Function | Description |
|------|----------|-------------|
| Per-code | `run_pipeline_per_code()` | Trains one model per code (23 groups); current best (~18% leaderboard) |
| Global | `run_pipeline_global()` | Single model across all codes |
| Legacy | `run_pipeline()` | Streaming SGD pipeline |

### Per-code temporal splits

| Split | ts_index range | Share |
|-------|---------------|-------|
| Train | < 2700 | 75% |
| Tune | 2700–3060 | 10% |
| Val | ≥ 3060 | 15% |

## Scoring

```
score = sqrt(max(0, 1 - sum(w * (y - pred)²) / sum(w * y²)))
```

Higher is better. The scoring metric and data cannot be modified.

## Environment

- Python 3.11 (local) / 3.12 (Colab)
- Core: `numpy pandas pyarrow scikit-learn tqdm psutil matplotlib`
- Optional: `xgboost lightgbm catboost torch tabpfn`

## Output Artifacts

- `models/<ModelName>/meta.txt` — validation score + timestamp
- `models/<ModelName>/val.png` — ground truth vs predictions scatter
- `models/<ModelName>/submission.csv` — test predictions (`id,prediction`)
