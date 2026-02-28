
# competition_src/config.py

EXPECTED_SUBMISSION_ROWS = 1447107

SGD_MODELS = ["Ridge-SGD"]

TREE_MODELS = ["HistGradientBoosting"]

HEAVY_MODELS = ["XGBoost", "LightGBM", "CatBoost"]

RNN_MODELS = ["LSTM", "GRU"]

LITE_MODELS = SGD_MODELS + TREE_MODELS + ["VotingRegressor"]

RESERVOIR_SIZE = 500_000

CONTEXT_BUFFER_ROWS = 50

# Per-code pipeline settings
GROUPING_KEY = "code"                    # or "code_horizon" for 92-model variant
PER_CODE_MODELS = ["LightGBM"]          # default model set for per-code runs
PER_CODE_RESERVOIR_SIZE = 300_000        # per-code reservoir (most codes < 300K total)

SERIES_KEY = ["code", "sub_code", "horizon"]

VAL_TS_CUTOFF_FRAC = 0.85
