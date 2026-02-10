
# competition_src/config.py

EXPECTED_SUBMISSION_ROWS = 1447107

SGD_MODELS = ["Ridge-SGD"]

TREE_MODELS = ["HistGradientBoosting"]

HEAVY_MODELS = ["XGBoost", "LightGBM", "CatBoost"]

LITE_MODELS = SGD_MODELS + TREE_MODELS + ["VotingRegressor"]

RESERVOIR_SIZE = 500_000

CONTEXT_BUFFER_ROWS = 50

SERIES_KEY = ["code", "sub_code", "horizon"]

VAL_TS_CUTOFF_FRAC = 0.85
