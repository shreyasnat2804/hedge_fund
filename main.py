"""Legacy entrypoint (intentionally no __main__ block).

Use competition_lib.run_pipeline() from notebooks or scripts.
"""

from competition_lib import (
    FeatureValidator,
    WeightedMSELoss,
    preprocess_data,
    weighted_rmse_score,
    verify_submission_df,
    parse_args,
    run_pipeline,
    run_pipeline_per_model,
    run_postprocessing,
    build_models,
    build_voting_regressor,
    select_models,
    limit_df,
    log_model_stats,
    LITE_MODELS,
    HEAVY_MODELS,
    SGD_MODELS,
    TREE_MODELS,
    RESERVOIR_SIZE,
)

__all__ = [
    "FeatureValidator",
    "WeightedMSELoss",
    "preprocess_data",
    "weighted_rmse_score",
    "verify_submission_df",
    "parse_args",
    "run_pipeline",
    "run_pipeline_per_model",
    "run_postprocessing",
    "build_models",
    "build_voting_regressor",
    "select_models",
    "limit_df",
    "log_model_stats",
    "LITE_MODELS",
    "HEAVY_MODELS",
    "SGD_MODELS",
    "TREE_MODELS",
    "RESERVOIR_SIZE",
]
