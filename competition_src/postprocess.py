import numpy as np
import pandas as pd
from typing import List, Optional, Union

def apply_volatility_matching(
    predictions: Union[np.ndarray, pd.Series],
    target_std: float,
    current_std: Optional[float] = None
) -> Union[np.ndarray, pd.Series]:
    """
    Scale predictions to match a target standard deviation (volatility).
    
    Args:
        predictions: Array or Series of predictions.
        target_std: The desired standard deviation.
        current_std: Optional. If provided, use this as the current std dev 
                     instead of calculating it from predictions.
    
    Returns:
        Scaled predictions with std dev approx matching target_std.
    """
    if current_std is None:
        current_std = np.std(predictions)
        
    if current_std < 1e-9:
        # Avoid division by zero if predictions are constant
        return predictions
        
    scale = target_std / current_std
    return predictions * scale

def match_ensemble_volatility(
    ensemble_df: pd.DataFrame,
    component_cols: List[str],
    ensemble_col: str = "prediction"
) -> pd.Series:
    """
    Scale the ensemble prediction to match the average volatility
    of its component models.
    
    Rationale: Averaging models reduces variance (volatility). In financial
    time-series, preserving volatility is often important. This function
    restores the ensemble's volatility to the average level of its components.
    
    Args:
        ensemble_df: DataFrame containing ensemble and component predictions.
        component_cols: List of column names for component model predictions.
        ensemble_col: Name of the ensemble prediction column.
        
    Returns:
        Series containing the volatility-matched ensemble predictions.
    """
    if len(component_cols) < 1:
        return ensemble_df[ensemble_col]
        
    # Calculate average std dev of component models
    avg_component_std = ensemble_df[component_cols].std().mean()
    
    # Calculate current ensemble std dev
    ensemble_std = ensemble_df[ensemble_col].std()
    
    return apply_volatility_matching(
        ensemble_df[ensemble_col], 
        target_std=avg_component_std, 
        current_std=ensemble_std
    )
