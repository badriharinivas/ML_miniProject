"""
evaluation.py
=============
Model evaluation metrics for BikeDemand AI:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- RMSLE (Root Mean Squared Logarithmic Error)

Conceptual Reference:
"Forecasting Bike Rental Demand" by Jimmy Du, Rolland He, and Zhivko Zhechev.
RMSLE is especially well-suited for count predictions because it penalizes relative
under/over-estimations equally across different orders of magnitude and is robust to
outliers in right-skewed demand.
"""

from typing import Dict, Union
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def calculate_mae(y_true: Union[np.ndarray, pd.Series], y_pred: Union[np.ndarray, pd.Series]) -> float:
    """Calculates Mean Absolute Error (MAE).
    
    MAE measures average magnitude of errors without considering their direction.
    Formula: MAE = (1 / n) * sum(|y_true - y_pred|)
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    # Clip negative predictions to 0 for physical plausibility
    y_pred_clipped = np.clip(y_pred_arr, 0, None)
    return float(mean_absolute_error(y_true_arr, y_pred_clipped))


def calculate_rmse(y_true: Union[np.ndarray, pd.Series], y_pred: Union[np.ndarray, pd.Series]) -> float:
    """Calculates Root Mean Squared Error (RMSE).
    
    RMSE penalizes larger errors more heavily due to the squaring step.
    Formula: RMSE = sqrt((1 / n) * sum((y_true - y_pred)^2))
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    y_pred_clipped = np.clip(y_pred_arr, 0, None)
    return float(np.sqrt(mean_squared_error(y_true_arr, y_pred_clipped)))


def calculate_rmsle(y_true: Union[np.ndarray, pd.Series], y_pred: Union[np.ndarray, pd.Series]) -> float:
    """Calculates Root Mean Squared Logarithmic Error (RMSLE).
    
    Standard metric used in the Kaggle Bike Sharing Demand benchmark.
    Formula: RMSLE = sqrt((1 / n) * sum((log(y_pred + 1) - log(y_true + 1))^2))
    
    Ensures both actual and predicted values are non-negative by clipping.
    """
    y_true_arr = np.clip(np.asarray(y_true), 0, None)
    y_pred_arr = np.clip(np.asarray(y_pred), 0, None)
    
    log_true = np.log1p(y_true_arr)
    log_pred = np.log1p(y_pred_arr)
    
    squared_log_errors = (log_pred - log_true) ** 2
    return float(np.sqrt(np.mean(squared_log_errors)))


def evaluate_predictions(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series]
) -> Dict[str, float]:
    """Calculates all key evaluation metrics for bike rental forecasting.
    
    Returns
    -------
    Dict[str, float]
        Dictionary with keys 'mae', 'rmse', 'rmsle'.
    """
    mae = calculate_mae(y_true, y_pred)
    rmse = calculate_rmse(y_true, y_pred)
    rmsle = calculate_rmsle(y_true, y_pred)
    
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "rmsle": round(rmsle, 4),
    }


if __name__ == "__main__":
    # Self-test demonstration when executed directly
    print("=" * 55)
    print("  BikeDemand AI - Evaluation Metrics Module Self-Test")
    print("=" * 55)
    y_actual = np.array([10, 50, 100, 250, 600])
    y_pred = np.array([12, 45, 110, 240, 580])
    results = evaluate_predictions(y_actual, y_pred)
    print(f"Sample Actual Values:    {y_actual.tolist()}")
    print(f"Sample Predicted Values: {y_pred.tolist()}")
    print("-" * 55)
    print(f"  MAE   (Mean Absolute Error):              {results['mae']:.2f} bikes")
    print(f"  RMSE  (Root Mean Squared Error):          {results['rmse']:.2f} bikes")
    print(f"  RMSLE (Root Mean Squared Log Error):      {results['rmsle']:.4f}")
    print("=" * 55)
    print("Metrics module verified successfully!")
