"""
predict.py
==========
Reusable prediction engine for BikeDemand AI.

Loads the serialized model artifact, performs standardized feature engineering,
and generates non-negative hourly bike rental demand forecasts. Used by both
the Streamlit web app and automated pytest suites.

Conceptual Reference:
"Forecasting Bike Rental Demand" by Jimmy Du, Rolland He, and Zhivko Zhechev.
"""

import os
from typing import Any, Dict, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd

from preprocessing import BikeDemandPreprocessor


DEFAULT_MODEL_PATH = os.path.join("models", "best_bike_model.joblib")

__all__ = [
    "DEFAULT_MODEL_PATH",
    "load_model_artifact",
    "classify_demand_level",
    "predict_demand",
    "get_historical_hourly_stats",
    "predict_next_24_hours",
    "generate_temperature_sensitivity",
]


def load_model_artifact(artifact_path: str = DEFAULT_MODEL_PATH) -> Dict[str, Any]:
    """Loads the serialized model package from disk.
    
    Parameters
    ----------
    artifact_path : str
        Path to the saved .joblib model bundle.
        
    Returns
    -------
    Dict[str, Any]
        Dictionary containing model, preprocessor, metrics, and metadata.
    """
    if not os.path.exists(artifact_path):
        raise FileNotFoundError(
            f"Model artifact not found at '{artifact_path}'. "
            "Please train the model first by running 'python train.py'."
        )
    try:
        artifact = joblib.load(artifact_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load model artifact from '{artifact_path}': {e}")
        
    required_keys = ["model", "preprocessor", "best_model_name"]
    for k in required_keys:
        if k not in artifact:
            raise KeyError(f"Invalid model artifact: missing required key '{k}'.")
            
    return artifact


def classify_demand_level(
    predicted_count: float,
    thresholds: Optional[Dict[str, float]] = None
) -> Tuple[str, str, str]:
    """Classifies predicted rental volume into plain-language operational demand tiers.
    
    Based on historical distribution percentiles (p25, p75, p90) from Capital Bikeshare.
    
    Returns
    -------
    Tuple[str, str, str]
        (level_name, color_hex, plain_language_description)
    """
    if thresholds is None:
        thresholds = {"low": 50.0, "moderate": 200.0, "high": 400.0}
        
    low_t = thresholds.get("low", 50.0)
    mod_t = thresholds.get("moderate", 200.0)
    high_t = thresholds.get("high", 400.0)
    
    if predicted_count < low_t:
        return (
            "Low Demand",
            "#64748B",  # Slate gray
            "Minimal rider activity. Typical during late nights, early mornings, or adverse storm conditions."
        )
    elif predicted_count < mod_t:
        return (
            "Moderate Demand",
            "#059669",  # Green
            "Steady flow of riders. Normal operational demand typical of daytime leisure or midday commute."
        )
    elif predicted_count < high_t:
        return (
            "High Demand",
            "#D97706",  # Amber
            "Significant station usage. Common during evening commutes or sunny weekend afternoons."
        )
    else:
        return (
            "Peak Demand",
            "#DC2626",  # Red
            "Extreme surge. Operators should prepare bike rebalancing trucks and ensure dock availability."
        )


def predict_demand(
    input_data: Union[Dict[str, Any], pd.DataFrame],
    artifact_path: str = DEFAULT_MODEL_PATH,
    artifact: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Generates an hourly bike rental forecast for a single observation or DataFrame.
    
    Parameters
    ----------
    input_data : Dict or pd.DataFrame
        Input features. Can include 'datetime', 'hour', 'season', 'weather',
        'temp', 'atemp', 'humidity', 'windspeed', 'workingday', 'holiday'.
    artifact_path : str
        Location of the model artifact file.
    artifact : Dict, optional
        Pre-loaded artifact dict (useful for high-speed repeated calls in Streamlit).
        
    Returns
    -------
    Dict[str, Any]
        Structured prediction output with count, classification, and metadata.
    """
    if artifact is None:
        artifact = load_model_artifact(artifact_path)
        
    model = artifact["model"]
    preprocessor: BikeDemandPreprocessor = artifact["preprocessor"]
    target_transform = artifact.get("target_transform", "log1p")
    model_name = artifact.get("best_model_name", "Trained Model")
    thresholds = artifact.get("demand_thresholds", {"low": 50.0, "moderate": 200.0, "high": 400.0})

    # Standardize input to DataFrame
    if isinstance(input_data, dict):
        df_input = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        df_input = input_data.copy()
    else:
        raise TypeError(f"input_data must be dict or DataFrame, received {type(input_data).__name__}")
        
    if df_input.empty:
        raise ValueError("input_data cannot be empty.")

    # Validate essential numerical limits
    if "temp" in df_input.columns:
        if (df_input["temp"] < -30).any() or (df_input["temp"] > 60).any():
            raise ValueError("Temperature must be within plausible range (-30°C to +60°C).")
    if "humidity" in df_input.columns:
        if (df_input["humidity"] < 0).any() or (df_input["humidity"] > 100).any():
            raise ValueError("Humidity must be within 0% to 100%.")
    if "windspeed" in df_input.columns:
        if (df_input["windspeed"] < 0).any():
            raise ValueError("Wind speed cannot be negative.")

    # Apply the exact fitted preprocessor
    try:
        X_processed = preprocessor.transform(df_input)
    except Exception as e:
        raise RuntimeError(f"Error during feature preprocessing: {e}")

    # Generate raw model prediction
    raw_pred = model.predict(X_processed)
    
    # Invert log1p if target was log-transformed during training
    if target_transform == "log1p":
        predicted_counts = np.expm1(raw_pred)
    else:
        predicted_counts = raw_pred
        
    # Strictly enforce physical reality: bike rentals cannot be negative
    predicted_counts = np.clip(predicted_counts, 0, None)
    
    # For single row requests, return detailed scalar payload
    if len(df_input) == 1:
        single_val = float(predicted_counts[0])
        tier_name, badge_color, tier_desc = classify_demand_level(single_val, thresholds)
        return {
            "prediction": round(single_val, 1),
            "prediction_int": int(round(single_val)),
            "demand_level": tier_name,
            "demand_color": badge_color,
            "interpretation": tier_desc,
            "model_name": model_name,
            "target_transform": target_transform,
            "raw_features": df_input.iloc[0].to_dict(),
        }
    else:
        # Batch predictions
        return {
            "predictions": np.round(predicted_counts, 1).tolist(),
            "predictions_int": np.round(predicted_counts).astype(int).tolist(),
            "model_name": model_name,
            "count": len(predicted_counts),
        }


def get_historical_hourly_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates granular historical hourly demand benchmarks from actual dataset records.
    
    Returns
    -------
    pd.DataFrame
        DataFrame indexed by hour (0 to 23) with overall mean, working day mean,
        weekend mean, and distribution quartiles.
    """
    temp_df = df.copy()
    if "hour" not in temp_df.columns and "datetime" in temp_df.columns:
        temp_df["hour"] = pd.to_datetime(temp_df["datetime"]).dt.hour
        
    stats = []
    for h in range(24):
        hour_records = temp_df[temp_df["hour"] == h]
        if hour_records.empty:
            stats.append({
                "hour": h,
                "overall_mean": 0.0,
                "overall_median": 0.0,
                "workingday_mean": 0.0,
                "weekend_mean": 0.0,
                "p25": 0.0,
                "p75": 0.0,
            })
            continue
            
        wd_records = hour_records[hour_records["workingday"] == 1]
        nwd_records = hour_records[hour_records["workingday"] == 0]
        
        stats.append({
            "hour": h,
            "overall_mean": round(float(hour_records["count"].mean()), 1),
            "overall_median": round(float(hour_records["count"].median()), 1),
            "workingday_mean": round(float(wd_records["count"].mean()) if not wd_records.empty else float(hour_records["count"].mean()), 1),
            "weekend_mean": round(float(nwd_records["count"].mean()) if not nwd_records.empty else float(hour_records["count"].mean()), 1),
            "p25": round(float(np.percentile(hour_records["count"], 25)), 1),
            "p75": round(float(np.percentile(hour_records["count"], 75)), 1),
        })
        
    return pd.DataFrame(stats).set_index("hour")


def predict_next_24_hours(
    start_datetime: Union[str, pd.Timestamp],
    base_features: Dict[str, Any],
    artifact: Optional[Dict[str, Any]] = None,
    artifact_path: str = DEFAULT_MODEL_PATH
) -> pd.DataFrame:
    """Generates continuous hourly bike demand predictions for the next 24 consecutive hours.
    
    Parameters
    ----------
    start_datetime : str or pd.Timestamp
        Starting date and hour of the 24-hour horizon.
    base_features : Dict[str, Any]
        Base meteorological inputs (temp, atemp, humidity, windspeed, weather, season, holiday).
        Serves as the weather baseline for future hours.
    artifact : Dict, optional
        Pre-loaded model artifact.
    artifact_path : str
        Path to model artifact file.
        
    Returns
    -------
    pd.DataFrame
        DataFrame containing 24 hourly rows with timestamp, hour, predicted_demand,
        demand_level, and formatting labels.
    """
    if artifact is None:
        artifact = load_model_artifact(artifact_path)
        
    model = artifact["model"]
    preprocessor: BikeDemandPreprocessor = artifact["preprocessor"]
    target_transform = artifact.get("target_transform", "log1p")
    thresholds = artifact.get("demand_thresholds", {"low": 50.0, "moderate": 200.0, "high": 400.0})

    dt_start = pd.to_datetime(start_datetime)
    rows = []
    
    holiday_flag = int(base_features.get("holiday", 0))
    season_val = int(base_features.get("season", 1))
    weather_val = int(base_features.get("weather", 1))
    temp_val = float(base_features.get("temp", 20.0))
    atemp_val = float(base_features.get("atemp", 20.0))
    hum_val = int(base_features.get("humidity", 50))
    wind_val = float(base_features.get("windspeed", 10.0))

    for i in range(24):
        dt_current = dt_start + pd.Timedelta(hours=i)
        dow = dt_current.dayofweek
        # A day is workingday if Monday-Friday (dow < 5) and not holiday
        workingday_val = 1 if (dow < 5 and holiday_flag == 0) else 0

        rows.append({
            "datetime": dt_current.strftime("%Y-%m-%d %H:%M:%S"),
            "season": season_val,
            "holiday": holiday_flag,
            "workingday": workingday_val,
            "weather": weather_val,
            "temp": temp_val,
            "atemp": atemp_val,
            "humidity": hum_val,
            "windspeed": wind_val,
            "_timestamp": dt_current,
            "_hour": dt_current.hour,
            "_step": i,
        })
        
    df_batch = pd.DataFrame(rows)
    
    # Preprocess features using exact fitted pipeline
    features_only = df_batch[["datetime", "season", "holiday", "workingday", "weather", "temp", "atemp", "humidity", "windspeed"]]
    X_processed = preprocessor.transform(features_only)
    
    raw_preds = model.predict(X_processed)
    if target_transform == "log1p":
        pred_counts = np.expm1(raw_preds)
    else:
        pred_counts = raw_preds
    pred_counts = np.clip(pred_counts, 0, None)
    
    results = []
    for idx, count_val in enumerate(pred_counts):
        c_float = float(round(count_val, 1))
        c_int = int(round(count_val))
        t_label, t_color, t_desc = classify_demand_level(c_float, thresholds)
        dt_obj = df_batch.loc[idx, "_timestamp"]
        hour_num = int(df_batch.loc[idx, "_hour"])
        step_num = int(df_batch.loc[idx, "_step"])
        
        # Readable label
        if step_num == 0:
            time_label = f"{hour_num:02d}:00 (Now)"
        else:
            time_label = f"{hour_num:02d}:00 (+{step_num}h)"
            
        results.append({
            "step": step_num,
            "timestamp": dt_obj,
            "datetime_str": dt_obj.strftime("%Y-%m-%d %H:%M"),
            "hour": hour_num,
            "time_label": time_label,
            "workingday": int(df_batch.loc[idx, "workingday"]),
            "predicted_demand": c_float,
            "predicted_demand_int": c_int,
            "demand_level": t_label,
            "demand_color": t_color,
            "interpretation": t_desc,
        })
        
    return pd.DataFrame(results)


def generate_temperature_sensitivity(
    base_features: Dict[str, Any],
    temp_min: float = 5.0,
    temp_max: float = 40.0,
    step: float = 1.0,
    artifact: Optional[Dict[str, Any]] = None,
    artifact_path: str = DEFAULT_MODEL_PATH
) -> pd.DataFrame:
    """Evaluates the model across an ambient temperature range holding other inputs fixed.
    
    Shows the non-linear relationship (inverted U-curve) between temperature and bike demand.
    """
    if artifact is None:
        artifact = load_model_artifact(artifact_path)
        
    model = artifact["model"]
    preprocessor: BikeDemandPreprocessor = artifact["preprocessor"]
    target_transform = artifact.get("target_transform", "log1p")

    temperatures = np.arange(temp_min, temp_max + step, step)
    rows = []
    temp_base = float(base_features.get("temp", 20.0))
    atemp_base = float(base_features.get("atemp", 20.0))
    diff = atemp_base - temp_base

    for t in temperatures:
        row = dict(base_features)
        row["temp"] = float(t)
        row["atemp"] = float(t + diff)
        rows.append(row)
        
    df_rows = pd.DataFrame(rows)
    X_processed = preprocessor.transform(df_rows)
    raw_preds = model.predict(X_processed)
    
    if target_transform == "log1p":
        counts = np.expm1(raw_preds)
    else:
        counts = raw_preds
    counts = np.clip(counts, 0, None)
    
    return pd.DataFrame({
        "temperature": np.round(temperatures, 1),
        "predicted_demand": np.round(counts, 1),
    })
