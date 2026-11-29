"""
test_prediction.py
==================
Automated test suite for model artifact loading, input validation,
non-negative predictions, and inference pipelines.
"""

import os
import pytest
import pandas as pd

from predict import classify_demand_level, load_model_artifact, predict_demand


MODEL_PATH = os.path.join("models", "best_bike_model.joblib")


def test_load_model_artifact():
    """Verify saved model artifact can be properly loaded and has required components."""
    assert os.path.exists(MODEL_PATH), "Model artifact file must exist for prediction tests."
    artifact = load_model_artifact(MODEL_PATH)
    
    assert "model" in artifact
    assert "preprocessor" in artifact
    assert "best_model_name" in artifact
    assert "metrics" in artifact
    assert artifact["best_model_name"] in ["HistGradientBoosting", "Random Forest", "Linear Regression"]


def test_single_prediction_format_and_non_negative():
    """Verify single-row prediction format, demand classification, and non-negativity."""
    sample_input = {
        "datetime": "2012-09-15 08:00:00",
        "season": 3,
        "holiday": 0,
        "workingday": 1,
        "weather": 1,
        "temp": 24.0,
        "atemp": 28.0,
        "humidity": 65,
        "windspeed": 12.0
    }
    
    result = predict_demand(sample_input, artifact_path=MODEL_PATH)
    
    assert "prediction" in result
    assert "prediction_int" in result
    assert "demand_level" in result
    assert "demand_color" in result
    assert "interpretation" in result
    
    # CRITICAL: Non-negativity check
    assert result["prediction"] >= 0.0
    assert result["prediction_int"] >= 0
    assert isinstance(result["prediction"], float)
    assert isinstance(result["prediction_int"], int)


def test_batch_prediction():
    """Verify multiple rows can be passed as a DataFrame and return formatted array."""
    df_batch = pd.DataFrame([
        {
            "datetime": "2012-09-15 02:00:00",
            "season": 3,
            "holiday": 0,
            "workingday": 0,
            "weather": 2,
            "temp": 18.0,
            "atemp": 18.0,
            "humidity": 80,
            "windspeed": 5.0
        },
        {
            "datetime": "2012-09-15 17:00:00",
            "season": 3,
            "holiday": 0,
            "workingday": 1,
            "weather": 1,
            "temp": 27.0,
            "atemp": 30.0,
            "humidity": 45,
            "windspeed": 10.0
        }
    ])
    
    result = predict_demand(df_batch, artifact_path=MODEL_PATH)
    
    assert "predictions" in result
    assert len(result["predictions"]) == 2
    assert all(p >= 0 for p in result["predictions"])
    # 5pm rush hour prediction should be strictly higher than 2am lull
    assert result["predictions"][1] > result["predictions"][0]


def test_demand_level_classification():
    """Verify demand tier thresholds and labels."""
    thresholds = {"low": 50.0, "moderate": 200.0, "high": 400.0}
    
    tier_low, color_low, _ = classify_demand_level(20.0, thresholds)
    assert tier_low == "Low Demand"
    
    tier_mod, color_mod, _ = classify_demand_level(120.0, thresholds)
    assert tier_mod == "Moderate Demand"
    
    tier_high, color_high, _ = classify_demand_level(300.0, thresholds)
    assert tier_high == "High Demand"
    
    tier_peak, color_peak, _ = classify_demand_level(550.0, thresholds)
    assert tier_peak == "Peak Demand"


def test_input_validation_temperature_error():
    """Ensure unrealistic temperatures raise helpful ValueError."""
    invalid_input = {
        "datetime": "2012-09-15 12:00:00",
        "season": 3,
        "holiday": 0,
        "workingday": 1,
        "weather": 1,
        "temp": 85.0,  # Unrealistic 85C
        "atemp": 90.0,
        "humidity": 50,
        "windspeed": 10.0
    }
    with pytest.raises(ValueError, match="Temperature must be within plausible range"):
        predict_demand(invalid_input, artifact_path=MODEL_PATH)


def test_input_validation_humidity_error():
    """Ensure out-of-range humidity raises ValueError."""
    invalid_input = {
        "datetime": "2012-09-15 12:00:00",
        "season": 3,
        "holiday": 0,
        "workingday": 1,
        "weather": 1,
        "temp": 25.0,
        "atemp": 27.0,
        "humidity": 140,  # > 100%
        "windspeed": 10.0
    }
    with pytest.raises(ValueError, match="Humidity must be within 0% to 100%"):
        predict_demand(invalid_input, artifact_path=MODEL_PATH)


def test_missing_model_file_error():
    """Ensure helpful FileNotFoundError when model path is nonexistent."""
    with pytest.raises(FileNotFoundError, match="Model artifact not found"):
        load_model_artifact("models/nonexistent_model.joblib")


def test_predict_next_24_hours():
    """Verify 24-hour continuous forecasting returns 24 valid hourly predictions."""
    from predict import predict_next_24_hours
    
    base_input = {
        "season": 3,
        "holiday": 0,
        "workingday": 1,
        "weather": 1,
        "temp": 24.0,
        "atemp": 26.0,
        "humidity": 60,
        "windspeed": 10.0
    }
    
    forecast_df = predict_next_24_hours("2026-10-12 17:00:00", base_input, artifact_path=MODEL_PATH)
    
    assert len(forecast_df) == 24
    assert "predicted_demand" in forecast_df.columns
    assert "time_label" in forecast_df.columns
    assert "demand_level" in forecast_df.columns
    assert (forecast_df["predicted_demand"] >= 0).all()
    # First row is step 0 (17:00)
    assert forecast_df["hour"].iloc[0] == 17
    # Last row is step 23 (16:00 next day)
    assert forecast_df["hour"].iloc[-1] == 16


def test_historical_hourly_stats():
    """Verify historical hourly benchmarks calculation across 24 hours."""
    from predict import get_historical_hourly_stats
    
    sample_df = pd.DataFrame({
        "datetime": ["2012-05-01 08:00:00", "2012-05-02 08:00:00", "2012-05-01 17:00:00"],
        "workingday": [1, 1, 1],
        "count": [200, 300, 500]
    })
    
    stats = get_historical_hourly_stats(sample_df)
    assert len(stats) == 24
    assert stats.loc[8, "overall_mean"] == 250.0
    assert stats.loc[17, "overall_mean"] == 500.0


def test_temperature_sensitivity():
    """Verify continuous temperature sensitivity calculation."""
    from predict import generate_temperature_sensitivity
    
    base_input = {
        "datetime": "2026-10-12 17:00:00",
        "season": 3,
        "holiday": 0,
        "workingday": 1,
        "weather": 1,
        "temp": 25.0,
        "atemp": 27.0,
        "humidity": 50,
        "windspeed": 12.0
    }
    
    sens_df = generate_temperature_sensitivity(base_input, temp_min=10.0, temp_max=35.0, step=5.0, artifact_path=MODEL_PATH)
    assert len(sens_df) == 6  # 10, 15, 20, 25, 30, 35
    assert (sens_df["predicted_demand"] >= 0).all()

