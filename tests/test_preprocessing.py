"""
test_preprocessing.py
=====================
Automated test suite for data loading, column mapping, datetime extraction,
anti-leakage guards, and preprocessing pipelines.
"""

import numpy as np
import pandas as pd
import pytest

from data_loader import (
    generate_synthetic_dataset,
    load_dataset,
    separate_features_and_target,
    standardize_columns,
)
from preprocessing import BikeDemandPreprocessor


def test_uci_column_mapping():
    """Verify that UCI bike sharing format is correctly mapped to canonical schema."""
    uci_df = pd.DataFrame({
        "dteday": ["2011-01-01", "2011-01-01"],
        "hr": [0, 1],
        "season": [1, 1],
        "yr": [0, 0],
        "mnth": [1, 1],
        "holiday": [0, 0],
        "weekday": [6, 6],
        "workingday": [0, 0],
        "weathersit": [1, 2],
        "temp": [0.24, 0.22],
        "atemp": [0.28, 0.27],
        "hum": [0.81, 0.80],
        "windspeed": [0.0, 0.1],
        "casual": [3, 8],
        "registered": [13, 32],
        "cnt": [16, 40]
    })
    
    std_df = standardize_columns(uci_df)
    
    assert "count" in std_df.columns
    assert "humidity" in std_df.columns
    assert "weather" in std_df.columns
    assert "datetime" in std_df.columns
    # Check that normalized temperature was unscaled (0.24 * 41 ~ 9.84)
    assert std_df["temp"].iloc[0] > 1.0


def test_anti_leakage_feature_separation():
    """CRITICAL: Ensure casual, registered, and count are removed to prevent target leakage."""
    df = pd.DataFrame({
        "datetime": ["2011-01-01 00:00:00"],
        "season": [1],
        "holiday": [0],
        "workingday": [0],
        "weather": [1],
        "temp": [9.84],
        "atemp": [14.395],
        "humidity": [81],
        "windspeed": [0],
        "casual": [3],
        "registered": [13],
        "count": [16]
    })
    
    X, y = separate_features_and_target(df, "count")
    
    assert y.iloc[0] == 16
    assert "count" not in X.columns
    assert "cnt" not in X.columns
    assert "casual" not in X.columns
    assert "registered" not in X.columns
    assert "temp" in X.columns


def test_datetime_feature_extraction():
    """Ensure temporal components and domain features are reliably engineered."""
    df = pd.DataFrame({
        "datetime": ["2011-05-18 08:00:00", "2011-05-21 14:00:00"],  # Wed 8am (rush) & Sat 2pm (weekend midday)
        "season": [2, 2],
        "holiday": [0, 0],
        "workingday": [1, 0],
        "weather": [1, 1],
        "temp": [22.0, 26.0],
        "atemp": [25.0, 28.0],
        "humidity": [50, 45],
        "windspeed": [10.0, 12.0],
    })
    
    preprocessor = BikeDemandPreprocessor(include_domain_features=True)
    X_trans = preprocessor.fit_transform(df)
    
    assert "hour" in X_trans.columns
    assert "dayofweek" in X_trans.columns
    assert "is_rush_hour" in X_trans.columns
    assert "is_weekend" in X_trans.columns
    
    # First row: Wednesday 8am on workingday -> rush hour = 1, weekend = 0
    assert X_trans["is_rush_hour"].iloc[0] == 1.0
    assert X_trans["is_weekend"].iloc[0] == 0.0
    
    # Second row: Saturday 2pm -> weekend midday = 1, rush hour = 0
    assert X_trans["is_rush_hour"].iloc[1] == 0.0
    assert X_trans["is_weekend"].iloc[1] == 1.0


def test_synthetic_data_generation():
    """Verify fallback synthetic dataset conforms to schema requirements."""
    df_synth = generate_synthetic_dataset(n_samples=50)
    
    assert len(df_synth) == 50
    assert "datetime" in df_synth.columns
    assert "count" in df_synth.columns
    assert (df_synth["count"] >= 0).all()
    assert df_synth.attrs.get("is_synthetic") is True


def test_missing_value_imputation():
    """Ensure missing numerical features are gracefully imputed without raising errors."""
    train_df = pd.DataFrame({
        "datetime": ["2011-01-01 00:00:00", "2011-01-01 01:00:00"],
        "season": [1, 1],
        "holiday": [0, 0],
        "workingday": [0, 0],
        "weather": [1, 1],
        "temp": [10.0, 20.0],
        "atemp": [12.0, 22.0],
        "humidity": [60, 80],
        "windspeed": [5.0, 15.0]
    })
    
    preprocessor = BikeDemandPreprocessor()
    preprocessor.fit(train_df)
    
    # Row with NaN in temp and humidity
    test_row = pd.DataFrame({
        "datetime": ["2011-01-01 02:00:00"],
        "season": [1],
        "holiday": [0],
        "workingday": [0],
        "weather": [1],
        "temp": [np.nan],
        "atemp": [15.0],
        "humidity": [np.nan],
        "windspeed": [10.0]
    })
    
    trans_row = preprocessor.transform(test_row)
    assert not trans_row.isna().any().any()
    # Check that temp was imputed with median (15.0)
    assert trans_row["temp"].iloc[0] == 15.0
