"""
data_loader.py
==============
Data loading, schema standardization, column mapping, and dataset preparation
for the BikeDemand AI application.

Conceptual Reference:
"Forecasting Bike Rental Demand" by Jimmy Du, Rolland He, and Zhivko Zhechev.
"""

import os
from typing import Optional, Tuple, Union
import numpy as np
import pandas as pd


# Canonical column mappings from alternative datasets (e.g., UCI Bike Sharing hourly)
COLUMN_ALIASES = {
    "dteday": "datetime",
    "cnt": "count",
    "hum": "humidity",
    "weathersit": "weather",
    "hr": "hour",
    "mnth": "month",
    "yr": "year",
    "weekday": "dayofweek",
}

# Semantic dictionary mappings for reporting and human-readable UI
SEASON_NAMES = {
    1: "Spring",
    2: "Summer",
    3: "Fall",
    4: "Winter",
}

WEATHER_NAMES = {
    1: "Clear / Few Clouds",
    2: "Mist / Cloudy",
    3: "Light Snow / Light Rain",
    4: "Heavy Rain / Snow / Fog",
}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardizes dataset column names and values to a unified schema.
    
    Supports both Kaggle Bike Sharing Demand and UCI Bike Sharing formats.
    """
    df = df.copy()
    
    # Strip whitespace and convert lower case for robust mapping
    df.columns = [c.strip().lower() for c in df.columns]
    
    # Rename known aliases
    rename_dict = {}
    for col in df.columns:
        if col in COLUMN_ALIASES:
            rename_dict[col] = COLUMN_ALIASES[col]
    if rename_dict:
        df = df.rename(columns=rename_dict)
    
    # If dteday + hour exist without full datetime column, construct datetime
    if "datetime" not in df.columns:
        if "dteday" in df.columns and "hour" in df.columns:
            df["datetime"] = pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hour"], unit="h")
        elif "date" in df.columns:
            df["datetime"] = pd.to_datetime(df["date"])
            
    # Check if normalized values (e.g. from UCI dataset where temp is in [0, 1])
    if "temp" in df.columns and df["temp"].max() <= 1.0 and df["temp"].min() >= 0:
        # UCI normalization: temp * 41, atemp * 50, hum * 100, windspeed * 67
        df["temp"] = df["temp"] * 41.0
        if "atemp" in df.columns and df["atemp"].max() <= 1.0:
            df["atemp"] = df["atemp"] * 50.0
        if "humidity" in df.columns and df["humidity"].max() <= 1.0:
            df["humidity"] = df["humidity"] * 100.0
        if "windspeed" in df.columns and df["windspeed"].max() <= 1.0:
            df["windspeed"] = df["windspeed"] * 67.0

    return df


def generate_synthetic_dataset(n_samples: int = 1500, random_seed: int = 42) -> pd.DataFrame:
    """Generates a realistic synthetic bike rental dataset strictly for testing and fallbacks.
    
    Clearly tagged as synthetic data so results are never misrepresented as real-world.
    """
    rng = np.random.default_rng(random_seed)
    base_dates = pd.date_range("2011-01-01", periods=n_samples, freq="h")
    
    hours = base_dates.hour
    dayofweeks = base_dates.dayofweek
    months = base_dates.month
    
    # Synthetic seasons: 1=Spring(Mar-May), 2=Summer(Jun-Aug), 3=Fall(Sep-Nov), 4=Winter(Dec-Feb)
    seasons = [1 if m in [3, 4, 5] else 2 if m in [6, 7, 8] else 3 if m in [9, 10, 11] else 4 for m in months]
    workingdays = [1 if d < 5 else 0 for d in dayofweeks]
    holidays = [1 if rng.random() < 0.03 else 0 for _ in range(n_samples)]
    
    # Realistic weather probabilities: 65% clear, 25% misty, 9% light rain, 1% heavy rain
    weathers = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.65, 0.25, 0.09, 0.01])
    
    # Temperature varying cyclically with month and hour
    temps = 18 + 10 * np.sin(2 * np.pi * (months - 3) / 12) + 5 * np.sin(2 * np.pi * (hours - 8) / 24) + rng.normal(0, 2, n_samples)
    temps = np.clip(temps, 1.0, 42.0)
    atemps = temps + rng.normal(1.5, 1.5, n_samples)
    
    humidities = np.clip(60 + 20 * np.sin(2 * np.pi * (hours + 4) / 24) + rng.normal(0, 10, n_samples), 10, 100)
    windspeeds = np.clip(12 + rng.normal(0, 6, n_samples), 0, 50)
    
    # Synthetic demand pattern:
    # Working days: commuter peaks at 8am and 5-6pm
    # Weekends: broad midday peak 12pm-4pm
    counts = []
    for h, wd, temp, wthr, hum in zip(hours, workingdays, temps, weathers, humidities):
        if wd == 1:
            commute_factor = 250 * np.exp(-((h - 8)**2) / 2.5) + 320 * np.exp(-((h - 17.5)**2) / 3.5)
            base = 35 + commute_factor
        else:
            leisure_factor = 280 * np.exp(-((h - 14)**2) / 12)
            base = 25 + leisure_factor
            
        weather_mult = {1: 1.1, 2: 0.9, 3: 0.5, 4: 0.1}[wthr]
        temp_mult = np.clip(temp / 20.0, 0.4, 1.4)
        hum_mult = np.clip(1.2 - (hum / 150.0), 0.5, 1.1)
        
        expected = (base * weather_mult * temp_mult * hum_mult) + rng.normal(0, 15)
        counts.append(int(max(1, round(expected))))
        
    df = pd.DataFrame({
        "datetime": base_dates,
        "season": seasons,
        "holiday": holidays,
        "workingday": workingdays,
        "weather": weathers,
        "temp": np.round(temps, 2),
        "atemp": np.round(atemps, 2),
        "humidity": np.round(humidities, 0).astype(int),
        "windspeed": np.round(windspeeds, 4),
        "count": counts,
    })
    df.attrs["is_synthetic"] = True
    return df


def load_dataset(
    source: Optional[Union[str, pd.DataFrame, os.PathLike]] = None,
    default_path: str = "data/train.csv",
) -> pd.DataFrame:
    """Loads and standardizes the bike sharing dataset.
    
    Parameters
    ----------
    source : str, DataFrame, or PathLike, optional
        File path, CSV buffer, or existing DataFrame. If None, tries default_path.
    default_path : str
        Default fallback location on disk.
        
    Returns
    -------
    pd.DataFrame
        Standardized DataFrame ready for preprocessing.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    elif source is not None:
        try:
            df = pd.read_csv(source)
        except Exception as e:
            raise ValueError(f"Failed to read CSV from provided source: {e}")
    elif os.path.exists(default_path):
        df = pd.read_csv(default_path)
    elif os.path.exists("data/hour.csv"):
        df = pd.read_csv("data/hour.csv")
    else:
        # Fallback to generating synthetic data to guarantee system functionality
        print("[WARNING] Real dataset not found at default location. Generating synthetic test dataset.")
        return generate_synthetic_dataset()
        
    df = standardize_columns(df)
    
    # Ensure datetime format
    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        # Drop rows where datetime couldn't be parsed
        df = df.dropna(subset=["datetime"]).reset_index(drop=True)
        
    return df


def separate_features_and_target(
    df: pd.DataFrame,
    target_col: str = "count"
) -> Tuple[pd.DataFrame, pd.Series]:
    """Splits dataset into feature DataFrame X and target Series y.
    
    CRITICAL ANTI-LEAKAGE RULE:
    Explicitly removes 'count', 'casual', and 'registered' from features X.
    In bike sharing systems, count = casual + registered. Using casual or registered
    as inputs during training would constitute catastrophic target leakage.
    """
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame columns: {list(df.columns)}")
        
    y = df[target_col].copy()
    
    # Exclude target and all sub-components of target
    leakage_cols = ["count", "cnt", "casual", "registered"]
    drop_cols = [c for c in leakage_cols if c in df.columns]
    
    X = df.drop(columns=drop_cols)
    return X, y
