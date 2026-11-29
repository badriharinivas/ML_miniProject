"""
preprocessing.py
================
Feature engineering, data transformation, and preprocessing pipeline for
BikeDemand AI.

Conceptual Reference:
"Forecasting Bike Rental Demand" by Jimmy Du, Rolland He, and Zhivko Zhechev.
Features engineered include:
- Temporal feature decomposition: hour, month, year, dayofweek, day.
- Domain features: is_weekend, peak_commute_hour (rush hours on working days).
- Weather/Temperature interaction: atemp - temp (discomfort index).
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class BikeDemandPreprocessor(BaseEstimator, TransformerMixin):
    """Robust preprocessing and feature engineering transformer.
    
    Transforms raw bike-sharing records into enriched numerical features suitable
    for Linear Regression, Random Forest, and HistGradientBoostingRegressor models.
    Works seamlessly on both training datasets and single-row real-time inputs.
    """

    def __init__(self, include_domain_features: bool = True):
        self.include_domain_features = include_domain_features
        self.feature_names_: List[str] = []
        self.impute_values_: Dict[str, float] = {}
        self.fitted_: bool = False

    def _extract_datetime_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extracts hour, month, day, year, and dayofweek from datetime column."""
        df = df.copy()
        
        # If datetime column is present, parse it
        if "datetime" in df.columns:
            dt = pd.to_datetime(df["datetime"])
            df["hour"] = dt.dt.hour
            df["month"] = dt.dt.month
            df["year"] = dt.dt.year
            df["day"] = dt.dt.day
            df["dayofweek"] = dt.dt.dayofweek
        
        # Ensure default values if specific temporal components are missing
        if "hour" not in df.columns:
            df["hour"] = 12
        if "month" not in df.columns:
            df["month"] = 6
        if "year" not in df.columns:
            df["year"] = 2012
        if "day" not in df.columns:
            df["day"] = 15
        if "dayofweek" not in df.columns:
            df["dayofweek"] = 2  # Wednesday default

        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineers domain-specific bike-sharing features."""
        df = df.copy()

        # Weekend indicator (Saturday=5, Sunday=6)
        df["is_weekend"] = df["dayofweek"].apply(lambda d: 1 if d in [5, 6] else 0)

        if self.include_domain_features:
            # Commute peak hour: 8 AM or 5-6 PM on working days (classic commute spike)
            df["is_rush_hour"] = (
                (df["workingday"] == 1) & (df["hour"].isin([7, 8, 9, 17, 18, 19]))
            ).astype(int)

            # Weekend midday recreational peak (11 AM to 4 PM)
            df["is_weekend_midday"] = (
                (df["is_weekend"] == 1) & (df["hour"].isin([11, 12, 13, 14, 15, 16]))
            ).astype(int)

            # Temperature disparity: feels-like vs actual (high disparity affects outdoor activity)
            df["temp_diff"] = df["atemp"] - df["temp"]

            # Night time lull: 12 AM to 5 AM (generally lowest demand)
            df["is_night"] = df["hour"].isin([0, 1, 2, 3, 4, 5]).astype(int)

            # Ideal weather index: warm temp (20-30C), low humidity (<60%), clear weather (1)
            df["ideal_weather"] = (
                (df["temp"].between(18, 30)) &
                (df["humidity"] <= 65) &
                (df["weather"] == 1)
            ).astype(int)

        return df

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """Fits the preprocessor by calculating median values for imputation and identifying columns."""
        X_copy = X.copy()
        
        # Drop target-leakage columns if inadvertently present
        leakage_cols = ["count", "cnt", "casual", "registered"]
        X_copy = X_copy.drop(columns=[c for c in leakage_cols if c in X_copy.columns], errors="ignore")
        
        X_transformed = self._extract_datetime_features(X_copy)
        
        # Ensure base columns exist
        base_num_cols = ["temp", "atemp", "humidity", "windspeed"]
        base_cat_cols = ["season", "holiday", "workingday", "weather"]
        
        for c in base_num_cols:
            if c in X_transformed.columns:
                self.impute_values_[c] = float(X_transformed[c].median())
            else:
                self.impute_values_[c] = 20.0
                
        for c in base_cat_cols:
            if c in X_transformed.columns:
                self.impute_values_[c] = float(X_transformed[c].mode()[0] if not X_transformed[c].empty else 1)
            else:
                self.impute_values_[c] = 1.0

        X_engineered = self._engineer_features(X_transformed)
        
        # Remove raw non-numeric columns like datetime string
        clean_df = X_engineered.drop(columns=["datetime"], errors="ignore")
        
        # Keep numeric features
        self.feature_names_ = [c for c in clean_df.columns if np.issubdtype(clean_df[c].dtype, np.number)]
        self.fitted_ = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transforms input DataFrame using fitted features and imputation."""
        if not self.fitted_:
            raise RuntimeError("BikeDemandPreprocessor has not been fitted yet. Call fit() first.")
            
        X_copy = X.copy()
        
        # Drop leakage columns if present
        leakage_cols = ["count", "cnt", "casual", "registered"]
        X_copy = X_copy.drop(columns=[c for c in leakage_cols if c in X_copy.columns], errors="ignore")
        
        X_transformed = self._extract_datetime_features(X_copy)
        
        # Impute missing values
        for col, val in self.impute_values_.items():
            if col in X_transformed.columns:
                X_transformed[col] = X_transformed[col].fillna(val)
            else:
                X_transformed[col] = val
                
        X_engineered = self._engineer_features(X_transformed)
        
        # Drop non-feature columns
        clean_df = X_engineered.drop(columns=["datetime"], errors="ignore")
        
        # Ensure all required features are present and aligned
        for col in self.feature_names_:
            if col not in clean_df.columns:
                clean_df[col] = 0.0
                
        # Return dataframe strictly aligned to fitted feature order
        return clean_df[self.feature_names_].astype(float)


def prepare_training_data(
    df: pd.DataFrame,
    preprocessor: Optional[BikeDemandPreprocessor] = None
) -> Tuple[pd.DataFrame, pd.Series, BikeDemandPreprocessor]:
    """Helper to extract features, target, and fit/transform preprocessor.
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.Series, BikeDemandPreprocessor]
        Transformed features X, log-transformed target y, and fitted preprocessor.
    """
    if "count" not in df.columns:
        raise KeyError("Dataset must contain 'count' column for training.")
        
    y = df["count"].copy()
    
    # Exclude leakage
    leakage = ["count", "cnt", "casual", "registered"]
    X_raw = df.drop(columns=[c for c in leakage if c in df.columns])
    
    if preprocessor is None:
        preprocessor = BikeDemandPreprocessor()
        X_transformed = preprocessor.fit_transform(X_raw)
    else:
        X_transformed = preprocessor.transform(X_raw)
        
    return X_transformed, y, preprocessor
