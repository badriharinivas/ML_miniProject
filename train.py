"""
train.py
========
Machine learning training, evaluation, comparison, and serialization pipeline
for BikeDemand AI.

Conceptual Reference:
"Forecasting Bike Rental Demand" by Jimmy Du, Rolland He, and Zhivko Zhechev.

Models Compared:
1. Linear Regression (Baseline)
2. Random Forest Regressor (Nonlinear Ensemble)
3. HistGradientBoostingRegressor (Gradient Boosted Decision Trees)

Validation Strategy:
Chronological 80/20 train/validation split respecting temporal causality.
Metric for model selection: RMSLE (Root Mean Squared Logarithmic Error).
"""

import json
import os
import time
from typing import Any, Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from data_loader import load_dataset, separate_features_and_target
from evaluation import evaluate_predictions
from preprocessing import BikeDemandPreprocessor
from visualization import generate_all_eda_plots, plot_actual_vs_predicted


RANDOM_SEED = 42
MODELS_DIR = "models"
REPORTS_DIR = "reports"
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "best_bike_model.joblib")


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Splits dataset chronologically into train and validation sets.
    
    In time series and demand forecasting, random k-fold splitting introduces
    lookahead leakage. Chronological splitting simulates the real-world operational
    setting: training on historical records and evaluating on future unseen demand.
    """
    df_sorted = df.sort_values("datetime").reset_index(drop=True)
    split_idx = int(len(df_sorted) * train_ratio)
    
    train_df = df_sorted.iloc[:split_idx].copy()
    val_df = df_sorted.iloc[split_idx:].copy()
    
    return train_df, val_df


def train_and_compare_models(data_path: str = "data/train.csv") -> Dict[str, Any]:
    """Orchestrates dataset loading, feature engineering, model training,
    multi-model evaluation, and serialization of the best model.
    """
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    
    print("=" * 65)
    print("  BikeDemand AI - Model Training & Evaluation Pipeline")
    print("=" * 65)
    
    # 1. Load dataset
    print(f"\n[1/6] Loading dataset from '{data_path}'...")
    raw_df = load_dataset(default_path=data_path)
    print(f"      Total records loaded: {len(raw_df):,} rows, {raw_df.shape[1]} columns")
    if raw_df.attrs.get("is_synthetic"):
        print("      [NOTE] Using synthetic dataset for demonstration/fallback.")

    # 2. Chronological Split
    print("\n[2/6] Performing chronological 80/20 train-validation split...")
    train_df, val_df = chronological_split(raw_df, train_ratio=0.8)
    print(f"      Training set:   {len(train_df):,} records ({train_df['datetime'].min()} to {train_df['datetime'].max()})")
    print(f"      Validation set: {len(val_df):,} records ({val_df['datetime'].min()} to {val_df['datetime'].max()})")

    # 3. Preprocessing and Anti-Leakage Feature Extraction
    print("\n[3/6] Fitting feature preprocessor on training data...")
    X_train_raw, y_train = separate_features_and_target(train_df, "count")
    X_val_raw, y_val = separate_features_and_target(val_df, "count")
    
    preprocessor = BikeDemandPreprocessor(include_domain_features=True)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)
    
    print(f"      Engineered feature count: {len(preprocessor.feature_names_)}")
    print(f"      Features: {', '.join(preprocessor.feature_names_)}")
    
    # Target transformation: log1p stabilizes variance and optimizes RMSLE directly
    y_train_log = np.log1p(y_train)

    # 4. Define candidate models
    candidate_models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=16,
            min_samples_split=4,
            random_state=RANDOM_SEED,
            n_jobs=2
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=100,
            max_depth=8,
            learning_rate=0.1,
            random_state=RANDOM_SEED
        )
    }

    print("\n[4/6] Training and benchmarking candidate models...")
    comparison_results = []
    trained_instances = {}
    val_predictions = {}

    for name, model in candidate_models.items():
        print(f"      Training {name}...", end=" ", flush=True)
        t0 = time.time()
        model.fit(X_train, y_train_log)
        elapsed = time.time() - t0
        
        # Predict on validation set and invert log1p
        pred_log = model.predict(X_val)
        pred_count = np.clip(np.expm1(pred_log), 0, None)
        
        metrics = evaluate_predictions(y_val, pred_count)
        metrics["training_time_sec"] = round(elapsed, 3)
        metrics["model_name"] = name
        
        comparison_results.append(metrics)
        trained_instances[name] = model
        val_predictions[name] = pred_count
        
        print(f"Done in {elapsed:.2f}s | RMSLE: {metrics['rmsle']:.4f} | MAE: {metrics['mae']:.2f} | RMSE: {metrics['rmse']:.2f}")

    # Convert results to DataFrame
    comparison_df = pd.DataFrame(comparison_results).sort_values("rmsle").reset_index(drop=True)
    
    # Save comparison reports
    comparison_csv_path = os.path.join(REPORTS_DIR, "model_comparison.csv")
    comparison_json_path = os.path.join(REPORTS_DIR, "model_comparison.json")
    comparison_df.to_csv(comparison_csv_path, index=False)
    with open(comparison_json_path, "w", encoding="utf-8") as f:
        json.dump(comparison_results, f, indent=4)
        
    print("\n[5/6] Model Leaderboard (Ranked by Validation RMSLE):")
    print("-" * 65)
    print(comparison_df[["model_name", "rmsle", "mae", "rmse", "training_time_sec"]].to_string(index=False))
    print("-" * 65)

    # Identify best model
    best_row = comparison_df.iloc[0]
    best_name = best_row["model_name"]
    best_model = trained_instances[best_name]
    best_preds = val_predictions[best_name]
    print(f"      Winner: '{best_name}' with lowest RMSLE = {best_row['rmsle']:.4f}")

    # Calculate operational demand thresholds from training distribution percentiles
    p25 = float(np.percentile(y_train, 25))
    p75 = float(np.percentile(y_train, 75))
    p90 = float(np.percentile(y_train, 90))
    thresholds = {"low": round(p25, 1), "moderate": round(p75, 1), "high": round(p90, 1)}

    # 5. Serialize best model artifact
    print(f"\n[6/6] Saving model bundle to '{BEST_MODEL_PATH}'...")
    artifact_payload = {
        "model": best_model,
        "preprocessor": preprocessor,
        "best_model_name": best_name,
        "target_transform": "log1p",
        "feature_names": preprocessor.feature_names_,
        "metrics": best_row.to_dict(),
        "all_metrics": comparison_results,
        "demand_thresholds": thresholds,
        "train_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
    }
    joblib.dump(artifact_payload, BEST_MODEL_PATH)
    print(f"      Artifact saved successfully ({os.path.getsize(BEST_MODEL_PATH) / 1024:.1f} KB).")

    # Generate EDA plots & actual vs predicted chart
    print("\n[+] Generating and saving visual reports to 'reports/'...")
    generate_all_eda_plots(raw_df, reports_dir=REPORTS_DIR)
    plot_actual_vs_predicted(
        y_val,
        best_preds,
        model_name=best_name,
        save_path=os.path.join(REPORTS_DIR, "actual_vs_predicted.png")
    )
    print("    All 8 visual reports saved successfully!")
    print("\n" + "=" * 65)
    print("  Training Completed Successfully! Ready for Streamlit App.")
    print("=" * 65)

    return artifact_payload


if __name__ == "__main__":
    train_and_compare_models()
