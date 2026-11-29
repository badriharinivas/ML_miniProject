"""
visualization.py
================
Visualizations and exploratory data analysis (EDA) generator for BikeDemand AI.
Produces publication-quality plots using Matplotlib & Seaborn and saves them
to the reports/ directory.

Plots implemented:
1. Bike rental count distribution (count_distribution.png)
2. Average rentals by hour (average_rentals_by_hour.png)
3. Average rentals by day of week (average_rentals_by_dayofweek.png)
4. Average rentals by month (average_rentals_by_month.png)
5. Rentals by weather condition (rentals_by_weather.png)
6. Temperature versus rental demand (temp_vs_demand.png)
7. Correlation heatmap for numerical features (correlation_heatmap.png)
8. Actual versus predicted rental counts (actual_vs_predicted.png)
"""

import os
from typing import Any, Dict, Optional, Tuple, Union
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for background generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# Set styling defaults
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "bold",
    "figure.titlesize": 14,
    "figure.dpi": 150,
})

PRIMARY_COLOR = "#2563EB"    # Royal Blue
ACCENT_COLOR = "#059669"     # Emerald Green
WARN_COLOR = "#D97706"       # Amber
PURPLE_COLOR = "#7C3AED"     # Violet


def plot_count_distribution(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Plot 1: Bike rental count distribution (raw vs log-transformed)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Raw distribution
    sns.histplot(df["count"], kde=True, color=PRIMARY_COLOR, ax=axes[0], bins=35)
    axes[0].set_title("Original Rental Count Distribution (Right-Skewed)")
    axes[0].set_xlabel("Hourly Rental Count")
    axes[0].set_ylabel("Frequency")
    axes[0].axvline(df["count"].median(), color="red", linestyle="--", label=f"Median: {df['count'].median():.0f}")
    axes[0].axvline(df["count"].mean(), color="black", linestyle=":", label=f"Mean: {df['count'].mean():.0f}")
    axes[0].legend()
    
    # Log1p distribution
    log_count = np.log1p(df["count"])
    sns.histplot(log_count, kde=True, color=ACCENT_COLOR, ax=axes[1], bins=35)
    axes[1].set_title("Log-Transformed Count Distribution (log1p)")
    axes[1].set_xlabel("log(count + 1)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend(["KDE Fit", "Frequency"])
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_rentals_by_hour(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Plot 2: Average rentals by hour of the day (segmented by workingday vs weekend)."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    
    temp_df = df.copy()
    if "hour" not in temp_df.columns and "datetime" in temp_df.columns:
        temp_df["hour"] = pd.to_datetime(temp_df["datetime"]).dt.hour
        
    hourly_summary = temp_df.groupby(["hour", "workingday"])["count"].mean().reset_index()
    hourly_summary["Day Type"] = hourly_summary["workingday"].map({1: "Working Day (Commuters)", 0: "Weekend / Holiday (Leisure)"})
    
    sns.lineplot(
        data=hourly_summary,
        x="hour",
        y="count",
        hue="Day Type",
        palette=[PRIMARY_COLOR, WARN_COLOR],
        marker="o",
        linewidth=2.5,
        markersize=7,
        ax=ax,
    )
    
    ax.set_title("Average Hourly Bike Demand: Working Day vs Weekend")
    ax.set_xlabel("Hour of the Day (0 to 23)")
    ax.set_ylabel("Average Rental Count")
    ax.set_xticks(range(0, 24))
    ax.grid(True, linestyle="--", alpha=0.6)
    
    # Annotate peak commute hours
    rush_8am = hourly_summary[(hourly_summary["hour"] == 8) & (hourly_summary["workingday"] == 1)]["count"].values
    rush_5pm = hourly_summary[(hourly_summary["hour"] == 17) & (hourly_summary["workingday"] == 1)]["count"].values
    if len(rush_8am) > 0:
        ax.annotate(f"Morning Peak: {rush_8am[0]:.0f}", xy=(8, rush_8am[0]), xytext=(9, rush_8am[0] + 40),
                    arrowprops=dict(arrowstyle="->", color=PRIMARY_COLOR, lw=1.5), fontweight="bold")
    if len(rush_5pm) > 0:
        ax.annotate(f"Evening Peak: {rush_5pm[0]:.0f}", xy=(17, rush_5pm[0]), xytext=(14, rush_5pm[0] + 35),
                    arrowprops=dict(arrowstyle="->", color=PRIMARY_COLOR, lw=1.5), fontweight="bold")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_rentals_by_dayofweek(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Plot 3: Average rentals across days of the week."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    temp_df = df.copy()
    if "dayofweek" not in temp_df.columns and "datetime" in temp_df.columns:
        temp_df["dayofweek"] = pd.to_datetime(temp_df["datetime"]).dt.dayofweek
        
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dow_summary = temp_df.groupby("dayofweek")["count"].agg(["mean", "std"]).reset_index()
    dow_summary["Day"] = dow_summary["dayofweek"].apply(lambda d: day_names[int(d)] if 0 <= d < 7 else str(d))
    
    palette = [PRIMARY_COLOR if d < 5 else WARN_COLOR for d in dow_summary["dayofweek"]]
    sns.barplot(data=dow_summary, x="Day", y="mean", hue="Day", palette=palette, legend=False, ax=ax, edgecolor="black", alpha=0.85)
    
    ax.set_title("Average Bike Rentals by Day of the Week")
    ax.set_xlabel("Day of the Week")
    ax.set_ylabel("Average Rental Count per Hour")
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 7), textcoords='offset points', fontsize=9, fontweight="bold")
                    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_rentals_by_month(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Plot 4: Average rentals by month."""
    fig, ax = plt.subplots(figsize=(11, 5))
    
    temp_df = df.copy()
    if "month" not in temp_df.columns and "datetime" in temp_df.columns:
        temp_df["month"] = pd.to_datetime(temp_df["datetime"]).dt.month
        
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly = temp_df.groupby("month")["count"].mean().reset_index()
    monthly["MonthName"] = monthly["month"].apply(lambda m: month_names[int(m)-1] if 1 <= m <= 12 else str(m))
    
    sns.barplot(data=monthly, x="MonthName", y="count", color=PURPLE_COLOR, ax=ax, edgecolor="black", alpha=0.85)
    ax.set_title("Average Hourly Bike Demand by Month (Seasonal Pattern)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Hourly Count")
    
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.0f}",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 6), textcoords='offset points', fontsize=9)
                    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_rentals_by_weather(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Plot 5: Rentals by weather condition."""
    fig, ax = plt.subplots(figsize=(10, 5))
    
    weather_labels = {
        1: "1: Clear / Few Clouds",
        2: "2: Mist / Cloudy",
        3: "3: Light Rain / Snow",
        4: "4: Heavy Rain / Snow / Fog"
    }
    
    temp_df = df.copy()
    temp_df["Weather Condition"] = temp_df["weather"].map(weather_labels).fillna("Other")
    
    weather_summary = temp_df.groupby("Weather Condition")["count"].agg(["mean", "median", "count"]).reset_index()
    # Sort by condition order
    weather_summary["sort_key"] = weather_summary["Weather Condition"].str[0]
    weather_summary = weather_summary.sort_values("sort_key")
    
    sns.barplot(
        data=weather_summary,
        x="Weather Condition",
        y="mean",
        hue="Weather Condition",
        palette=["#10B981", "#3B82F6", "#F59E0B", "#EF4444"],
        legend=False,
        edgecolor="black",
        ax=ax,
        alpha=0.85
    )
    
    ax.set_title("Impact of Weather Conditions on Bike Demand")
    ax.set_xlabel("Weather Category")
    ax.set_ylabel("Average Hourly Rentals")
    plt.xticks(rotation=15, ha="right")
    
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.1f}",
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 6), textcoords='offset points', fontsize=10, fontweight="bold")
                    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_temp_vs_demand(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Plot 6: Temperature versus rental demand."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    
    # Subsample points if large to maintain crisp rendering
    plot_df = df.sample(min(len(df), 2500), random_state=42) if len(df) > 2500 else df
    
    sns.scatterplot(
        data=plot_df,
        x="temp",
        y="count",
        alpha=0.35,
        color=PRIMARY_COLOR,
        ax=ax,
        s=30,
        label="Hourly Data Points"
    )
    
    # Add polynomial/rolling trendline
    sns.regplot(
        data=plot_df,
        x="temp",
        y="count",
        scatter=False,
        order=2,
        color="red",
        label="Polynomial Trend (Order 2)",
        line_kws={"linewidth": 2.5},
        ax=ax
    )
    
    ax.set_title("Temperature (°C) vs Bike Rental Demand")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Hourly Rental Count")
    ax.legend(loc="upper left")
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """Plot 7: Correlation heatmap for relevant numerical features."""
    fig, ax = plt.subplots(figsize=(10, 7.5))
    
    numeric_cols = ["temp", "atemp", "humidity", "windspeed", "count"]
    # Add engineered features if present
    for extra in ["season", "weather", "workingday", "holiday", "hour"]:
        if extra in df.columns:
            numeric_cols.insert(0, extra)
            
    corr = df[numeric_cols].corr()
    
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        vmin=-1,
        vmax=1,
        linewidths=0.75,
        ax=ax,
        cbar_kws={"label": "Pearson Correlation Coefficient"}
    )
    
    ax.set_title("Feature Correlation Heatmap with Rental Count")
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_actual_vs_predicted(
    y_true: Union[np.ndarray, pd.Series],
    y_pred: Union[np.ndarray, pd.Series],
    model_name: str = "Trained Model",
    save_path: Optional[str] = None
) -> plt.Figure:
    """Plot 8: Actual versus predicted rental counts scatter & line comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.clip(np.asarray(y_pred), 0, None)
    
    # 1. Scatter plot
    max_val = max(float(y_true_arr.max()), float(y_pred_arr.max()))
    axes[0].scatter(y_true_arr, y_pred_arr, alpha=0.35, color=PRIMARY_COLOR, s=25)
    axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect 1:1 Fit")
    axes[0].set_title(f"Actual vs Predicted Demand ({model_name})")
    axes[0].set_xlabel("Actual Hourly Rentals")
    axes[0].set_ylabel("Predicted Hourly Rentals")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.5)
    
    # 2. Time series snapshot (first 100 observations of validation set)
    sample_len = min(120, len(y_true_arr))
    idx = np.arange(sample_len)
    axes[1].plot(idx, y_true_arr[:sample_len], label="Actual Count", color="black", linewidth=2)
    axes[1].plot(idx, y_pred_arr[:sample_len], label="Predicted Count", color=ACCENT_COLOR, linestyle="--", linewidth=2)
    axes[1].set_title(f"Forecast Tracking (First {sample_len} Test Hours)")
    axes[1].set_xlabel("Test Timeline Sample (Hours)")
    axes[1].set_ylabel("Rental Count")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.5)
    
    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def get_dataset_insights(df: pd.DataFrame) -> Dict[str, Any]:
    """Computes dynamic, data-driven statistical insights directly from the dataset.
    
    Prevents hardcoding assumptions in dashboard or reports.
    """
    temp_df = df.copy()
    if "hour" not in temp_df.columns and "datetime" in temp_df.columns:
        temp_df["hour"] = pd.to_datetime(temp_df["datetime"]).dt.hour
    if "month" not in temp_df.columns and "datetime" in temp_df.columns:
        temp_df["month"] = pd.to_datetime(temp_df["datetime"]).dt.month
        
    hourly_avg = temp_df.groupby("hour")["count"].mean()
    peak_hour = int(hourly_avg.idxmax())
    peak_hour_val = float(hourly_avg.max())
    low_hour = int(hourly_avg.idxmin())
    low_hour_val = float(hourly_avg.min())
    
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_avg = temp_df.groupby("month")["count"].mean()
    peak_month_num = int(monthly_avg.idxmax())
    peak_month_name = month_names[peak_month_num - 1] if 1 <= peak_month_num <= 12 else str(peak_month_num)
    peak_month_val = float(monthly_avg.max())
    
    # Working day vs non-working day
    wd_avg = float(temp_df[temp_df["workingday"] == 1]["count"].mean()) if "workingday" in temp_df.columns else 0.0
    nwd_avg = float(temp_df[temp_df["workingday"] == 0]["count"].mean()) if "workingday" in temp_df.columns else 0.0
    
    # Weather impact
    clear_avg = float(temp_df[temp_df["weather"] == 1]["count"].mean()) if "weather" in temp_df.columns else 0.0
    rain_avg = float(temp_df[temp_df["weather"] >= 3]["count"].mean()) if "weather" in temp_df.columns else 0.0
    weather_drop_pct = round(((clear_avg - rain_avg) / clear_avg) * 100, 1) if clear_avg > 0 else 0.0
    
    return {
        "total_records": len(df),
        "total_rentals": int(df["count"].sum()),
        "average_rentals": float(df["count"].mean()),
        "median_rentals": float(df["count"].median()),
        "max_rentals": int(df["count"].max()),
        "peak_hour": peak_hour,
        "peak_hour_avg": round(peak_hour_val, 1),
        "lowest_hour": low_hour,
        "lowest_hour_avg": round(low_hour_val, 1),
        "peak_month": peak_month_name,
        "peak_month_avg": round(peak_month_val, 1),
        "working_day_avg": round(wd_avg, 1),
        "non_working_day_avg": round(nwd_avg, 1),
        "clear_weather_avg": round(clear_avg, 1),
        "rain_weather_avg": round(rain_avg, 1),
        "weather_drop_pct": weather_drop_pct,
    }


def generate_all_eda_plots(df: pd.DataFrame, reports_dir: str = "reports") -> None:
    """Generates and saves all 7 exploratory EDA plots to the reports directory."""
    os.makedirs(reports_dir, exist_ok=True)
    
    plot_count_distribution(df, os.path.join(reports_dir, "count_distribution.png"))
    plot_rentals_by_hour(df, os.path.join(reports_dir, "average_rentals_by_hour.png"))
    plot_rentals_by_dayofweek(df, os.path.join(reports_dir, "average_rentals_by_dayofweek.png"))
    plot_rentals_by_month(df, os.path.join(reports_dir, "average_rentals_by_month.png"))
    plot_rentals_by_weather(df, os.path.join(reports_dir, "rentals_by_weather.png"))
    plot_temp_vs_demand(df, os.path.join(reports_dir, "temp_vs_demand.png"))
    plot_correlation_heatmap(df, os.path.join(reports_dir, "correlation_heatmap.png"))
    
    plt.close("all")


# ==============================================================================
# INTERACTIVE PLOTLY VISUALIZATIONS (FOR STREAMLIT LIVE PREDICTIONS)
# ==============================================================================

def create_interactive_forecast_chart(
    forecast_df: pd.DataFrame,
    historical_stats: pd.DataFrame,
    selected_hour: int = 17
) -> Any:
    """Generates an interactive Plotly dual-line chart comparing the 24-hour model forecast
    against historical average demand benchmarks.
    """
    import plotly.graph_objects as go

    # Extract historical comparison series aligned with each forecast hour
    hist_means = [float(historical_stats.loc[h, "overall_mean"]) if h in historical_stats.index else 0.0 for h in forecast_df["hour"]]
    hist_wds = [float(historical_stats.loc[h, "workingday_mean"]) if h in historical_stats.index else 0.0 for h in forecast_df["hour"]]

    fig = go.Figure()

    # 1. Historical Baseline Series (Dashed Line)
    fig.add_trace(go.Scatter(
        x=forecast_df["time_label"],
        y=hist_means,
        mode="lines+markers",
        name="Historical Average (Dataset Baseline)",
        line=dict(color="#94A3B8", width=2, dash="dot"),
        marker=dict(size=5, symbol="circle-open"),
        hovertemplate="<b>%{x}</b><br>Historical Avg: <b>%{y:.1f} bikes/hr</b><extra></extra>"
    ))

    # 2. 24-Hour Model Forecast Series (Vibrant Line with Shaded Gradient)
    fig.add_trace(go.Scatter(
        x=forecast_df["time_label"],
        y=forecast_df["predicted_demand"],
        mode="lines+markers",
        name="Model Forecast (Next 24h)",
        line=dict(color="#2563EB", width=3.5),
        marker=dict(
            size=7,
            color=forecast_df["demand_color"],
            line=dict(color="white", width=1.5)
        ),
        fill="tozeroy",
        fillcolor="rgba(37, 99, 235, 0.08)",
        customdata=np.stack((forecast_df["datetime_str"], forecast_df["demand_level"], hist_means), axis=-1),
        hovertemplate="<b>%{customdata[0]}</b><br>Predicted Demand: <b>%{y:.0f} bikes</b><br>Demand Tier: %{customdata[1]}<br>Hist Benchmark: %{customdata[2]:.0f} bikes<extra></extra>"
    ))

    # 3. Highlight Selected Starting Hour (Step 0)
    fig.add_trace(go.Scatter(
        x=[forecast_df["time_label"].iloc[0]],
        y=[forecast_df["predicted_demand"].iloc[0]],
        mode="markers",
        name="Selected Hour Target",
        marker=dict(size=14, color="#EF4444", symbol="star", line=dict(color="white", width=2)),
        hovertemplate="<b>Current Target Hour</b><br>Forecast: <b>%{y:.0f} bikes</b><extra></extra>"
    ))

    fig.update_layout(
        font=dict(
            family="Plus Jakarta Sans, -apple-system, sans-serif",
            color="#FFFFFF",
            size=12
        ),
        title=dict(
            text="<b>24-Hour Continuous Demand Forecast vs Historical Baseline</b>",
            font=dict(size=16, color="#FFFFFF")
        ),
        xaxis=dict(
            title=dict(
                text="Forecast Horizon (Hourly Intervals)",
                font=dict(color="#FFFFFF", size=13)
            ),
            tickfont=dict(color="#FFFFFF", size=12),
            tickangle=-35,
            gridcolor="rgba(255, 255, 255, 0.12)",
            showgrid=True
        ),
        yaxis=dict(
            title=dict(
                text="Hourly Bike Rentals (Bikes / Hour)",
                font=dict(color="#FFFFFF", size=13)
            ),
            tickfont=dict(color="#FFFFFF", size=12),
            gridcolor="rgba(255, 255, 255, 0.12)",
            zerolinecolor="rgba(255, 255, 255, 0.25)",
            showgrid=True,
            rangemode="tozero"
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(color="#FFFFFF", size=12),
            bgcolor="rgba(17, 21, 34, 0.85)",
            bordercolor="rgba(255, 255, 255, 0.15)",
            borderwidth=1
        ),
        hovermode="x unified",
        margin=dict(l=40, r=20, t=65, b=65),
        height=450,
        plot_bgcolor="#111522",
        paper_bgcolor="#111522"
    )

    return fig


def create_selected_hour_benchmark_chart(
    selected_hour: int,
    predicted_count: float,
    historical_stats: pd.DataFrame,
    is_workingday: bool
) -> Any:
    """Generates an interactive comparative bar chart contrasting the single-hour model prediction
    against historical averages from the training data with ultra-bright high-contrast fonts.
    """
    import plotly.graph_objects as go

    hist_overall = float(historical_stats.loc[selected_hour, "overall_mean"]) if selected_hour in historical_stats.index else 0.0
    hist_segmented = float(
        historical_stats.loc[selected_hour, "workingday_mean"] if is_workingday
        else historical_stats.loc[selected_hour, "weekend_mean"]
    ) if selected_hour in historical_stats.index else 0.0

    segmented_label = f"Historical {selected_hour:02d}:00 (Working Days)" if is_workingday else f"Historical {selected_hour:02d}:00 (Weekends/Holidays)"
    
    categories = ["Current Model Prediction", segmented_label, f"Historical {selected_hour:02d}:00 (All Records)"]
    values = [predicted_count, hist_segmented, hist_overall]
    colors = ["#2563EB", "#059669", "#64748B"]

    # Calculate delta relative to overall historical average
    diff = predicted_count - hist_overall
    pct_diff = (diff / hist_overall) * 100 if hist_overall > 0 else 0.0
    sign = "+" if pct_diff >= 0 else ""

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=categories,
        y=values,
        marker=dict(
            color=colors, 
            line=dict(color="rgba(255, 255, 255, 0.35)", width=1.5)
        ),
        text=[f"<b>{v:.0f}</b>" for v in values],
        textposition="outside",
        textfont=dict(
            color="#FFFFFF",
            size=16,
            family="Plus Jakarta Sans, -apple-system, sans-serif"
        ),
        outsidetextfont=dict(
            color="#FFFFFF",
            size=16,
            family="Plus Jakarta Sans, -apple-system, sans-serif"
        ),
        hovertemplate="<b>%{x}</b><br>Volume: %{y:.1f} bikes/hr<extra></extra>"
    ))

    fig.update_layout(
        font=dict(
            family="Plus Jakarta Sans, -apple-system, sans-serif",
            color="#FFFFFF",
            size=13
        ),
        title=dict(
            text=f"<b>Selected Hour ({selected_hour:02d}:00) Benchmark: Model vs Historical Data ({sign}{pct_diff:.1f}%)</b>",
            font=dict(size=15, color="#FFFFFF")
        ),
        xaxis=dict(
            tickfont=dict(
                color="#FFFFFF",
                size=13,
                family="Plus Jakarta Sans, -apple-system, sans-serif"
            ),
            showgrid=False
        ),
        yaxis=dict(
            title=dict(
                text="Bike Rentals / Hour",
                font=dict(color="#FFFFFF", size=14)
            ),
            tickfont=dict(
                color="#FFFFFF",
                size=13,
                family="Plus Jakarta Sans, -apple-system, sans-serif"
            ),
            gridcolor="rgba(255, 255, 255, 0.12)",
            zerolinecolor="rgba(255, 255, 255, 0.25)",
            rangemode="tozero"
        ),
        margin=dict(l=35, r=20, t=55, b=45),
        height=340,
        plot_bgcolor="#111522",
        paper_bgcolor="#111522"
    )

    return fig


def create_temperature_sensitivity_chart(
    sensitivity_df: pd.DataFrame,
    current_temp: float,
    current_pred: float
) -> Any:
    """Generates an interactive What-If sensitivity curve demonstrating how demand scales
    non-linearly across temperatures while preserving other inputs.
    """
    import plotly.graph_objects as go

    fig = go.Figure()
    
    # Sensitivity curve
    fig.add_trace(go.Scatter(
        x=sensitivity_df["temperature"],
        y=sensitivity_df["predicted_demand"],
        mode="lines",
        name="Predicted Demand vs Temperature",
        line=dict(color="#FF6B00", width=3.5),
        hovertemplate="Temperature: <b>%{x:.1f}°C</b><br>Predicted Demand: <b>%{y:.0f} bikes</b><extra></extra>"
    ))

    # Current operating point marker
    fig.add_trace(go.Scatter(
        x=[current_temp],
        y=[current_pred],
        mode="markers+text",
        name="Current User Input",
        text=[f"Current: {current_temp}°C ({current_pred:.0f} bikes)"],
        textposition="top center",
        textfont=dict(color="#FFFFFF", size=13),
        marker=dict(size=12, color="#EF4444", symbol="diamond", line=dict(color="white", width=2)),
        hovertemplate="<b>Current Setting</b><br>Temp: %{x}°C<br>Forecast: %{y:.0f} bikes<extra></extra>"
    ))

    fig.update_layout(
        font=dict(
            family="Plus Jakarta Sans, -apple-system, sans-serif",
            color="#FFFFFF",
            size=13
        ),
        title=dict(
            text="<b>What-If Temperature Sensitivity Curve (Non-Linear Response)</b>",
            font=dict(size=15, color="#FFFFFF")
        ),
        xaxis=dict(
            title=dict(text="Ambient Temperature (°C)", font=dict(color="#FFFFFF", size=14)),
            tickfont=dict(color="#FFFFFF", size=13),
            gridcolor="rgba(255, 255, 255, 0.12)"
        ),
        yaxis=dict(
            title=dict(text="Predicted Hourly Demand", font=dict(color="#FFFFFF", size=14)),
            tickfont=dict(color="#FFFFFF", size=13),
            gridcolor="rgba(255, 255, 255, 0.12)",
            zerolinecolor="rgba(255, 255, 255, 0.25)",
            rangemode="tozero"
        ),
        legend=dict(
            font=dict(color="#FFFFFF", size=12),
            bgcolor="rgba(17, 21, 34, 0.85)"
        ),
        margin=dict(l=35, r=20, t=55, b=45),
        height=340,
        plot_bgcolor="#111522",
        paper_bgcolor="#111522"
    )

    return fig


def create_what_if_scenarios_chart(scenarios: list) -> Any:
    """Generates a comparison bar chart across multiple user-defined What-If weather scenarios."""
    import plotly.graph_objects as go

    names = [s["name"] for s in scenarios]
    preds = [s["prediction"] for s in scenarios]
    colors = [s.get("color", "#2563EB") for s in scenarios]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names,
        y=preds,
        marker=dict(
            color=colors, 
            line=dict(color="rgba(255, 255, 255, 0.35)", width=1.5)
        ),
        text=[f"<b>{p:.0f}</b>" for p in preds],
        textposition="outside",
        textfont=dict(
            color="#FFFFFF",
            size=16,
            family="Plus Jakarta Sans, -apple-system, sans-serif"
        ),
        outsidetextfont=dict(
            color="#FFFFFF",
            size=16,
            family="Plus Jakarta Sans, -apple-system, sans-serif"
        ),
        hovertemplate="<b>%{x}</b><br>Forecast: %{y:.0f} bikes/hr<extra></extra>"
    ))

    fig.update_layout(
        font=dict(
            family="Plus Jakarta Sans, -apple-system, sans-serif",
            color="#FFFFFF",
            size=13
        ),
        title=dict(
            text="<b>What-If Weather & Environmental Scenarios Comparison</b>",
            font=dict(size=15, color="#FFFFFF")
        ),
        xaxis=dict(
            tickfont=dict(
                color="#FFFFFF",
                size=13,
                family="Plus Jakarta Sans, -apple-system, sans-serif"
            ),
            showgrid=False
        ),
        yaxis=dict(
            title=dict(
                text="Predicted Hourly Rentals",
                font=dict(color="#FFFFFF", size=14)
            ),
            tickfont=dict(
                color="#FFFFFF",
                size=13,
                family="Plus Jakarta Sans, -apple-system, sans-serif"
            ),
            gridcolor="rgba(255, 255, 255, 0.12)",
            zerolinecolor="rgba(255, 255, 255, 0.25)",
            rangemode="tozero"
        ),
        margin=dict(l=35, r=20, t=55, b=45),
        height=340,
        plot_bgcolor="#111522",
        paper_bgcolor="#111522"
    )

    return fig

