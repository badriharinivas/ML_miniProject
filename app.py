"""
app.py
======
BikeDemand AI — Bike Rental Demand Forecasting
Interactive Streamlit Web Application

Upgraded with:
- Top Horizontal Navigation Bar (Logo on left, nav tabs right next to it, matching Dotball dark UI)
- Cinematic Hero Banner with direct "MAKE A PREDICTION" CTA button
- Real-time model prediction with live graphs
- Dynamic selected-hour historical benchmark comparison
- 24-hour continuous interactive demand forecast
- Live What-If scenario sandbox with temperature sensitivity curve
"""

import datetime
import importlib
import json
import os
from typing import Any, Dict, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import predict
import visualization
importlib.reload(predict)
importlib.reload(visualization)

from data_loader import SEASON_NAMES, WEATHER_NAMES, load_dataset
from predict import (
    DEFAULT_MODEL_PATH,
    classify_demand_level,
    generate_temperature_sensitivity,
    get_historical_hourly_stats,
    load_model_artifact,
    predict_demand,
    predict_next_24_hours,
)
from visualization import (
    create_interactive_forecast_chart,
    create_selected_hour_benchmark_chart,
    create_temperature_sensitivity_chart,
    create_what_if_scenarios_chart,
    get_dataset_insights,
    plot_actual_vs_predicted,
    plot_correlation_heatmap,
    plot_count_distribution,
    plot_rentals_by_dayofweek,
    plot_rentals_by_hour,
    plot_rentals_by_month,
    plot_rentals_by_weather,
    plot_temp_vs_demand,
)


# Set Streamlit Page Configuration
st.set_page_config(
    page_title="BikeDemand AI — Hourly Demand Forecasting",
    page_icon="🚲",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Custom High-End Modern Dark Theme Styling (Inspired by DOTBALL Sports UI)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800;900&display=swap');
    
    html, body, [class*="css"], .stApp {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif !important;
        background-color: #0A0D14 !important;
        color: #F8FAFC !important;
    }
    
    /* Hide default sidebar */
    [data-testid="stSidebar"] {
        display: none !important;
    }
    
    /* Main block container padding */
    .main .block-container {
        padding-top: 1rem !important;
        padding-bottom: 3.5rem !important;
        max-width: 1280px !important;
    }
    
    /* Top Navbar Styling */
    .top-navbar-wrapper {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #111520;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 0.6rem 1.4rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4);
    }
    
    .brand-logo-container {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .brand-logo-text {
        font-size: 1.45rem;
        font-weight: 900;
        letter-spacing: 0.06em;
        color: #FFFFFF;
        text-transform: uppercase;
    }
    .brand-logo-text span {
        color: #FF6B00;
    }
    
    /* Horizontal Radio Navbar (Placed directly next to logo like DOTBALL Image 1) */
    div[data-testid="stRadio"] {
        display: flex;
        justify-content: flex-start !important;
        align-items: center;
        margin-bottom: 0 !important;
        padding-top: 0.35rem !important;
    }
    div[data-testid="stRadio"] > div {
        display: flex;
        flex-direction: row;
        align-items: center;
        gap: 2.2rem !important;
        background: transparent !important;
    }
    div[data-testid="stRadio"] label {
        background: transparent !important;
        border: none !important;
        cursor: pointer !important;
        padding: 0.5rem 0.2rem !important;
        margin: 0 !important;
        font-weight: 700 !important;
        font-size: 0.88rem !important;
        letter-spacing: 0.08em !important;
        color: #94A3B8 !important;
        transition: all 0.2s ease !important;
        text-transform: uppercase !important;
        border-bottom: 3px solid transparent !important;
    }
    div[data-testid="stRadio"] label:hover {
        color: #FF6B00 !important;
    }
    /* Hide the radio circle button */
    div[data-testid="stRadio"] label span:first-child {
        display: none !important;
    }
    /* Active Link - Orange text + Orange bottom underline (matches DOTBALL Image 1) */
    div[data-testid="stRadio"] label:has(input:checked) {
        color: #FF6B00 !important;
        border-bottom: 3px solid #FF6B00 !important;
        padding-bottom: 0.35rem !important;
    }
    
    /* Hero Banner (matches DOTBALL sports aesthetic) */
    .hero-banner-card {
        background: linear-gradient(135deg, rgba(17, 21, 32, 0.95) 0%, rgba(10, 13, 20, 0.98) 100%), 
                    radial-gradient(circle at 85% 25%, rgba(255, 107, 0, 0.20), transparent 55%);
        border: 1px solid rgba(255, 107, 0, 0.25);
        border-radius: 20px;
        padding: 3.2rem 3rem 2.5rem 3rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 15px 40px -10px rgba(0, 0, 0, 0.8);
        position: relative;
        overflow: hidden;
    }
    .hero-pill-tag {
        display: inline-block;
        color: #FF6B00;
        font-size: 0.82rem;
        font-weight: 800;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        background: rgba(255, 107, 0, 0.12);
        padding: 0.3rem 0.8rem;
        border-radius: 6px;
        border: 1px solid rgba(255, 107, 0, 0.3);
    }
    .hero-headline {
        font-size: 2.9rem;
        font-weight: 900;
        color: #FFFFFF;
        line-height: 1.15;
        margin: 1rem 0;
        letter-spacing: -0.02em;
    }
    .hero-description {
        font-size: 1.12rem;
        color: #94A3B8;
        max-width: 760px;
        line-height: 1.6;
        margin-bottom: 1.8rem;
    }
    
    /* CTA Buttons */
    button[kind="primary"], .stButton > button[kind="primary"] {
        background: #FF6B00 !important;
        color: #FFFFFF !important;
        font-weight: 800 !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.7rem 1.8rem !important;
        font-size: 0.95rem !important;
        box-shadow: 0 4px 18px rgba(255, 107, 0, 0.45) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }
    button[kind="primary"]:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(255, 107, 0, 0.65) !important;
    }
    
    button[kind="secondary"], .stButton > button[kind="secondary"] {
        background: transparent !important;
        color: #E2E8F0 !important;
        border: 1px solid rgba(255, 255, 255, 0.25) !important;
        font-weight: 700 !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase !important;
        border-radius: 8px !important;
        padding: 0.7rem 1.6rem !important;
        font-size: 0.95rem !important;
        transition: all 0.2s ease !important;
    }
    button[kind="secondary"]:hover {
        border-color: #FF6B00 !important;
        color: #FF6B00 !important;
        background: rgba(255, 107, 0, 0.05) !important;
    }
    
    /* KPI Card Styling (Dark Mode) */
    .kpi-card {
        background: #111522;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1.4rem;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.4);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: rgba(255, 107, 0, 0.4);
    }
    .kpi-title {
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94A3B8;
        font-weight: 700;
        margin-bottom: 0.5rem;
    }
    .kpi-value {
        font-size: 2.2rem;
        font-weight: 900;
        color: #FFFFFF;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 0.4rem;
    }
    
    /* Prediction Box (Dark Glowing) */
    .prediction-box {
        background: linear-gradient(135deg, #111522 0%, #171C2E 100%);
        border: 1px solid rgba(255, 107, 0, 0.35);
        border-radius: 18px;
        padding: 2.4rem;
        color: white;
        text-align: center;
        box-shadow: 0 15px 40px -10px rgba(255, 107, 0, 0.2);
        margin: 1.5rem 0;
    }
    .prediction-title {
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: #94A3B8;
        font-weight: 700;
    }
    .prediction-metric {
        font-size: 5rem;
        font-weight: 900;
        color: #FFFFFF;
        line-height: 1.05;
        margin: 0.6rem 0;
        text-shadow: 0 0 30px rgba(255, 107, 0, 0.35);
    }
    .prediction-unit {
        font-size: 1.15rem;
        color: #CBD5E1;
        font-weight: 600;
    }
    
    .badge-pill {
        display: inline-block;
        padding: 0.45rem 1.3rem;
        border-radius: 9999px;
        font-size: 0.95rem;
        font-weight: 800;
        margin-top: 0.9rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    
    /* Dark Form Controls */
    div[data-testid="stForm"] {
        background: #111522;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 1.8rem;
    }
    
    /* Tabs Styling */
    button[data-baseweb="tab"] {
        color: #94A3B8 !important;
        font-weight: 700 !important;
        font-size: 0.92rem !important;
        letter-spacing: 0.04em !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #FF6B00 !important;
        border-bottom-color: #FF6B00 !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_cached_model():
    """Loads and caches the model artifact to guarantee instant sub-second predictions."""
    if not os.path.exists(DEFAULT_MODEL_PATH):
        return None
    try:
        return load_model_artifact(DEFAULT_MODEL_PATH)
    except Exception:
        return None


@st.cache_data
def get_cached_dataset():
    """Loads and caches the standardized training dataset."""
    try:
        return load_dataset()
    except Exception:
        return None


@st.cache_data
def get_cached_historical_stats():
    """Extracts and caches granular hourly statistical benchmarks from dataset."""
    df = get_cached_dataset()
    if df is not None:
        return get_historical_hourly_stats(df)
    return pd.DataFrame()


# Load models & datasets
artifact = get_cached_model()
dataset_df = get_cached_dataset()
historical_stats = get_cached_historical_stats()

# Initialize Navigation State (Matching the 4 views from Image 2)
NAV_OPTIONS = [
    "Dashboard Overview",
    "Predict Bike Demand",
    "Model Comparison",
    "Data Insights (EDA)"
]

if "nav_tab" not in st.session_state:
    st.session_state["nav_tab"] = "Dashboard Overview"


def go_to_page(target_page: str) -> None:
    """Callback to safely switch navigation tabs before widgets instantiate."""
    st.session_state["nav_tab"] = target_page


# ==============================================================================
# TOP HORIZONTAL NAVIGATION BAR (MATCHES IMAGE 1 DOTBALL DESIGN)
# ==============================================================================
col_logo, col_nav = st.columns([1.1, 3.9])

with col_logo:
    st.markdown("""
    <div style="display: flex; align-items: center; gap: 0.85rem; padding-top: 0.2rem;">
        <div style="display: grid; grid-template-columns: repeat(3, 6px); gap: 4px; padding: 5px; background: rgba(255, 107, 0, 0.12); border-radius: 8px; border: 1px solid rgba(255, 107, 0, 0.35);">
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #FF6B00; box-shadow: 0 0 6px #FF6B00;"></div>
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #FFA959;"></div>
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #FF6B00; box-shadow: 0 0 6px #FF6B00;"></div>
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #FFA959;"></div>
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #FFFFFF; box-shadow: 0 0 8px #FFFFFF;"></div>
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #FFA959;"></div>
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #FF6B00; box-shadow: 0 0 6px #FF6B00;"></div>
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #FFA959;"></div>
            <div style="width: 6px; height: 6px; border-radius: 50%; background: #FF6B00; box-shadow: 0 0 6px #FF6B00;"></div>
        </div>
        <div style="line-height: 1.1;">
            <span class="brand-logo-text">BIKE<span>DEMAND</span></span>
        </div>
    </div>
    """, unsafe_allow_html=True)

with col_nav:
    # Top horizontal navigation menu directly next to the logo
    selected_page = st.radio(
        "Top Navigation",
        options=NAV_OPTIONS,
        key="nav_tab",
        horizontal=True,
        label_visibility="collapsed"
    )

st.markdown("<div style='height: 1px; background: rgba(255, 255, 255, 0.08); margin: 0.8rem 0 1.6rem 0;'></div>", unsafe_allow_html=True)


# ==============================================================================
# VIEW 1: DASHBOARD OVERVIEW
# ==============================================================================
if selected_page == "Dashboard Overview":
    
    # Cinematic Hero Section (Exact Replica of DOTBALL Hero Banner in Image 1)
    st.markdown("""
    <div class="hero-banner-card">
        <div style="display: flex; align-items: center; gap: 0.85rem; margin-bottom: 0.8rem; flex-wrap: wrap;">
            <span class="hero-pill-tag">NEXT FORECAST</span>
            <span style="color: #94A3B8; font-size: 0.85rem; font-weight: 700; letter-spacing: 0.08em;">
                🚲 COMMUTER TRANSIT NETWORK &nbsp;·&nbsp; ⚡ LIVE ML ENGINE &nbsp;·&nbsp; 2026 HORIZON
            </span>
        </div>
        <div class="hero-headline">Predict Urban Bike Demand in Real Time</div>
        <div class="hero-description">
            Next-generation decision engine forecasting hourly public bicycle rentals using ambient meteorological telemetry, 
            diurnal commuter rhythms, and non-linear environmental elasticity. Built for operational fleet rebalancing and dock optimization.
        </div>
        <!-- Dotball-inspired carousel arrows -->
        <div style="display: flex; gap: 0.6rem; align-items: center; margin-top: 1.2rem;">
            <div style="width: 32px; height: 32px; border-radius: 50%; background: rgba(255, 255, 255, 0.08); display: flex; align-items: center; justify-content: center; color: #64748B; font-size: 0.85rem; cursor: pointer;">❮</div>
            <div style="width: 32px; height: 32px; border-radius: 50%; background: #FF6B00; display: flex; align-items: center; justify-content: center; color: #FFFFFF; font-size: 0.85rem; box-shadow: 0 0 12px rgba(255, 107, 0, 0.6); cursor: pointer;">❯</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Hero Call-To-Action Buttons (Matching Image 1: HOW TO PLAY / MAKE A PREDICTION)
    hero_btn_col1, hero_btn_col2, _ = st.columns([1.6, 1.8, 3.8])
    with hero_btn_col1:
        st.button(
            "🔮 MAKE A PREDICTION",
            type="primary",
            key="cta_make_pred",
            on_click=go_to_page,
            args=("Predict Bike Demand",),
            use_container_width=True
        )
    with hero_btn_col2:
        st.button(
            "📊 EXPLORE DATA / EDA",
            type="secondary",
            key="cta_explore_data",
            on_click=go_to_page,
            args=("Data Insights (EDA)",),
            use_container_width=True
        )

    st.markdown("<br>", unsafe_allow_html=True)

    if dataset_df is None:
        st.error("Unable to load dataset. Please ensure `data/train.csv` is present.")
        st.stop()

    insights = get_dataset_insights(dataset_df)
    best_name = artifact.get("best_model_name", "HistGradientBoosting") if artifact else "Not Trained"
    val_rmsle = artifact.get("metrics", {}).get("rmsle", 0.3288) if artifact else 0.3288
    num_features = len(artifact.get("feature_names", [])) if artifact else 19

    # KPI Row
    col1, col2, col3, col4, col5, col6 = st.columns(6)
    with col1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Dataset Size</div>
            <div class="kpi-value">{insights['total_records']:,}</div>
            <div class="kpi-sub">Hourly time intervals</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Total Rentals</div>
            <div class="kpi-value">{insights['total_rentals']:,}</div>
            <div class="kpi-sub">Total recorded trips</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Peak Demand Hour</div>
            <div class="kpi-value" style="color: #FF6B00;">{insights['peak_hour']}:00</div>
            <div class="kpi-sub">Avg {insights['peak_hour_avg']:.0f} bikes/hr</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Input Features</div>
            <div class="kpi-value">{num_features}</div>
            <div class="kpi-sub">Engineered telemetry</div>
        </div>
        """, unsafe_allow_html=True)
    with col5:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Best Model</div>
            <div class="kpi-value" style="font-size: 1.3rem; font-weight: 800; color: #38BDF8;">{best_name}</div>
            <div class="kpi-sub">Tree-based boosting</div>
        </div>
        """, unsafe_allow_html=True)
    with col6:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">Val RMSLE</div>
            <div class="kpi-value" style="color: #10B981;">{val_rmsle:.4f}</div>
            <div class="kpi-sub">Benchmark score</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Key Exploratory Charts Preview
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        st.markdown("### 🕒 Diurnal Commuter & Leisure Trends")
        st.caption("Hourly rentals bifurcated by working days (commuter twin peaks at 8 AM and 5 PM) vs weekends (broad recreational midday plateau).")
        fig_hour = plot_rentals_by_hour(dataset_df)
        st.pyplot(fig_hour, use_container_width=True)
        plt.close(fig_hour)

    with col_chart2:
        st.markdown("### 🌦️ Meteorological Impact on Mobility")
        st.caption("Adverse conditions (rain, heavy fog) suppress demand drastically compared to clear and mildly overcast days.")
        fig_weather = plot_rentals_by_weather(dataset_df)
        st.pyplot(fig_weather, use_container_width=True)
        plt.close(fig_weather)


# ==============================================================================
# VIEW 2: PREDICTIONS (LIVE PREDICTION & DYNAMIC GRAPHS)
# ==============================================================================
elif selected_page == "Predict Bike Demand":
    st.markdown("## ⚡ Live Bike Demand Prediction & 24H Forecast")
    st.markdown(
        "Enter temporal and meteorological parameters below or use default inputs. "
        "Click **🔮 PREDICT BIKE DEMAND** to run the saved machine learning model and update all live graphs instantly."
    )

    if artifact is None:
        st.error(
            "⚠️ **Model Artifact Not Found!**\n\n"
            "Please train the machine learning models first by running `python train.py` in your terminal."
        )
        st.stop()

    # Form with sensible defaults derived from historical medians
    with st.form("prediction_form"):
        st.markdown("#### 1. Temporal & Calendar Parameters")
        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            input_date = st.date_input(
                "Target Date",
                value=datetime.date(2026, 10, 12),
                min_value=datetime.date(2011, 1, 1),
                max_value=datetime.date(2030, 12, 31),
                help="Select any date from historical records (2011) up to future forecasts (2026+)."
            )
        with f_col2:
            input_hour = st.slider("Hour of Day (0 to 23)", min_value=0, max_value=23, value=17, help="5:00 PM represents typical evening rush hour.")
        with f_col3:
            season_options = {1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}
            input_season = st.selectbox(
                "Season",
                options=list(season_options.keys()),
                format_func=lambda x: f"{x}: {season_options[x]}",
                index=2  # Default Fall
            )

        f_col4, f_col5 = st.columns(2)
        with f_col4:
            is_workingday = st.toggle("Working Day (Monday–Friday, non-holiday)", value=True)
        with f_col5:
            is_holiday = st.toggle("Official Holiday", value=False)

        st.markdown("---")
        st.markdown("#### 2. Environmental & Meteorological Telemetry")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            weather_opts = {
                1: "1: Clear / Few Clouds / Partly Cloudy",
                2: "2: Mist / Cloudy / Broken Clouds",
                3: "3: Light Snow / Light Rain / Scattered Clouds",
                4: "4: Heavy Rain / Snow / Ice Pellets / Dense Fog"
            }
            input_weather = st.selectbox(
                "Weather Condition",
                options=list(weather_opts.keys()),
                format_func=lambda x: weather_opts[x],
                index=0
            )
            input_temp = st.slider("Temperature (°C)", min_value=0.0, max_value=45.0, value=25.0, step=0.5)
            input_atemp = st.slider("Feels-Like Temperature (°C)", min_value=0.0, max_value=50.0, value=28.0, step=0.5)

        with m_col2:
            input_humidity = st.slider("Relative Humidity (%)", min_value=0, max_value=100, value=55, step=1)
            input_windspeed = st.slider("Wind Speed (km/h)", min_value=0.0, max_value=60.0, value=12.0, step=0.5)

        st.markdown("<br>", unsafe_allow_html=True)
        submit_btn = st.form_submit_button("🔮 PREDICT BIKE DEMAND", use_container_width=True, type="primary")

    # Build active input payload
    combined_dt = datetime.datetime.combine(input_date, datetime.time(hour=input_hour))
    current_form_payload = {
        "datetime": combined_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "season": int(input_season),
        "holiday": 1 if is_holiday else 0,
        "workingday": 1 if is_workingday else 0,
        "weather": int(input_weather),
        "temp": float(input_temp),
        "atemp": float(input_atemp),
        "humidity": int(input_humidity),
        "windspeed": float(input_windspeed),
        "_hour": input_hour,
    }

    # Retain active prediction payload in Streamlit session state
    if submit_btn or "active_prediction" not in st.session_state:
        st.session_state["active_prediction"] = current_form_payload

    active_payload = st.session_state["active_prediction"]

    try:
        # 1. Run live model prediction for selected hour
        res = predict_demand(active_payload, artifact=artifact)
        pred_val = res["prediction_int"]
        pred_float = res["prediction"]
        tier_label = res["demand_level"]
        tier_color = res["demand_color"]
        tier_desc = res["interpretation"]
        model_used = res["model_name"]

        # 2. Run continuous 24-hour forecast from real model
        forecast_24h = predict_next_24_hours(
            start_datetime=active_payload["datetime"],
            base_features=active_payload,
            artifact=artifact
        )

        st.markdown("---")
        st.markdown("### 🎯 Live Model Prediction & Historical Benchmark")

        # Top Section: Two-column layout (Prediction Metric Box + Historical Benchmark Bar Chart)
        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            st.markdown(f"""
            <div class="prediction-box">
                <div class="prediction-title">Predicted Hourly Bike Rentals</div>
                <div class="prediction-metric">{pred_val:,}</div>
                <div class="prediction-unit">Bikes / Hour (Exact: {pred_float:.1f})</div>
                <div class="badge-pill" style="background-color: {tier_color}; color: white;">
                    {tier_label}
                </div>
                <p style="margin-top: 1.2rem; font-size: 1rem; color: #E2E8F0; max-width: 650px; margin-left: auto; margin-right: auto;">
                    {tier_desc}
                </p>
            </div>
            """, unsafe_allow_html=True)
            st.caption(f"🤖 Inferred using **{model_used}** trained with `log1p(count)` inverse transformation.")

        with res_col2:
            sel_hour = int(active_payload.get("_hour", input_hour))
            is_wd = bool(active_payload.get("workingday", 1))
            fig_benchmark = create_selected_hour_benchmark_chart(
                selected_hour=sel_hour,
                predicted_count=pred_float,
                historical_stats=historical_stats,
                is_workingday=is_wd
            )
            st.plotly_chart(fig_benchmark, use_container_width=True)

        st.warning("⚠️ **Model Notice:** This is an operational machine learning forecast for station rebalancing and fleet sizing, not a guaranteed exact count.")

        # ======================================================================
        # 3. NEXT 24 HOURS FORECAST
        # ======================================================================
        st.markdown("---")
        st.markdown("### 📅 Next 24 Hours Continuous Demand Forecast")
        st.caption(
            "Hourly demand projected using the saved machine learning model starting from the selected target timestamp. "
            "The selected meteorological inputs serve as the environmental baseline. Future weather telemetry has not been independently forecast."
        )

        # 24-Hour Summary KPI Cards
        total_24h = float(forecast_24h["predicted_demand"].sum())
        max_idx = forecast_24h["predicted_demand"].idxmax()
        min_idx = forecast_24h["predicted_demand"].idxmin()
        peak_24h_label = forecast_24h.loc[max_idx, "time_label"]
        peak_24h_val = float(forecast_24h.loc[max_idx, "predicted_demand"])
        trough_24h_label = forecast_24h.loc[min_idx, "time_label"]
        trough_24h_val = float(forecast_24h.loc[min_idx, "predicted_demand"])

        kpi_fc1, kpi_fc2, kpi_fc3 = st.columns(3)
        with kpi_fc1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">24-Hour Projected Volume</div>
                <div class="kpi-value" style="color: #38BDF8;">{total_24h:,.0f}</div>
                <div class="kpi-sub">Total expected trips across 24h</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_fc2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">24-Hour Peak Forecast</div>
                <div class="kpi-value" style="color: #FF6B00;">{peak_24h_val:.0f}</div>
                <div class="kpi-sub">Peak time: {peak_24h_label}</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi_fc3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">24-Hour Low Demand</div>
                <div class="kpi-value" style="color: #94A3B8;">{trough_24h_val:.0f}</div>
                <div class="kpi-sub">Trough time: {trough_24h_label}</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Dynamic Plotly 24-Hour Forecast Chart
        fig_forecast = create_interactive_forecast_chart(
            forecast_df=forecast_24h,
            historical_stats=historical_stats,
            selected_hour=sel_hour
        )
        st.plotly_chart(fig_forecast, use_container_width=True)

        with st.expander("📋 View Complete 24-Hour Numerical Forecast Schedule"):
            table_display = forecast_24h[["datetime_str", "hour", "time_label", "predicted_demand", "predicted_demand_int", "demand_level"]].copy()
            table_display.columns = ["Timestamp", "Hour (0-23)", "Timeline Offset", "Exact Forecast", "Rounded Volume", "Demand Tier"]
            st.dataframe(table_display, use_container_width=True)

        # ======================================================================
        # 4. WHAT-IF ANALYSIS (INTERACTIVE SCENARIO SIMULATION)
        # ======================================================================
        st.markdown("---")
        st.markdown("### 🧪 What-If Scenario Analysis & Environmental Sensitivity")
        st.markdown(
            "Simulate how demand would react if ambient weather or temperature suddenly shifts. "
            "All scenarios are evaluated in real time using the saved machine learning model."
        )

        # Interactive controls for What-If scenario
        wi_col1, wi_col2, wi_col3 = st.columns(3)
        with wi_col1:
            whatif_temp_delta = st.slider("Temperature Adjustment (Δ °C)", min_value=-15.0, max_value=15.0, value=0.0, step=1.0, help="Shift temperature up or down relative to baseline.")
        with wi_col2:
            whatif_weather = st.selectbox(
                "Simulated Weather Condition",
                options=[1, 2, 3, 4],
                format_func=lambda w: {1: "1: Clear / Fair", 2: "2: Misty / Overcast", 3: "3: Light Rain / Snow", 4: "4: Heavy Storm / Fog"}[w],
                index=int(active_payload.get("weather", 1)) - 1
            )
        with wi_col3:
            whatif_hum = st.slider("Simulated Humidity (%)", min_value=10, max_value=100, value=int(active_payload.get("humidity", 55)), step=5)

        # Compute What-If prediction using saved model
        simulated_temp = float(np.clip(active_payload["temp"] + whatif_temp_delta, 0.0, 45.0))
        temp_diff_base = float(active_payload["atemp"]) - float(active_payload["temp"])
        simulated_atemp = float(np.clip(simulated_temp + temp_diff_base, 0.0, 50.0))

        whatif_payload = dict(active_payload)
        whatif_payload["temp"] = simulated_temp
        whatif_payload["atemp"] = simulated_atemp
        whatif_payload["weather"] = int(whatif_weather)
        whatif_payload["humidity"] = int(whatif_hum)

        whatif_res = predict_demand(whatif_payload, artifact=artifact)
        whatif_pred = whatif_res["prediction"]
        whatif_pred_int = whatif_res["prediction_int"]
        whatif_tier = whatif_res["demand_level"]
        whatif_color = whatif_res["demand_color"]

        # Delta calculation
        pred_delta = whatif_pred - pred_float
        pct_delta = (pred_delta / pred_float) * 100 if pred_float > 0 else 0.0
        sign_str = "+" if pred_delta >= 0 else ""

        # What-if side by side cards
        sc_col1, sc_col2, sc_col3 = st.columns(3)
        with sc_col1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Baseline Forecast</div>
                <div class="kpi-value">{pred_val:,}</div>
                <div class="kpi-sub">Temp: {active_payload['temp']:.1f}°C | Weather: {active_payload['weather']}</div>
            </div>
            """, unsafe_allow_html=True)
        with sc_col2:
            st.markdown(f"""
            <div class="kpi-card" style="border-color: {whatif_color};">
                <div class="kpi-title">What-If Scenario Forecast</div>
                <div class="kpi-value" style="color: {whatif_color};">{whatif_pred_int:,}</div>
                <div class="kpi-sub">Temp: {simulated_temp:.1f}°C | Weather: {whatif_weather}</div>
            </div>
            """, unsafe_allow_html=True)
        with sc_col3:
            delta_color = "#10B981" if pred_delta >= 0 else "#EF4444"
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Scenario Net Impact</div>
                <div class="kpi-value" style="color: {delta_color};">{sign_str}{pred_delta:,.0f}</div>
                <div class="kpi-sub">{sign_str}{pct_delta:.1f}% relative change</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # What-If Visual Tabs
        wi_tab1, wi_tab2 = st.tabs([
            "📈 Temperature Sensitivity Curve",
            "🌦️ Adverse Weather Scenarios Benchmark"
        ])

        with wi_tab1:
            st.caption("Continuous sensitivity curve showing how demand scales across 5°C to 40°C holding all other input parameters fixed at current settings.")
            sens_df = generate_temperature_sensitivity(active_payload, temp_min=5.0, temp_max=40.0, step=1.0, artifact=artifact)
            fig_sens = create_temperature_sensitivity_chart(sens_df, current_temp=float(active_payload["temp"]), current_pred=pred_float)
            st.plotly_chart(fig_sens, use_container_width=True)

        with wi_tab2:
            st.caption("Simulating demand under each of the 4 meteorological weather severity classes while holding all other parameters fixed.")
            scenarios = []
            for w_code, w_name, w_clr in [
                (1, "1: Clear / Few Clouds", "#10B981"),
                (2, "2: Mist / Overcast", "#38BDF8"),
                (3, "3: Light Rain / Snow", "#F59E0B"),
                (4, "4: Heavy Storm / Fog", "#EF4444")
            ]:
                sc_payload = dict(active_payload)
                sc_payload["weather"] = w_code
                sc_res = predict_demand(sc_payload, artifact=artifact)
                scenarios.append({
                    "name": w_name,
                    "prediction": sc_res["prediction"],
                    "color": w_clr
                })
            fig_scenarios = create_what_if_scenarios_chart(scenarios)
            st.plotly_chart(fig_scenarios, use_container_width=True)

        # Preprocessed breakdown expander
        with st.expander("🔍 View Preprocessed Input Telemetry Breakdown", expanded=False):
            summary_df = pd.DataFrame([active_payload]).T.reset_index()
            summary_df.columns = ["Input Feature", "Specified Value"]
            summary_df["Specified Value"] = summary_df["Specified Value"].astype(str)
            st.dataframe(summary_df, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed with error: {e}")


# ==============================================================================
# VIEW 3: MODEL LEADERBOARD
# ==============================================================================
elif selected_page == "Model Comparison":
    st.markdown("## 🏆 Machine Learning Model Benchmark Leaderboard")
    st.markdown(
        "To identify the optimal architecture for bike demand forecasting, candidate models were benchmarked "
        "on the identical chronological hold-out validation set. Per the conceptual reference paper by Jimmy Du et al., "
        "**RMSLE** serves as the primary selection criterion."
    )

    comp_csv_path = os.path.join("reports", "model_comparison.csv")
    if not os.path.exists(comp_csv_path):
        st.warning("Model comparison data not found. Please execute `python train.py` first.")
        st.stop()

    comp_df = pd.read_csv(comp_csv_path)

    # Display Leaderboard
    st.markdown("### 🥇 Validation Leaderboard")
    display_df = comp_df.copy()
    display_df.columns = [c.upper() for c in display_df.columns]
    st.dataframe(
        display_df.style.highlight_min(subset=["RMSLE", "MAE", "RMSE"], color="#064E3B"),
        use_container_width=True
    )

    winner = comp_df.sort_values("rmsle").iloc[0]
    st.success(
        f"🏆 **Winning Model:** **{winner['model_name']}** achieved the lowest error with **RMSLE = {winner['rmsle']:.4f}**, "
        f"**MAE = {winner['mae']:.2f}**, and **RMSE = {winner['rmse']:.2f}**."
    )

    # Comparative Metric Bar Chart
    st.markdown("### 📊 Error Metrics Across Architectures")
    fig_comp, ax = plt.subplots(1, 3, figsize=(15, 4.5))

    models = comp_df["model_name"]
    colors = ["#2563EB", "#FF6B00", "#7C3AED"]

    # RMSLE
    ax[0].bar(models, comp_df["rmsle"], color=colors, edgecolor="black", alpha=0.85)
    ax[0].set_title("Validation RMSLE (Lower is Better)")
    ax[0].set_ylabel("RMSLE")
    for p in ax[0].patches:
        ax[0].annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                       ha='center', va='bottom', fontsize=9, fontweight="bold")

    # MAE
    ax[1].bar(models, comp_df["mae"], color=colors, edgecolor="black", alpha=0.85)
    ax[1].set_title("Validation MAE (Lower is Better)")
    ax[1].set_ylabel("Bikes / Hour")
    for p in ax[1].patches:
        ax[1].annotate(f"{p.get_height():.1f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                       ha='center', va='bottom', fontsize=9, fontweight="bold")

    # RMSE
    ax[2].bar(models, comp_df["rmse"], color=colors, edgecolor="black", alpha=0.85)
    ax[2].set_title("Validation RMSE (Lower is Better)")
    ax[2].set_ylabel("Bikes / Hour")
    for p in ax[2].patches:
        ax[2].annotate(f"{p.get_height():.1f}", (p.get_x() + p.get_width() / 2., p.get_height()),
                       ha='center', va='bottom', fontsize=9, fontweight="bold")

    for a in ax:
        a.tick_params(axis='x', rotation=15)
        a.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    st.pyplot(fig_comp, use_container_width=True)
    plt.close(fig_comp)

    # Actual vs Predicted plot
    actual_pred_path = os.path.join("reports", "actual_vs_predicted.png")
    if os.path.exists(actual_pred_path):
        st.markdown("### 🎯 Actual vs Predicted Demand Tracking")
        st.caption("Visualizing alignment between ground truth test observations and winning model forecasts.")
        st.image(actual_pred_path, use_container_width=True)


# ==============================================================================
# VIEW 4: DATA INSIGHTS (EDA)
# ==============================================================================
elif selected_page == "Data Insights (EDA)":
    st.markdown("## 📈 Exploratory Data Analysis & Empirical Insights")
    st.markdown(
        "Exploratory Data Analysis illuminates the underlying physical distributions, weather dependencies, "
        "and human behavioral rhythms governing urban mobility."
    )

    if dataset_df is None:
        st.error("Dataset unavailable.")
        st.stop()

    ins = get_dataset_insights(dataset_df)

    # Dynamic Insights Callout Box
    st.markdown(f"""
    <div style="background: #111522; border-left: 4px solid #FF6B00; padding: 1.2rem 1.6rem; border-radius: 0 12px 12px 0; margin-bottom: 1.5rem; border: 1px solid rgba(255, 255, 255, 0.08); border-left: 4px solid #FF6B00;">
        <h4 style="margin: 0 0 0.6rem 0; color: #FF6B00;">🔍 Key Empirical Findings from Dataset</h4>
        <ul style="margin: 0; padding-left: 1.2rem; color: #CBD5E1; line-height: 1.7;">
            <li><b>Peak Demand Hour:</b> Highest average demand occurs at <b>{ins['peak_hour']}:00</b> ({ins['peak_hour_avg']} bikes/hour), driven by evening homeward commuter transit.</li>
            <li><b>Lowest Demand Hour:</b> Minimum activity occurs at <b>{ins['lowest_hour']}:00</b> ({ins['lowest_hour_avg']} bikes/hour) during the early morning lull.</li>
            <li><b>Peak Month:</b> Rental demand reaches its seasonal zenith in <b>{ins['peak_month']}</b> ({ins['peak_month_avg']} bikes/hour) during warm, pleasant weather.</li>
            <li><b>Working Day vs Weekend:</b> Working days average <b>{ins['working_day_avg']}</b> bikes/hour vs <b>{ins['non_working_day_avg']}</b> bikes/hour on weekends/holidays.</li>
            <li><b>Weather Elasticity:</b> Clear conditions average <b>{ins['clear_weather_avg']}</b> bikes/hour, dropping by <b>{ins['weather_drop_pct']}%</b> during rain/snow to <b>{ins['rain_weather_avg']}</b> bikes/hour.</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    # EDA Visualizations Tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "Distribution & Skewness",
        "Diurnal & Calendar Cycles",
        "Weather & Temperature",
        "Feature Correlation Heatmap"
    ])

    with tab1:
        st.markdown("#### Rental Count Distribution")
        st.write("Raw hourly counts exhibit strong positive skew. Log1p transformation stabilizes the variance and produces an approximately normal distribution.")
        fig_dist = plot_count_distribution(dataset_df)
        st.pyplot(fig_dist, use_container_width=True)
        plt.close(fig_dist)

    with tab2:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.markdown("#### Demand Across Days of the Week")
            fig_dow = plot_rentals_by_dayofweek(dataset_df)
            st.pyplot(fig_dow, use_container_width=True)
            plt.close(fig_dow)
        with col_t2:
            st.markdown("#### Monthly Demand Seasonality")
            fig_mon = plot_rentals_by_month(dataset_df)
            st.pyplot(fig_mon, use_container_width=True)
            plt.close(fig_mon)

    with tab3:
        col_w1, col_w2 = st.columns(2)
        with col_w1:
            st.markdown("#### Temperature vs Hourly Demand")
            fig_temp = plot_temp_vs_demand(dataset_df)
            st.pyplot(fig_temp, use_container_width=True)
            plt.close(fig_temp)
        with col_w2:
            st.markdown("#### Weather Condition Categories")
            fig_wthr = plot_rentals_by_weather(dataset_df)
            st.pyplot(fig_wthr, use_container_width=True)
            plt.close(fig_wthr)

    with tab4:
        st.markdown("#### Numerical Feature Correlation Matrix")
        fig_corr = plot_correlation_heatmap(dataset_df)
        st.pyplot(fig_corr, use_container_width=True)
        plt.close(fig_corr)
