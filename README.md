# 🚲 BikeDemand AI — Bike Rental Demand Forecasting

> **A Complete Machine Learning Web Application for Hourly Urban Bike-Sharing Demand Forecasting**  
> *Built with Python, Scikit-Learn, Streamlit, and Seaborn*

[Project report and team details (PDF)](PROJECT_REPORT.pdf)

---

## 📖 1. Project Overview & Problem Statement

Urban bicycle-sharing programs (such as *Capital Bikeshare* in Washington, D.C., *Citi Bike* in New York, and *Yulu* in India) provide automated, eco-friendly transit for millions of daily commuters. However, a major operational challenge faced by fleet operators is **spatial demand asymmetry**:
- During morning rush hours (7:00 AM – 9:00 AM), thousands of commuters ride from residential zones toward commercial hubs, draining residential docks and overwhelming business station docks.
- During evening rush hours (5:00 PM – 7:00 PM), the flow reverses.
- Weather anomalies (sudden downpours, high humidity, freezing temperatures) abruptly collapse leisure and commuter ridership.

**BikeDemand AI** solves this problem by predicting the **exact hourly demand (`count`)** of bicycle rentals based on temporal signals (hour, day of week, season, holiday, working day) and meteorological telemetry (temperature, feels-like temperature, humidity, wind speed).

### 🎓 Conceptual Reference Paper
This application implements the methodology from the foundational research paper:
> **"Forecasting Bike Rental Demand"**  
> *Jimmy Du, Rolland He, Zhivko Zhechev* (Stanford CS229 Machine Learning).  
> **Key Finding:** Bike rental count is strictly non-negative and right-skewed. Transforming the target via $\log(1 + y)$ and optimizing **RMSLE (Root Mean Squared Logarithmic Error)** prevents unrealistic negative predictions and penalizes proportional errors equally across quiet nights and peak commuter hours.

---

## 🎯 2. Project Objectives

1. **Anti-Leakage Data Pipeline:** Standardize Kaggle and UCI dataset schemas; explicitly exclude `casual` and `registered` features from input matrices.
2. **Domain Feature Engineering:** Decompose cyclical timestamps and engineer behavioral features (`is_rush_hour`, `is_weekend_midday`, `temp_diff`, `ideal_weather`).
3. **Multi-Model Benchmark:** Train and compare:
   - **Linear Regression** (Baseline linear model)
   - **Random Forest Regressor** (Nonlinear bagging ensemble)
   - **HistGradientBoostingRegressor** (Modern tree-based gradient boosting)
4. **Target Transformation:** Train using $\log(1 + \text{count})$ and invert with $\exp(\hat{y}) - 1$, guaranteeing $\hat{y} \ge 0$.
5. **Interactive Web Dashboard:** A multi-page Streamlit web app featuring real-time predictions, demand classification badges, model leaderboards, and automated exploratory data analysis.

---

## 🛠️ 3. Technologies Used

| Category | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ (tested on Python 3.14) | Core application runtime |
| **Data Manipulation** | Pandas & NumPy | Data cleaning, schema mapping, array manipulation |
| **Machine Learning** | Scikit-Learn (`sklearn`) | Linear Regression, Random Forest, HistGradientBoosting |
| **Model Persistence** | Joblib | Serialization of pipeline and fitted estimator bundle |
| **Data Visualization** | Matplotlib & Seaborn | Publication-quality statistical visualizations |
| **Web Dashboard** | Streamlit | Real-time interactive UI with glassmorphism styling |
| **Testing** | Pytest | Unit and integration tests for pipelines and inference |

---

## 📁 4. Project Directory Structure

```text
ML/
├── app.py                     # Streamlit multi-page web application
├── train.py                   # Model training, benchmarking, and serialization pipeline
├── predict.py                 # Standalone prediction engine with input validation
├── data_loader.py             # Schema normalization, UCI/Kaggle mapping, anti-leakage guards
├── preprocessing.py          # Datetime decomposition, domain features, missing value imputation
├── evaluation.py             # Metric calculations (MAE, RMSE, RMSLE) with non-negative clipping
├── visualization.py           # Generation of all 8 EDA plots and empirical statistical insights
├── requirements.txt           # Python dependency specifications
├── README.md                  # Comprehensive documentation and viva presentation guide
├── .gitignore                 # Version control exclusions
├── data/
│   ├── train.csv              # Official Kaggle training dataset (10,886 hourly records)
│   └── test.csv               # Official test dataset (6,493 records)
├── models/
│   └── best_bike_model.joblib # Serialized best model, preprocessor, and thresholds
├── reports/
│   ├── model_comparison.csv   # Benchmark results across all 3 architectures
│   ├── model_comparison.json  # JSON leaderboard with training timestamps
│   ├── count_distribution.png # Distribution of raw vs log-transformed counts
│   ├── average_rentals_by_hour.png
│   ├── average_rentals_by_dayofweek.png
│   ├── average_rentals_by_month.png
│   ├── rentals_by_weather.png
│   ├── temp_vs_demand.png
│   ├── correlation_heatmap.png
│   └── actual_vs_predicted.png
└── tests/
    ├── test_preprocessing.py  # Tests for column mapping, feature extraction, imputation
    └── test_prediction.py     # Tests for artifact loading, validation, non-negativity
```

---

## 📊 5. Dataset Details & Schema

The dataset originates from the **Kaggle Bike Sharing Demand Competition** (Capital Bikeshare):

| Column | Type | Description | Notes |
| :--- | :--- | :--- | :--- |
| `datetime` | string / datetime | Hourly timestamp (`YYYY-MM-DD HH:00:00`) | Decomposed into hour, month, day, dayofweek |
| `season` | integer (1–4) | 1: Spring, 2: Summer, 3: Fall, 4: Winter | Categorical seasonal feature |
| `holiday` | integer (0/1) | Whether day is an official holiday | Binary calendar flag |
| `workingday` | integer (0/1) | Whether day is neither weekend nor holiday | Binary commuter flag |
| `weather` | integer (1–4) | 1: Clear, 2: Mist/Cloudy, 3: Light Rain, 4: Heavy Storm | Meteorological severity category |
| `temp` | float | Ambient temperature in Celsius (°C) | Numerical |
| `atemp` | float | Feels-like temperature in Celsius (°C) | Discomfort index (`atemp - temp`) |
| `humidity` | integer (0–100) | Relative humidity percentage | Higher humidity suppresses ridership |
| `windspeed` | float | Wind speed (km/h) | Numerical |
| `casual` | integer | Non-registered tourist rentals | **EXCLUDED FROM INPUTS (Leakage Guard)** |
| `registered` | integer | Registered commuter rentals | **EXCLUDED FROM INPUTS (Leakage Guard)** |
| `count` | integer | Total rentals (`casual + registered`) | **Target Variable ($y$)** |

> ⚠️ **Anti-Leakage Guard:** In `data_loader.py` and `preprocessing.py`, `casual` and `registered` are strictly dropped before model training because `count = casual + registered`. Including them would cause 100% artificial target leakage!

---

## ⚡ 6. Installation & Execution Guide (Windows PowerShell)

### Step 1: Open Terminal & Navigate to Project
```powershell
git clone https://github.com/badriharinivas/ML_miniProject.git
cd ML_miniProject
```

### Step 2: Create and Activate Virtual Environment
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment in PowerShell
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell displays an execution policy error, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first).*

### Step 3: Install Dependencies
```powershell
python -m pip install -r requirements.txt
```

### Step 4: Train Models & Generate Visual Reports
```powershell
python train.py
```
This script will:
- Chronologically split the data into 80% train and 20% validation.
- Train Linear Regression, Random Forest, and HistGradientBoosting.
- Display the leaderboard comparison table.
- Save the winning model to `models/best_bike_model.joblib`.
- Generate all 8 exploratory charts in `reports/`.

### Step 5: Run Automated Pytest Suite
```powershell
python -m pytest -v
```
Verifies column mapping, feature engineering, missing-value imputation, input limits, and strictly non-negative predictions.

### Step 6: Launch Streamlit Web Application
```powershell
python -m streamlit run app.py
```
The browser will automatically open at:  
👉 **[http://localhost:8501](http://localhost:8501)**

---

## 🏆 7. Model Training & Benchmark Results

Models were benchmarked on an identical **chronological 80/20 hold-out validation set** (unseen future data from August 2012 to December 2012):

| Rank | Model Architecture | RMSLE (Lower is Better) | MAE (Bikes/Hr) | RMSE (Bikes/Hr) | Training Time |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 🥇 | **HistGradientBoostingRegressor** | **0.3288** | **45.26** | **70.60** | 4.62s |
| 🥈 | **Random Forest Regressor** | **0.3824** | **53.37** | **82.76** | 1.98s |
| 🥉 | **Linear Regression (Baseline)** | **0.6526** | **78.06** | **112.25** | 0.04s |

### 📌 Why HistGradientBoosting Won:
1. **Handling Non-Linearity:** Human bike usage follows an inverted U-curve with temperature (riders increase up to ~25°C, but drop in excessive heat >36°C). Decision trees split cleanly across these non-linear thresholds.
2. **Conditional Commuter Spikes:** Commute spikes happen at 8 AM and 5 PM *only on working days*. Gradient boosted trees naturally capture these high-order interactions (`workingday == 1 AND hour == 17`).
3. **Target Log-Transform:** Predicting $\log(1 + y)$ stabilized heteroscedastic variance and directly optimized the Kaggle competition metric (RMSLE).

---

## 🧭 8. Streamlit Web Application Structure

The web application contains 5 dedicated sections accessible from the sidebar:

1. **📊 Page A: Dashboard Overview**
   - High-level KPIs: Total Dataset Records, Total Recorded Rides, Peak Demand Hour, Feature Count, Winning Model Name, Validation RMSLE.
   - Interactive charts of commuter cycles and weather sensitivity.
   - Quick navigation guide.
2. **⚡ Page B: Predict Bike Demand (Live Dynamic Analytics)**
   - **Real-Time Model Inference:** Runs the saved machine learning model on user-selected date, hour, weather, and calendar flags.
   - **Dynamic Selected-Hour Benchmark:** Compares the model's prediction against historical averages from the actual dataset (all records vs working days/weekends) with live percentage delta.
   - **Interactive 24-Hour Forecast Curve:** Plots a continuous 24-hour projected demand curve using the saved model alongside the historical baseline, with interactive Plotly tooltips and 24-hour volume/peak metrics.
   - **🧪 What-If Scenario Sandbox:** Adjust temperature, humidity, and weather conditions to simulate sudden environmental shifts in real time, featuring an interactive temperature sensitivity curve and weather disruption benchmark.
   - **Operational Recommendation:** Automatically classifies demand into operational tiers (*Low*, *Moderate*, *High*, *Peak*) with guidance for rebalancing vans.
3. **🏆 Page C: Model Comparison**
   - Interactive leaderboard table highlighting the winning model.
   - Three comparative bar charts for RMSLE, MAE, and RMSE.
   - Actual vs Predicted forecast tracking curve.
4. **📈 Page D: Data Insights (EDA)**
   - All 8 publication-quality EDA plots with tabs.
   - Dynamic, data-driven statistical insights (peak hour: 17:00, lowest hour: 4:00, clear weather demand drop: 51.5%).
5. **🎓 Page E: About the Project (Viva Guide)**
   - Complete technical explanations structured for college viva examinations.
   - Mathematical definitions of MAE, RMSE, and RMSLE.
   - Anti-leakage rationale and future architectural scope.

---

## 📸 9. Recommended Screenshots to Capture for College Submission

For your project report and viva slides, capture the following 6 screenshots from the application:

1. **Dashboard Overview:** Full view showing the 6 top KPI cards and the two main diurnal/weather preview charts.
2. **Interactive Prediction Form:** Form on Page B with sliders adjusted (e.g., Hour = 17, Temp = 25°C, Working Day = True).
3. **Prediction Result Badge:** Large glowing result metric displaying predicted bike count (e.g., `512 Bikes / Hour`) and the `Peak Demand` badge.
4. **Model Leaderboard:** Page C showing the comparative metric table and error bar charts.
5. **Actual vs Predicted Tracking Curve:** Page C showing the validation timeline comparing ground-truth count to model forecast.
6. **Correlation Heatmap & Insights:** Page D showing the Pearson correlation matrix and the empirical findings callout.

---

## 🧠 10. College Viva Q&A Guide (Explain to Your Professor)

**Q1: What is the target variable and why can't we use casual or registered users as inputs?**  
*Answer:* The target variable is `count` (total bikes rented in that hour). In the raw dataset, `count = casual + registered`. Including either casual or registered users as an input feature would be **target leakage**, because in real-world operations you never know how many casual or registered riders will arrive in advance.

**Q2: Why did you choose RMSLE as the primary evaluation metric instead of standard RMSE or MAE?**  
*Answer:* Bike demand spans from 1 bike at 3 AM to over 900 bikes during a pleasant evening rush. Standard RMSE penalizes absolute errors; an error of 10 bikes during a quiet night (actual=2, predicted=12) would carry the same penalty as an error of 10 bikes during rush hour (actual=800, predicted=810). RMSLE evaluates **relative percentage error**, treating proportionate under- and over-predictions fairly while handling the right-skewed demand distribution.

**Q3: How do you guarantee that predictions are never negative?**  
*Answer:* We train the models on $\log(1 + y)$. During inference, the model output is inverted using $\exp(\hat{y}) - 1$, and then passed through an explicit physical bound `np.clip(prediction, 0, None)`.

**Q4: Why did you perform a chronological train-validation split instead of random k-fold?**  
*Answer:* Bike rental demand is an ordered time series. Shuffling data randomly would allow the model to learn future patterns to predict past hours (future-lookahead leakage). A chronological 80/20 split tests the model on unseen future months, mirroring production deployment.

---

## 🛠️ 11. Troubleshooting & Common Errors

* **Problem: `PowerShell script execution disabled`**  
  *Solution:* Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in PowerShell before activating `.venv`.
* **Problem: `Model artifact not found` in Streamlit**  
  *Solution:* Run `python train.py` first to generate and save `models/best_bike_model.joblib`.
* **Problem: Port 8501 is already in use**  
  *Solution:* Launch Streamlit on a different port: `python -m streamlit run app.py --server.port 8502`.
