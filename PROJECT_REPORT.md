# BikeDemand AI

## Hourly Bike Rental Demand Forecasting

| Team member | Student ID |
| --- | --- |
| Badri Harinivas | PES2UG24AM037 |
| Aditya shet | PES2UG24AM015 |

## Abstract

BikeDemand AI estimates total hourly bike rentals from calendar and weather inputs. The project compares three regression models on a chronological holdout and makes the selected model available through a Streamlit dashboard. Histogram-based gradient boosting achieved the lowest validation RMSLE (0.3288) and a mean absolute error of 45.26 rentals per hour.

## Problem and dataset

Hourly demand estimates can help bike-share operators anticipate busy periods and plan fleet capacity. The target, `count`, is the total number of rentals in a given hour. The labeled [Bike Sharing Demand competition dataset](https://www.kaggle.com/competitions/bike-sharing-demand/data) contains 10,886 hourly observations. Each record includes a timestamp, season, holiday and working-day flags, weather category, temperature, feels-like temperature, humidity, and wind speed. The supplied competition test file is unlabeled. The results below use a holdout from the labeled file.

## Methodology

1. Sort records by timestamp and reserve the latest 2,178 observations for validation. Use the preceding 8,708 observations for training.
2. Exclude `casual` and `registered` from model inputs because they sum to the target and are unavailable when making a forecast.
3. Extract calendar features from the timestamp and derive indicators for rush hours, weekend midday demand, and favorable weather. Use the difference between feels-like and measured temperature as another feature. Learn median imputation values from the training set and apply them to validation and inference inputs.
4. Train Linear Regression, Random Forest, and HistGradientBoosting on `log1p(count)`. Convert predictions back to counts with `expm1` and clip negative values to zero.
5. Select the model with the lowest validation RMSLE and save the fitted estimator, preprocessor, and demand thresholds together.

## Results

| Model | RMSLE | MAE (rentals/hour) | RMSE (rentals/hour) |
| --- | ---: | ---: | ---: |
| HistGradientBoosting | **0.3288** | **45.26** | **70.60** |
| Random Forest | 0.3824 | 53.37 | 82.76 |
| Linear Regression | 0.6526 | 78.06 | 112.25 |

RMSLE measures the root mean squared difference between observed and predicted log-transformed counts. MAE measures the average absolute error in rentals per hour, while RMSE gives larger misses more weight. HistGradientBoosting reduced RMSLE by about 14% relative to Random Forest and 50% relative to Linear Regression. It also had the lowest MAE and RMSE on this holdout. The [benchmark CSV](reports/model_comparison.csv) contains the recorded metrics and training times.

![Average rentals by hour](reports/average_rentals_by_hour.png)

![Observed and predicted rentals on the validation set](reports/actual_vs_predicted.png)

## Application

The Streamlit dashboard provides an overview of historical demand, an hourly prediction form, a 24-hour demand profile, weather what-if controls, model comparisons, and exploratory charts. The dashboard classifies predicted demand using thresholds derived from the training distribution. Its forward-looking estimates depend on the calendar and weather inputs supplied by the user.

## Reproduction

From the repository root, create and activate a Python virtual environment, then run:

```powershell
python -m pip install -r requirements.txt
python train.py
python -m pytest -q
python -m streamlit run app.py
```

`train.py` reads `data/train.csv` and regenerates the model bundle and evaluation artifacts.

## Conclusion and limitations

Histogram-based gradient boosting gave the lowest error across all three metrics on the chronological holdout. The model estimates aggregate hourly demand. Station-level capacity planning would require station-specific data. A single holdout provides one estimate of future performance. Rolling-window validation across seasons would show how stable the errors are over time and under different weather conditions.
