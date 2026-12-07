# Reactive Power and Household Electricity Demand Forecasting

24-hour-ahead forecasting of hourly household electricity demand, with a focus on whether reactive power improves forecasts. Statistical, machine-learning and foundation models are compared under one leakage-free, rolling-origin evaluation.

## Dataset
[UCI Individual Household Electric Power Consumption](https://doi.org/10.24432/C58K54) (Hebrail and Berard, 2006): minute-level measurements from one household, December 2006 – November 2010. The notebook downloads the data automatically if `household_power_consumption.txt` is not present.

- **Target:** `Global_active_power`, hourly mean (kW)
- **Horizon:** 24 hours, forecast issued every 24 hours (rolling origin)
- **Split:** chronological train / validation / test (final 14 days)
- **Metrics:** MAE, RMSE, bias, prediction-interval coverage

## Models
| Group | Models |
|---|---|
| Benchmarks | Historical mean, naive, drift, daily seasonal naive, weekly seasonal naive |
| Statistical | ARIMA (147-model AIC grid), SARIMA (s = 24), SARIMAX with lagged electrical covariates |
| Machine learning | XGBoost with lag, rolling, calendar and reactive-power features |
| Foundation model | Chronos (zero-shot) |

Reactive-power ablations are run for SARIMAX, XGBoost and across models. All covariates are lagged so they are known at the forecast origin.


## Requirements
```
numpy
pandas
matplotlib
statsmodels
scikit-learn
xgboost
torch
chronos-forecasting
```

## Outputs
The notebook prints all metric tables and saves every figure as a PNG, including the decomposition, ACF/PACF, residual diagnostics, feature importance, reactive-power ablations and `all_model_forecasts.png` (every model against actual demand on the test period).
