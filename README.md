# Time Series Forecasting — FE Region Electricity Load

Hourly electricity load data from the FE (FirstEnergy) region, resampled to daily, weekly, and monthly granularities. Three models are compared at each frequency: SARIMA, Prophet, and LSTM.

---

## Results

**Daily (365-day test set)**

| Model | RMSE | MAE | MAPE |
|:---|---:|---:|---:|
| LSTM | 522.7 | 408.8 | 5.26% |
| Prophet | 725.7 | 535.0 | 6.74% |
| SARIMA | 811.5 | 628.3 | 7.97% |

**Weekly (52-week test set)**

| Model | RMSE | MAE | MAPE |
|:---|---:|---:|---:|
| LSTM | 511.6 | 418.4 | 5.34% |
| Prophet | 585.7 | 450.2 | 5.68% |
| SARIMA | 616.2 | 466.5 | 5.79% |

**Monthly (12-month test set)**

| Model | RMSE | MAE | MAPE |
|:---|---:|---:|---:|
| SARIMA | 212.9 | 169.7 | 2.12% |
| Prophet | 260.5 | 242.5 | 3.12% |

LSTM is the better fit for daily and weekly forecasting. At the monthly level, where the series is smoother, SARIMA takes over.

---

## Data

`FE_hourly.csv` from the [PJM Hourly Energy Consumption dataset](https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption) on Kaggle. Download and place it in the same directory as the notebook before running.

The file has two columns: `Datetime` and `FE_MW`. The notebook handles duplicate timestamps, fills 10 missing hourly values via time interpolation, and resamples from there.

---

## Setup

```bash
pip install -r requirements.txt
jupyter notebook FE_Time_series.ipynb
```

Python 3.9+ recommended. TensorFlow 2.x required for the LSTM cells.

---

## Notebook structure

| Section | What it does |
|:---|:---|
| Data preprocessing | Parses timestamps, deduplicates, interpolates, resamples |
| EDA | Multi-resolution plots, seasonal decomposition, ACF/PACF, outlier detection |
| Model selection | SARIMA grid search (AIC), Prophet with weekly/yearly seasonality |
| LSTM | Two-layer LSTM, 60-day lookback for daily, 12-week for weekly |
| Results | Per-model RMSE/MAE/MAPE at daily, weekly, and monthly scales |
