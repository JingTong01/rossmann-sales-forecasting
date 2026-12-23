# Retail Demand Forecasting: Rossmann Store Sales — LightGBM vs Random Forest

Forecasting daily sales for 1,115 Rossmann drugstores six weeks ahead, to support staffing and stock planning.

![Actual vs predicted sales](figures/actual_vs_predicted.png)

## Business question
Store managers plan staff and inventory weeks in advance. How accurately can we forecast each store's daily sales 6 weeks ahead, and what drives the forecast?

## Key results
| Model | RMSPE | MAPE | Error vs baseline | Training time |
|---|---|---|---|---|
| Baseline (store × weekday × promo average) | 0.147 | 0.108 | – | – |
| Random forest | 0.151 | 0.110 | +3% | 51 s |
| **LightGBM** | **0.127** | **0.092** | **−13%** | 87 s |

*Validation: last 6 weeks of the data (20 Jun – 31 Jul 2015).*

- **Winner: LightGBM.** Bootstrap 95% CI for the RMSPE difference (Random Forest − LightGBM), resampling stores: **[0.022, 0.026]**, entirely above zero, so the advantage is robust.
- **Confirmed on Kaggle's hidden test set:** late submission scored a **private RMSPE of 0.123** (public 0.109), close to the validation result. The winning private score was about 0.10.
- **Main drivers (both models agree):** recent store sales history (28-day average and 42-day lag), promotions, and calendar effects (weekday, seasonality). Competition and Promo2 features add little.
- **Why Random Forest lost:** it sees the 1,115 store IDs as plain numbers and barely uses them, while LightGBM treats them as categories and ranks the store ID as its second most important feature.
- **Hardest cases:** rare events the features cannot see. Store 292, for example, shows a five-fold sales spike at the end of June followed by a collapse, likely a clearance sale before closure.

![Model comparison](figures/model_comparison.png)

## Data
[Rossmann Store Sales (Kaggle)](https://www.kaggle.com/c/rossmann-store-sales/data): about 1 million daily records from 2013-01 to 2015-07, plus store metadata (type, assortment, competition, promotions).
The data is not included in this repo. Download `train.csv` and `store.csv` into `data/`.

## Approach
1. **Leakage-safe features:** lag and rolling features use only sales at least 42 days old, matching the 6-week forecast horizon. `Customers` is excluded because it is unknown at forecast time.
2. **Feature engineering:** calendar features, competition age, Promo2 timing, store type and assortment.
3. **Time-based validation:** the last 6 weeks are held out; no random splits.
4. **Models:** LightGBM (early stopping) and Random Forest, both on log(sales) with identical features and split, compared against a naive baseline.
5. **Fair comparison:** RMSPE/MAPE, training time, a bootstrap confidence interval over stores, and per-store win rates.
6. **Error analysis:** errors by store, promo and weekday.

![Feature importance](figures/feature_importance.png)

## Limitations and next steps
- Tree models cannot extrapolate trends beyond the training range.
- The Kaggle test period is 48 days, so its last 6 days have no 42-day lag feature.
- Random Forest was not tuned; LightGBM used early stopping.
- No external data (weather, local events).
- Next: store-level average features, rolling-origin backtesting, SHAP values, and prediction intervals for planning under uncertainty.

## How to run
```bash
pip install -r requirements.txt
# put train.csv and store.csv in data/
jupyter notebook notebooks/rossmann_forecast_lgbm_vs_rf.ipynb
```

## Repository structure
```
├── data/            # raw data (not tracked)
├── figures/         # charts used in this README
├── notebooks/       # analysis notebook
├── requirements.txt
└── README.md
```

## Author
Jing Tong · [GitHub](https://github.com/JingTong01)
