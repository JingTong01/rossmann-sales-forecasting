# %% [markdown]
# # Rossmann Store Sales: demand forecasting, LightGBM vs Random Forest
# Goal: forecast daily sales per store 6 weeks ahead.
#
# Data: https://www.kaggle.com/c/rossmann-store-sales/data
#

# %% STEP 1 - Imports and loading
import numpy as np
import pandas as pd
import lightgbm as lgb
import matplotlib.pyplot as plt
import time
from sklearn.ensemble import RandomForestRegressor
from pathlib import Path

PROJECT = Path(r"D:\0statistic project\rossmann-sales-forecasting")
DATA = PROJECT / "data"
FIG = PROJECT / "figures"
FIG.mkdir(exist_ok=True)   # charts are saved here for the README

# StateHoliday mixes 0 and "0" in the raw file, so read it as text
train = pd.read_csv(DATA / "train.csv", parse_dates=["Date"],dtype={"StateHoliday": str})
store = pd.read_csv(DATA / "store.csv")

df = train.merge(store, on="Store", how="left")
print(df.shape)
print(df["Date"].min(), "->", df["Date"].max())
df.head()

# %% STEP 2 - Quick exploration (look before you model)
print(df.describe().T)
print(df.isna().mean().sort_values(ascending=False).head(10))

# Average sales by day of week and promo: you should see strong patterns
print(df[df.Open == 1].groupby(["DayOfWeek", "Promo"])["Sales"].mean().unstack())

# %% STEP 3 - Lag features (built BEFORE removing closed days)
# We forecast 6 weeks (42 days) ahead, so we may only use information
# that is at least 42 days old. Shorter lags would leak the future.
df = df.sort_values(["Store", "Date"])

# Sales of the same store exactly 42 days earlier
lag = df[["Store", "Date", "Sales"]].copy()
lag["Date"] = lag["Date"] + pd.Timedelta(days=42)
lag = lag.rename(columns={"Sales": "Sales_lag42"})
df = df.merge(lag, on=["Store", "Date"], how="left")

# 28-day rolling average of sales, shifted 42 days back
roll = (df.set_index("Date")
          .groupby("Store")["Sales"]
          .rolling("28D").mean()
          .reset_index()
          .rename(columns={"Sales": "Sales_roll28_lag42"}))
roll["Date"] = roll["Date"] + pd.Timedelta(days=42)
df = df.merge(roll, on=["Store", "Date"], how="left")

# %% STEP 4 - Cleaning
# Closed days always have 0 sales: nothing to predict there.
df = df[(df["Open"] == 1) & (df["Sales"] > 0)].copy()

# %% STEP 5 - Feature engineering
# Date features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)
df["DayOfYear"] = df["Date"].dt.dayofyear

# How long has the nearest competitor been open (months)?
df["CompetitionOpenMonths"] = (
    12 * (df["Year"] - df["CompetitionOpenSinceYear"])
    + (df["Month"] - df["CompetitionOpenSinceMonth"])
).clip(lower=0)   # negative = competitor not open yet -> 0

# How long has the store taken part in Promo2 (weeks)?
df["Promo2Weeks"] = (
    52 * (df["Year"] - df["Promo2SinceYear"])
    + (df["WeekOfYear"] - df["Promo2SinceWeek"])
)

# Is this month one of the store's Promo2 restart months?
month_abbr = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
              7: "Jul", 8: "Aug", 9: "Sept", 10: "Oct", 11: "Nov", 12: "Dec"}
month_str = df["Month"].map(month_abbr)
in_interval = [m in str(pi).split(",") for m, pi in zip(month_str, df["PromoInterval"])]
df["IsPromo2Month"] = (np.array(in_interval) & (df["Promo2Weeks"] >= 0)).astype(int)

# Categorical columns: LightGBM handles these natively
cat_cols = ["Store", "StoreType", "Assortment", "StateHoliday"]
for c in cat_cols:
    df[c] = df[c].astype("category")

features = [
    "Store", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday",
    "StoreType", "Assortment", "CompetitionDistance",
    "CompetitionOpenMonths", "Promo2", "Promo2Weeks", "IsPromo2Month",
    "Year", "Month", "Day", "WeekOfYear", "DayOfYear",
    "Sales_lag42", "Sales_roll28_lag42",
]
# Note: "Customers" is NOT a feature. You don't know tomorrow's customer
# count in advance, so using it would be leakage.

# %% STEP 6 - Time-based train / validation split
# Never split time series randomly. Validate on the LAST 6 weeks.
cutoff = df["Date"].max() - pd.Timedelta(days=41)
tr = df[df["Date"] < cutoff]
va = df[df["Date"] >= cutoff]
print("train:", tr["Date"].min().date(), "->", tr["Date"].max().date(), len(tr))
print("valid:", va["Date"].min().date(), "->", va["Date"].max().date(), len(va))

# %% STEP 7 - Metric and baseline
def rmspe(y_true, y_pred):
    """Root mean squared percentage error (the Kaggle metric)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2))

def mape(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true))

# Baseline: average sales per store x weekday x promo from the training period
base = tr.groupby(["Store", "DayOfWeek", "Promo"], observed=True)["Sales"].mean()
base_pred = va.set_index(["Store", "DayOfWeek", "Promo"]).index.map(base)
base_pred = pd.Series(base_pred, index=va.index).fillna(tr["Sales"].mean())

print(f"Baseline   RMSPE {rmspe(va.Sales, base_pred):.4f}   MAPE {mape(va.Sales, base_pred):.4f}")

# %% STEP 8 - Train LightGBM
# Predict log(sales): sales are skewed, and the log makes errors relative,
# which matches the percentage-based metric. Both models use the same target.
va = va.copy()
results = {}   # collects metrics for the comparison table

dtrain = lgb.Dataset(tr[features], label=np.log1p(tr["Sales"]),
                     categorical_feature=cat_cols)
dvalid = lgb.Dataset(va[features], label=np.log1p(va["Sales"]),
                     categorical_feature=cat_cols, reference=dtrain)

lgb_params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,   # each tree sees 80% of features
    "bagging_fraction": 0.8,   # each tree sees 80% of rows
    "bagging_freq": 1,
    "seed": 42,
    "verbose": -1,
}

t0 = time.time()
lgb_model = lgb.train(
    lgb_params, dtrain,
    num_boost_round=5000,
    valid_sets=[dtrain, dvalid], valid_names=["train", "valid"],
    callbacks=[lgb.early_stopping(100), lgb.log_evaluation(200)],
)
lgb_train_time = time.time() - t0

t0 = time.time()
va["pred_lgb"] = np.expm1(lgb_model.predict(va[features], num_iteration=lgb_model.best_iteration))
lgb_pred_time = time.time() - t0
print(f"LightGBM: best iteration {lgb_model.best_iteration}, trained in {lgb_train_time:.0f}s")

# %% STEP 9 - Train Random Forest
# scikit-learn needs plain numbers: no category dtype, and NaN is safest replaced.
# Trees split on thresholds, so category codes and a -1 "missing" value work fine.
def to_rf_matrix(d):
    X = d[features].copy()
    for c in cat_cols:
        X[c] = X[c].cat.codes          # category -> integer code
    return X.fillna(-1)                # missing -> -1

X_tr_rf, X_va_rf = to_rf_matrix(tr), to_rf_matrix(va)

rf_model = RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=5,     # stops trees from memorising single days
    max_features=0.5,       # each split considers half of the features
    max_samples=0.25,       # each tree sees 25% of rows: keeps time and memory sane
    n_jobs=-1,              # use all CPU cores
    random_state=42,
)
# Tip: if this is too slow or runs out of memory on your laptop,
# lower n_estimators to 100 or max_samples to 0.1.

t0 = time.time()
rf_model.fit(X_tr_rf, np.log1p(tr["Sales"]))
rf_train_time = time.time() - t0

t0 = time.time()
va["pred_rf"] = np.expm1(rf_model.predict(X_va_rf))
rf_pred_time = time.time() - t0
print(f"Random forest trained in {rf_train_time:.0f}s")

# %% STEP 10 - Compare the models
results = pd.DataFrame({
    "Baseline": {"RMSPE": rmspe(va.Sales, base_pred), "MAPE": mape(va.Sales, base_pred),
                 "train_s": 0.0, "predict_s": 0.0},
    "Random forest": {"RMSPE": rmspe(va.Sales, va.pred_rf), "MAPE": mape(va.Sales, va.pred_rf),
                      "train_s": rf_train_time, "predict_s": rf_pred_time},
    "LightGBM": {"RMSPE": rmspe(va.Sales, va.pred_lgb), "MAPE": mape(va.Sales, va.pred_lgb),
                 "train_s": lgb_train_time, "predict_s": lgb_pred_time},
}).T
results["RMSPE_vs_baseline_%"] = 100 * (1 - results["RMSPE"] / results.loc["Baseline", "RMSPE"])
print(results.round(4))
results.round(4).to_csv(FIG / "model_comparison.csv")   # paste this into the README

ax = results[["RMSPE", "MAPE"]].plot.bar(figsize=(7, 4), rot=0)
ax.set_ylabel("error (lower is better)")
ax.set_title("Validation error: last 6 weeks")
plt.tight_layout()
plt.savefig(FIG / "model_comparison.png", dpi=150)
plt.show()

# %% STEP 11 - Is the difference real? Bootstrap over stores
# One validation number can be luck. Resample stores with replacement and
# recompute the RMSPE difference many times to get a 95% interval.
va["sqerr_lgb"] = ((va.Sales - va.pred_lgb) / va.Sales) ** 2
va["sqerr_rf"] = ((va.Sales - va.pred_rf) / va.Sales) ** 2
per_store = va.groupby("Store", observed=True)[["sqerr_lgb", "sqerr_rf"]].agg(["sum", "count"])

rng = np.random.default_rng(42)
stores = per_store.index.to_numpy()
diffs = []
for _ in range(1000):
    sample = per_store.loc[rng.choice(stores, size=len(stores), replace=True)]
    n = sample[("sqerr_lgb", "count")].sum()
    r_lgb = np.sqrt(sample[("sqerr_lgb", "sum")].sum() / n)
    r_rf = np.sqrt(sample[("sqerr_rf", "sum")].sum() / n)
    diffs.append(r_rf - r_lgb)          # positive = LightGBM better
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"RMSPE(RF) - RMSPE(LightGBM): 95% CI [{lo:.4f}, {hi:.4f}]")
print("LightGBM clearly better" if lo > 0 else
      "Random forest clearly better" if hi < 0 else
      "No clear winner: the difference could be noise")

# Per store: how often does each model win?
store_rmspe = va.groupby("Store", observed=True).apply(
    lambda g: pd.Series({"lgb": rmspe(g.Sales, g.pred_lgb), "rf": rmspe(g.Sales, g.pred_rf)}))
print(f"LightGBM wins in {(store_rmspe.lgb < store_rmspe.rf).mean():.0%} of stores")

# %% STEP 12 - What did each model learn?
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
imp_lgb = pd.Series(lgb_model.feature_importance("gain"), index=features)
(imp_lgb / imp_lgb.sum()).sort_values().tail(12).plot.barh(ax=axes[0], title="LightGBM (gain)")
imp_rf = pd.Series(rf_model.feature_importances_, index=features)
imp_rf.sort_values().tail(12).plot.barh(ax=axes[1], title="Random forest (impurity)")
for a in axes:
    a.set_xlabel("share of importance")
plt.tight_layout()
plt.savefig(FIG / "feature_importance.png", dpi=150)
plt.show()
# If both models agree on the top drivers, your story about the data is robust.

# %% STEP 13 - Error analysis: where does each model struggle?
# Error by weekday and promo, for both models
for name, col in [("LightGBM", "pred_lgb"), ("Random forest", "pred_rf")]:
    ape = (va.Sales - va[col]).abs() / va.Sales
    print(f"\n{name}: mean abs % error by Promo x DayOfWeek")
    print(ape.groupby([va.Promo, va.DayOfWeek]).mean().unstack().round(3))

# Actual vs predicted for the hardest store (by LightGBM error)
worst = store_rmspe["lgb"].idxmax()
s = va[va["Store"] == worst]
plt.figure(figsize=(10, 4))
plt.plot(s["Date"], s["Sales"], label="actual", color="black")
plt.plot(s["Date"], s["pred_lgb"], label="LightGBM")
plt.plot(s["Date"], s["pred_rf"], label="Random forest", alpha=0.8)
plt.title(f"Store {worst}: actual vs predicted")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "actual_vs_predicted.png", dpi=150)
plt.show()

# %% STEP 14 - Retrain the winner on all data and save
# (shown for LightGBM; swap in the random forest if it won)
final_rounds = int(lgb_model.best_iteration * 1.05)
dall = lgb.Dataset(df[features], label=np.log1p(df["Sales"]),
                   categorical_feature=cat_cols)
final_model = lgb.train(lgb_params, dall, num_boost_round=final_rounds)
final_model.save_model("rossmann_lgbm.txt")
print("saved rossmann_lgbm.txt")
