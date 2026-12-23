# Load Kaggle's test set: the 6 weeks to forecast
test = pd.read_csv(DATA/ "test.csv", parse_dates=["Date"], dtype={"StateHoliday": str})
print(test["Date"].min().date(), "->", test["Date"].max().date(), len(test), "rows")

# A few rows have no Open value: assume open (predicting 0 for an open store is costly)
test["Open"] = test["Open"].fillna(1)
t = test.merge(store, on="Store", how="left")

# Lag features, built from the full sales history in train.csv (same logic as Step 3)
hist = train[["Store", "Date", "Sales"]].sort_values(["Store", "Date"])

lag = hist.copy()
lag["Date"] = lag["Date"] + pd.Timedelta(days=42)
t = t.merge(lag.rename(columns={"Sales": "Sales_lag42"}), on=["Store", "Date"], how="left")

roll = (hist.set_index("Date")
            .groupby("Store")["Sales"]
            .rolling("28D").mean()
            .reset_index()
            .rename(columns={"Sales": "Sales_roll28_lag42"}))
roll["Date"] = roll["Date"] + pd.Timedelta(days=42)
t = t.merge(roll, on=["Store", "Date"], how="left")
# Note: the test period is 48 days, so the last 6 days (12-17 Sep) have no
# 42-day lag (it would need sales from 1-6 Aug). They stay NaN; LightGBM handles that.

# Same features as Step 5
t["Year"] = t["Date"].dt.year
t["Month"] = t["Date"].dt.month
t["Day"] = t["Date"].dt.day
t["WeekOfYear"] = t["Date"].dt.isocalendar().week.astype(int)
t["DayOfYear"] = t["Date"].dt.day_of_year
t["CompetitionOpenMonths"] = (
    12 * (t["Year"] - t["CompetitionOpenSinceYear"])
    + (t["Month"] - t["CompetitionOpenSinceMonth"])
).clip(lower=0)
t["Promo2Weeks"] = (
    52 * (t["Year"] - t["Promo2SinceYear"])
    + (t["WeekOfYear"] - t["Promo2SinceWeek"])
)
month_str = t["Month"].map(month_abbr)
in_interval = [m in str(pi).split(",") for m, pi in zip(month_str, t["PromoInterval"])]
t["IsPromo2Month"] = (np.array(in_interval) & (t["Promo2Weeks"] >= 0)).astype(int)

# Use exactly the same category levels as in training
for c in cat_cols:
    t[c] = pd.Categorical(t[c], categories=df[c].cat.categories)

# Predict with the final model from Step 14 (convert back from log scale)
t["Sales"] = np.expm1(final_model.predict(t[features]))
t.loc[t["Open"] == 0, "Sales"] = 0          # closed stores sell nothing

submission = t[["Id", "Sales"]].sort_values("Id")
submission.to_csv("DATA/submission.csv", index=False)
print(submission.head())
print("saved ../submission.csv with", len(submission), "rows")
