"""Step 4: next-month drought forecast for every district.
Run after prepare_ml_dataset.py:   python forecast_next_month.py
Output: data/forecast_next_month.csv  (forecast, 80% range, probability of drought)"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from ml_features import FEATURES, TARGET, CDI_LAGS, make_features

DROUGHT = -1.0       # CDI2 <= -1.0 means "moderate drought or worse"
MIN_RESID = 300      # minimum errors needed to use month-specific uncertainty

df = make_features(pd.read_csv("data/ml_ready_dataset.csv"))
df = df.dropna(subset=CDI_LAGS + [TARGET]).copy()
df["target_month"] = df["month"] % 12 + 1          # the month being predicted


def fit(d):
    return Ridge(alpha=1.0).fit(d[FEATURES], d[TARGET])


def month_errors(err_df, target_month):
    """Past forecast errors for this calendar month (falls back to all months)."""
    r = err_df.loc[err_df["target_month"] == target_month, "err"].to_numpy()
    return r if len(r) >= MIN_RESID else err_df["err"].to_numpy()


# ---- 1) honest out-of-sample errors: train on <=2021, look at 2022-2023 ----
old_model = fit(df[df["year"] <= 2021])
test = df[df["year"] > 2021].copy()
test["err"] = test[TARGET] - old_model.predict(test[FEATURES])
print(f"Out-of-sample errors from {len(test)} district-months (2022-2023): "
      f"mean {test['err'].mean():+.3f}, std {test['err'].std():.3f}")

# ---- 2) sanity check: ranges built from 2022 errors, tested on 2023 outcomes ----
e22, t23 = test[test["year"] == 2022], test[test["year"] == 2023]
hits = []
for tm, g in t23.groupby("target_month"):
    lo, hi = np.quantile(month_errors(e22, tm), [0.10, 0.90])
    p = old_model.predict(g[FEATURES])
    hits.append((g[TARGET].to_numpy() >= p + lo) & (g[TARGET].to_numpy() <= p + hi))
print(f"Check: the 80% range covered {np.concatenate(hits).mean() * 100:.0f}% of 2023 outcomes (target about 80%)")

# ---- 3) final model on all labelled data, forecast the month after the last observation ----
model = fit(df)
latest = pd.read_csv("data/ml_latest_features.csv")
last_idx = (latest["year"] * 12 + latest["month"]).max()
latest = latest[(latest["year"] * 12 + latest["month"]) == last_idx].copy()   # most recent month only
latest = make_features(latest)
last_year, last_month = int(latest["year"].iloc[0]), int(latest["month"].iloc[0])
f_month = last_month % 12 + 1
f_year = last_year + (1 if last_month == 12 else 0)

errs = month_errors(test, f_month)
q10, q90 = np.quantile(errs, [0.10, 0.90])
pred = model.predict(latest[FEATURES])

out = latest[["district_id", "state", "district"]].copy()
out["last_obs_year"], out["last_obs_month"] = last_year, last_month
out["forecast_year"], out["forecast_month"] = f_year, f_month
out["forecast_cdi2"] = pred
out["range_low_80"], out["range_high_80"] = pred + q10, pred + q90
out["prob_drought"] = [(p + errs <= DROUGHT).mean() for p in pred]
out["forecast_category"] = np.select(
    [pred <= -2.0, pred <= -1.5, pred <= -1.0, pred < 1.0],
    ["Extreme drought", "Severe drought", "Moderate drought", "Near normal"], default="Wet")
out = out.sort_values("prob_drought", ascending=False).reset_index(drop=True)
out.to_csv("data/forecast_next_month.csv", index=False)

print(f"\nForecast for {f_year}-{f_month:02d} (from data up to {last_year}-{last_month:02d}) for {len(out)} districts")
print(out["forecast_category"].value_counts().to_string())
print("\nTop 10 districts by chance of drought:")
print(out.head(10)[["state", "district", "forecast_cdi2", "range_low_80", "range_high_80", "prob_drought"]]
      .round(2).to_string(index=False))
print("\nSaved data/forecast_next_month.csv")