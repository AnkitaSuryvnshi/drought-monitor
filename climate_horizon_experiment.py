import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from ml_features import FEATURES, CDI_LAGS, make_features

HORIZONS = [1, 2, 3, 4, 5, 6]
SPLIT = 2021
DROUGHT = -1.0

a = pd.read_csv("data/ml_ready_dataset.csv")
b = pd.read_csv("data/ml_latest_features.csv")
df = pd.concat([a, b], ignore_index=True).drop_duplicates(["district_id", "year", "month"])
df = make_features(df).dropna(subset=CDI_LAGS).copy()
df["t"] = df["year"] * 12 + df["month"]

enso = pd.read_csv("data/enso_monthly.csv")[["year", "month", "ONI"]].sort_values(["year", "month"])
for k in (1, 2, 3):
    enso[f"ONI_lag{k}"] = enso["ONI"].shift(k)
enso["ONI_trend3"] = enso["ONI"] - enso["ONI_lag3"]
df = df.merge(enso, on=["year", "month"], how="left")

clim = pd.read_csv("data/climate_era5_monthly.csv")[["district_id", "year", "month", "temp_c", "pet_mm",
                                                       "soil_moist_top", "soil_moist_deep"]]
df = df.merge(clim, on=["district_id", "year", "month"], how="left")
for c in ["temp_c", "pet_mm", "soil_moist_top", "soil_moist_deep"]:
    tr = df[df["year"] <= SPLIT].groupby(["district_id", "month"])[c].agg(["mean", "std"])
    j = df[["district_id", "month"]].join(tr, on=["district_id", "month"])
    df[c + "_z"] = ((df[c] - j["mean"]) / j["std"].replace(0, np.nan)).fillna(0).clip(-4, 4)
    df[c + "_z_lag1"] = df.groupby("district_id")[c + "_z"].shift(1).fillna(0)

df["season"] = np.where(df["month"].between(6, 9), "monsoon", "other")
tr = df[(df["year"] <= SPLIT) & df["ONI"].notna()]
def slope(g):
    x = g["ONI"] - g["ONI"].mean()
    return float((x * (g["CDI2"] - g["CDI2"].mean())).sum() / max((x ** 2).sum(), 1e-9))
tele = tr.groupby(["district_id", "season"]).apply(slope).rename("enso_slope").reset_index()
df = df.merge(tele, on=["district_id", "season"], how="left")
df["enso_slope"] = df["enso_slope"].fillna(0)
df["ONI_x_slope"] = df["ONI"].fillna(0) * df["enso_slope"]
df["ONI_x_sin"], df["ONI_x_cos"] = df["ONI"].fillna(0) * df["month_sin"], df["ONI"].fillna(0) * df["month_cos"]
df[["ONI", "ONI_lag1", "ONI_lag2", "ONI_lag3", "ONI_trend3"]] = df[["ONI", "ONI_lag1", "ONI_lag2", "ONI_lag3", "ONI_trend3"]].fillna(0)

ENSO_F = ["ONI", "ONI_lag1", "ONI_lag2", "ONI_lag3", "ONI_trend3", "ONI_x_slope", "ONI_x_sin", "ONI_x_cos", "enso_slope"]
CLIM_F = [c + s for c in ["temp_c", "pet_mm", "soil_moist_top", "soil_moist_deep"] for s in ("_z", "_z_lag1")]
SETS = {"base": FEATURES, "base+climate": FEATURES + ENSO_F + CLIM_F}

truth = df.set_index(["district_id", "t"])["CDI2"]
last_t = df["t"].max()
rmse = lambda e: float(np.sqrt(np.mean(np.square(e))))

rows, outs = [], []
for h in HORIZONS:
    key = pd.MultiIndex.from_arrays([df["district_id"], df["t"] + h])
    d = df.assign(y=truth.reindex(key).to_numpy())
    lab = d.dropna(subset=["y"])
    tr_, te = lab[lab["year"] <= SPLIT], lab[lab["year"] > SPLIT]
    y = te["y"].to_numpy()
    row = {"horizon": h, "zero": rmse(y), "persistence": rmse(y - te["CDI2"].to_numpy())}
    best = None
    for name, feats in SETS.items():
        for mname, mk in [("ridge", lambda: Ridge(alpha=1.0)),
                          ("xgb", lambda: XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05,
                                                       subsample=0.8, colsample_bytree=0.8, n_jobs=-1))]:
            m = mk().fit(tr_[feats], tr_["y"])
            e = y - m.predict(te[feats])
            row[f"{mname}_{name}"] = rmse(e)
            if name == "base+climate" and (best is None or rmse(e) < best[0]):
                best = (rmse(e), mname, feats, e, te)
    row["best_climate_model"] = best[1]
    row["gain_vs_zero_pct"] = 100 * (1 - best[0] / row["zero"])
    row["gain_from_climate_pct"] = 100 * (1 - best[0] / min(row["ridge_base"], row["xgb_base"]))
    rows.append(row)
    _, mname, feats, e, te = best
    full = (Ridge(alpha=1.0) if mname == "ridge" else
            XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                         colsample_bytree=0.8, n_jobs=-1)).fit(lab[feats], lab["y"])
    cur = d[d["t"] == last_t]
    p = full.predict(cur[feats])
    q10, q90 = np.quantile(e, [0.1, 0.9])
    tt = last_t + h
    outs.append(pd.DataFrame({
        "district_id": cur["district_id"].to_numpy(), "state": cur["state"].to_numpy(),
        "district": cur["district"].to_numpy(), "horizon_months": h,
        "forecast_year": (tt - 1) // 12, "forecast_month": (tt - 1) % 12 + 1,
        "forecast_cdi2": p, "range_low_80": p + q10, "range_high_80": p + q90,
        "prob_drought": [(pi + e <= DROUGHT).mean() for pi in p]}))

res = pd.DataFrame(rows)
res.to_csv("data/climate_experiment.csv", index=False)
out = pd.concat(outs, ignore_index=True)
out["forecast_category"] = np.select([out.forecast_cdi2 <= -2, out.forecast_cdi2 <= -1.5,
                                      out.forecast_cdi2 <= -1, out.forecast_cdi2 < 1],
                                     ["Extreme drought", "Severe drought", "Moderate drought", "Near normal"], default="Wet")
out.to_csv("data/climate_forecast_multi_horizon.csv", index=False)

pd.set_option("display.width", 200)
print("Test RMSE by horizon (lower = better).  base = rainfall/NDVI/groundwater only,  base+climate = + ENSO + ERA5\n")
print(res.round(3).to_string(index=False))
print("\ngain_from_climate_pct > 0 means ENSO/ERA5 drivers made the forecast more accurate.")
print("Saved data/climate_experiment.csv and data/climate_forecast_multi_horizon.csv")