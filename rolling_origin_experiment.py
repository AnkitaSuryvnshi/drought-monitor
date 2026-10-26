import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from xgboost import XGBRegressor
from ml_features import FEATURES, CDI_LAGS, make_features

HORIZONS = [1, 2, 3, 4, 5, 6]
XGB_HORIZONS = [1, 3, 6]
TEST_YEARS = list(range(2012, 2024))
VARS = ["temp_c", "pet_mm", "soil_moist_top", "soil_moist_deep"]

a = pd.read_csv("data/ml_ready_dataset.csv")
b = pd.read_csv("data/ml_latest_features.csv")
df = pd.concat([a, b], ignore_index=True).drop_duplicates(["district_id", "year", "month"])
df = make_features(df).dropna(subset=CDI_LAGS).reset_index(drop=True)
df["t"] = df["year"] * 12 + df["month"]
df["season"] = np.where(df["month"].between(6, 9), "monsoon", "other")

enso = pd.read_csv("data/enso_monthly.csv")[["year", "month", "ONI"]].sort_values(["year", "month"])
for k in (1, 2, 3):
    enso[f"ONI_lag{k}"] = enso["ONI"].shift(k)
enso["ONI_trend3"] = enso["ONI"] - enso["ONI_lag3"]
df = df.merge(enso, on=["year", "month"], how="left")
ONI_COLS = ["ONI", "ONI_lag1", "ONI_lag2", "ONI_lag3", "ONI_trend3"]
df[ONI_COLS] = df[ONI_COLS].fillna(0)
df["phase"] = pd.cut(df["ONI"], [-9, -0.5, 0.5, 9], labels=["La Nina", "Neutral", "El Nino"]).astype(str)
df["ONI_x_sin"], df["ONI_x_cos"] = df["ONI"] * df["month_sin"], df["ONI"] * df["month_cos"]

clim = pd.read_csv("data/climate_era5_monthly.csv")[["district_id", "year", "month"] + VARS]
df = df.merge(clim, on=["district_id", "year", "month"], how="left")

ENSO_F = ONI_COLS + ["ONI_x_slope", "ONI_x_sin", "ONI_x_cos", "enso_slope"]
ERA5_F = [v + "_z" for v in VARS]
SETS = {"base": FEATURES, "base+ENSO": FEATURES + ENSO_F, "base+ENSO+ERA5": FEATURES + ENSO_F + ERA5_F}
truth = df.set_index(["district_id", "t"])["CDI2"]


def fold_features(train_end_year):
    d = df.copy()
    past = d[d["year"] <= train_end_year]
    for v in VARS:
        st = past.groupby(["district_id", "month"])[v].agg(["mean", "std"])
        j = d[["district_id", "month"]].join(st, on=["district_id", "month"])
        d[v + "_z"] = ((d[v] - j["mean"]) / j["std"].replace(0, np.nan)).fillna(0).clip(-4, 4)
    g = past.assign(x=past["ONI"], y=past["CDI2"]).groupby(["district_id", "season"])
    xc = past["ONI"] - g["ONI"].transform("mean")
    yc = past["CDI2"] - g["CDI2"].transform("mean")
    sl = (xc * yc).groupby([past["district_id"], past["season"]]).sum() / \
         (xc ** 2).groupby([past["district_id"], past["season"]]).sum().clip(lower=1e-9)
    sl = sl.rename("enso_slope").reset_index()
    d = d.merge(sl, on=["district_id", "season"], how="left")
    d["enso_slope"] = d["enso_slope"].fillna(0)
    d["ONI_x_slope"] = d["ONI"] * d["enso_slope"]
    return d


recs = []
for Y in TEST_YEARS:
    d = fold_features(Y - 1)
    for h in HORIZONS:
        key = pd.MultiIndex.from_arrays([d["district_id"], d["t"] + h])
        dd = d.assign(y=truth.reindex(key).to_numpy()).dropna(subset=["y"])
        tr = dd[dd["t"] + h <= Y * 12]
        te = dd[dd["year"] == Y]
        if len(tr) < 5000 or len(te) == 0:
            continue
        for sname, feats in SETS.items():
            models = {"ridge": Ridge(alpha=1.0)}
            if h in XGB_HORIZONS:
                models["xgb"] = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05,
                                             subsample=0.8, colsample_bytree=0.8, n_jobs=-1)
            for mname, m in models.items():
                m.fit(tr[feats], tr["y"])
                recs.append(pd.DataFrame({"test_year": Y, "horizon": h, "set": sname, "model": mname,
                                          "y": te["y"].to_numpy(), "pred": m.predict(te[feats]),
                                          "phase": te["phase"].to_numpy()}))
    print(f"fold {Y} done", flush=True)

r = pd.concat(recs, ignore_index=True)
r["se"] = (r["y"] - r["pred"]) ** 2
zero = r.drop_duplicates(["test_year", "horizon", "y"]).groupby("horizon")["y"].apply(lambda s: np.sqrt((s ** 2).mean()))

res = r.groupby(["horizon", "model", "set"])["se"].mean().pow(0.5).rename("rmse").reset_index()
res["skill_vs_zero_pct"] = 100 * (1 - res["rmse"] / res["horizon"].map(zero))
res.to_csv("data/rolling_origin_results.csv", index=False)

pd.set_option("display.width", 200)
print(f"\nPooled test RMSE over {TEST_YEARS[0]}-{TEST_YEARS[-1]} (lower is better)\n")
print(res.pivot_table(index=["model", "horizon"], columns="set", values="rmse").round(3)[list(SETS)].to_string())

yr = r[r["model"] == "ridge"].groupby(["horizon", "set", "test_year"])["se"].mean().unstack("set")
print("\nIn how many of the test years does adding ENSO beat the base model? (ridge)")
for h in HORIZONS:
    t = yr.loc[h]
    print(f"  {h}-month: base+ENSO better in {(t['base+ENSO'] < t['base']).sum()}/{len(t)} years | "
          f"base+ENSO+ERA5 better in {(t['base+ENSO+ERA5'] < t['base']).sum()}/{len(t)} years")

ph = (r[(r["model"] == "ridge") & (r["horizon"].isin([3, 6]))]
      .groupby(["horizon", "phase", "set"])["se"].mean().pow(0.5).unstack("set")[list(SETS)])
ph["n"] = r[(r["model"] == "ridge") & (r["set"] == "base") & (r["horizon"].isin([3, 6]))].groupby(["horizon", "phase"]).size()
print("\nRMSE by ENSO phase when the forecast is issued (ridge):")
print(ph.round(3).to_string())
print("\nSaved data/rolling_origin_results.csv")
