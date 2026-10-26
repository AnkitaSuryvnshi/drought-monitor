import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from ml_features import FEATURES, CDI_LAGS, make_features

HORIZONS = [1, 2, 3, 4, 5, 6]
DROUGHT = -1.0
SPLIT_YEAR = 2021

a = pd.read_csv("data/ml_ready_dataset.csv")
b = pd.read_csv("data/ml_latest_features.csv")
df = pd.concat([a, b], ignore_index=True).drop_duplicates(["district_id", "year", "month"])
df["t"] = df["year"] * 12 + df["month"]
df = make_features(df).dropna(subset=CDI_LAGS).copy()

truth = df.set_index(["district_id", "t"])["CDI2"]
last_t = df["t"].max()

rows, preds = [], []
for h in HORIZONS:
    key = pd.MultiIndex.from_arrays([df["district_id"], df["t"] + h])
    d = df.assign(y=truth.reindex(key).to_numpy())
    lab = d.dropna(subset=["y"])
    tr, te = lab[lab["year"] <= SPLIT_YEAR], lab[lab["year"] > SPLIT_YEAR]
    model = Ridge(alpha=1.0).fit(tr[FEATURES], tr["y"])
    p = model.predict(te[FEATURES])
    y = te["y"].to_numpy()
    err = y - p
    rmse = lambda e: float(np.sqrt(np.mean(e ** 2)))
    r2 = 1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)
    rows.append({"horizon_months": h, "n_test": len(te), "ridge_rmse": rmse(err), "ridge_r2": r2,
                 "zero_rmse": rmse(y), "persistence_rmse": rmse(y - te["CDI2"].to_numpy()),
                 "vs_zero_pct": 100 * (1 - rmse(err) / rmse(y))})

    final = Ridge(alpha=1.0).fit(lab[FEATURES], lab["y"])
    cur = d[d["t"] == last_t]
    pr = final.predict(cur[FEATURES])
    te_month = ((cur["month"].to_numpy() - 1 + h) % 12) + 1
    te_err = pd.DataFrame({"m": ((te["month"].to_numpy() - 1 + h) % 12) + 1, "e": err})
    for i, (idx, r) in enumerate(cur.iterrows()):
        e = te_err.loc[te_err["m"] == te_month[i], "e"].to_numpy()
        if len(e) < 300:
            e = err
        q10, q90 = np.quantile(e, [0.1, 0.9])
        tt = last_t + h
        preds.append({"district_id": r["district_id"], "state": r["state"], "district": r["district"],
                      "horizon_months": h, "forecast_year": (tt - 1) // 12, "forecast_month": (tt - 1) % 12 + 1,
                      "forecast_cdi2": pr[i], "range_low_80": pr[i] + q10, "range_high_80": pr[i] + q90,
                      "prob_drought": float((pr[i] + e <= DROUGHT).mean())})

skill = pd.DataFrame(rows)
skill.to_csv("data/horizon_skill.csv", index=False)
out = pd.DataFrame(preds)
out["forecast_category"] = np.select(
    [out["forecast_cdi2"] <= -2, out["forecast_cdi2"] <= -1.5, out["forecast_cdi2"] <= -1, out["forecast_cdi2"] < 1],
    ["Extreme drought", "Severe drought", "Moderate drought", "Near normal"], default="Wet")
out.to_csv("data/forecast_multi_horizon.csv", index=False)

print("Skill by horizon (test 2022 onwards; 'vs_zero_pct' > 0 means beats guessing normal):\n")
print(skill.round(3).to_string(index=False))
print("\nDistricts per category by horizon:")
print(pd.crosstab(out["horizon_months"], out["forecast_category"]).to_string())
print("\nSaved data/horizon_skill.csv and data/forecast_multi_horizon.csv")