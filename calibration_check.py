import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from ml_features import FEATURES, TARGET, CDI_LAGS, make_features

DROUGHT = -1.0
FIRST_FOLD, FIRST_EVAL = 2008, 2013

df = make_features(pd.read_csv("data/ml_ready_dataset.csv")).dropna(subset=CDI_LAGS + [TARGET]).copy()
folds = {}
for Y in range(FIRST_FOLD, int(df["year"].max()) + 1):
    tr, te = df[df["year"] < Y], df[df["year"] == Y]
    if len(te) == 0:
        continue
    m = Ridge(alpha=1.0).fit(tr[FEATURES], tr[TARGET])
    p = m.predict(te[FEATURES])
    folds[Y] = pd.DataFrame({"pred": p, "y": te[TARGET].to_numpy(), "cur": te["CDI2"].to_numpy()})

rows = []
for Y in sorted(folds):
    if Y < FIRST_EVAL:
        continue
    past = np.sort(np.concatenate([(folds[k]["y"] - folds[k]["pred"]).to_numpy() for k in folds if k < Y]))
    f = folds[Y]
    q10, q90 = np.quantile(past, [0.1, 0.9])
    cover = ((f["y"] >= f["pred"] + q10) & (f["y"] <= f["pred"] + q90)).to_numpy()
    prob = np.searchsorted(past, DROUGHT - f["pred"].to_numpy(), side="right") / len(past)
    base = np.mean(np.concatenate([(folds[k]["y"] <= DROUGHT).to_numpy() for k in folds if k < Y]))
    rows.append(pd.DataFrame({"year": Y, "cover": cover, "prob": prob, "event": (f["y"] <= DROUGHT).to_numpy(),
                              "base": base}))
r = pd.concat(rows, ignore_index=True)

print(f"Walk-forward evaluation, {r['year'].min()}-{r['year'].max()}, {len(r)} district-months\n")
print(f"80% range coverage overall: {r['cover'].mean() * 100:.0f}%   (target 80%)")
print("by year:", "  ".join(f"{y}: {g['cover'].mean() * 100:.0f}%" for y, g in r.groupby("year")))

brier = np.mean((r["prob"] - r["event"]) ** 2)
brier_clim = np.mean((r["base"] - r["event"]) ** 2)
print(f"\nDrought event (CDI2 <= {DROUGHT}) happens in {r['event'].mean() * 100:.1f}% of district-months")
print(f"Brier score: model {brier:.4f} vs always-predict-the-base-rate {brier_clim:.4f}  "
      f"-> skill {100 * (1 - brier / brier_clim):+.1f}%  (positive = better than base rate)")
print(f"ROC-AUC (can it rank risky districts above safe ones?): {roc_auc_score(r['event'], r['prob']):.3f}  (0.5 = no skill)")

bins = [0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0001]
r["bin"] = pd.cut(r["prob"], bins, right=False)
rel = r.groupby("bin", observed=True).agg(forecast_prob=("prob", "mean"), observed_freq=("event", "mean"), n=("event", "size"))
print("\nReliability: when the model says X%, how often does drought really happen?")
print((rel[["forecast_prob", "observed_freq"]] * 100).round(1).join(rel["n"]).to_string())
rel.to_csv("data/calibration_reliability.csv")