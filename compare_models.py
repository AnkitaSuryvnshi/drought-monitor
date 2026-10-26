"""Model comparison table (baselines + LSTM + GNN) on the SAME test rows.
Run after train_baseline_models.py and the LSTM/GNN scripts:  python compare_models.py"""
import os
import numpy as np
import pandas as pd
from ml_common import metrics

KEYS = ["district_id", "year", "month"]
df = pd.read_csv("data/model_predictions.csv")
df["zero"] = 0.0
models = {"Zero (climatology)": "zero", "Persistence": "persistence"}
if "ridge_pred" in df.columns:
    models["Ridge (linear)"] = "ridge_pred"
models.update({"Random Forest": "rf_pred", "XGBoost": "xgb_pred"})

for name, path, col in [("LSTM", "data/lstm_predictions.csv", "pred_lstm"),
                        ("GNN (no neighbours)", "data/gnn_nograph_predictions.csv", "pred_gnn_nograph"),
                        ("GNN (district graph)", "data/gnn_predictions.csv", "pred_gnn")]:
    if os.path.exists(path):
        df = df.merge(pd.read_csv(path)[KEYS + [col]], on=KEYS, how="inner")
        models[name] = col
    else:
        print(f"(skipping {name}: {path} not found)")

y = df["CDI2_target"]
rows = [{"Model": n, **metrics(y, df[c])} for n, c in models.items()]
table = pd.DataFrame(rows)
base = table.loc[table["Model"] == "Persistence", "RMSE"].iloc[0]
table["RMSE vs persistence (%)"] = ((table["RMSE"] / base - 1) * 100).round(1)
table = table.sort_values("RMSE").round(4)

print(f"Test rows compared: {len(df)} | districts: {df['district_id'].nunique()} | years: {sorted(df['year'].unique())}")
print(table.to_string(index=False))
table.to_csv("data/model_comparison.csv", index=False)
print("\nSaved data/model_comparison.csv")
