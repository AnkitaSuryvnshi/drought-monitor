"""Step 21: are the differences between models REAL or just noise?
Block bootstrap over test months (errors of neighbouring districts are correlated, so months - not rows -
are the independent units). Run after compare_models.py:   python significance_test.py"""
import numpy as np
import pandas as pd

KEYS = ["district_id", "year", "month"]
df = pd.read_csv("data/model_predictions.csv")
cols = {"Ridge": "ridge_pred", "Random Forest": "rf_pred", "XGBoost": "xgb_pred", "Persistence": "persistence"}
for name, path, col in [("LSTM", "data/lstm_predictions.csv", "pred_lstm"),
                        ("GNN (no neighbours)", "data/gnn_nograph_predictions.csv", "pred_gnn_nograph"),
                        ("GNN (district graph)", "data/gnn_predictions.csv", "pred_gnn")]:
    df = df.merge(pd.read_csv(path)[KEYS + [col]], on=KEYS, how="inner")
    cols[name] = col

y = df["CDI2_target"]
se = pd.DataFrame({n: (y - df[c]) ** 2 for n, c in cols.items()})
se["t"] = df["year"] * 12 + df["month"]
monthly = se.groupby("t").mean()                    # mean squared error per month (one number per month)
T = len(monthly)
rng = np.random.default_rng(0)
B, BLOCK = 5000, 3                                  # 3-month blocks keep month-to-month correlation


def boot_idx():
    starts = rng.integers(0, T - BLOCK + 1, size=int(np.ceil(T / BLOCK)))
    return np.concatenate([np.arange(s, s + BLOCK) for s in starts])[:T]


idx = [boot_idx() for _ in range(B)]
pairs = [("GNN (district graph)", "Ridge"), ("GNN (district graph)", "GNN (no neighbours)"),
         ("GNN (district graph)", "LSTM"), ("LSTM", "Ridge"), ("GNN (no neighbours)", "Ridge"),
         ("XGBoost", "Ridge"), ("Ridge", "Persistence")]
print(f"{len(df)} test rows, {T} test months. Negative = first model is better (lower squared error).\n")
out = []
print(f"{'A  vs  B':52s} {'A better in':>12s} {'RMSE change':>12s}   95% interval        verdict")
for a, b in pairs:
    d = (monthly[a] - monthly[b]).to_numpy()
    ma, mb = monthly[a].to_numpy(), monthly[b].to_numpy()
    ch = np.array([np.sqrt(ma[i].mean()) / np.sqrt(mb[i].mean()) - 1 for i in idx]) * 100
    lo, hi = np.percentile(ch, [2.5, 97.5])
    point = (np.sqrt(ma.mean()) / np.sqrt(mb.mean()) - 1) * 100
    verdict = "A better (significant)" if hi < 0 else ("B better (significant)" if lo > 0 else "no clear difference")
    out.append({"First model (A)": a, "Second model (B)": b, "A better in (% of months)": round((d < 0).mean() * 100),
                "RMSE change (%)": round(point, 1), "95% low (%)": round(lo, 1), "95% high (%)": round(hi, 1),
                "Verdict": verdict})
    print(f"{a + '  vs  ' + b:52s} {(d < 0).mean() * 100:10.0f}% {point:+10.1f}%   [{lo:+.1f}%, {hi:+.1f}%]   {verdict}")

pd.DataFrame(out).to_csv("data/significance_results.csv", index=False)
print("\nSaved data/significance_results.csv")