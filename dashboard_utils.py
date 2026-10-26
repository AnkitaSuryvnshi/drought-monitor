"""Data logic for the dashboard (pandas / numpy only, no Streamlit), so it can be tested on its own."""
from pathlib import Path
import numpy as np
import pandas as pd

DROUGHT = -1.0            # index <= -1.0 means moderate drought or worse
CATEGORY_ORDER = ["Extreme drought", "Severe drought", "Moderate drought", "Near normal", "Wet", "No data"]
COLORS = {"Extreme drought": "#7f0000", "Severe drought": "#d7301f", "Moderate drought": "#fc8d59",
          "Near normal": "#ffffbf", "Wet": "#4575b4", "No data": "#bdbdbd"}
MODEL_NAMES = {"persistence": "Persistence", "ridge_pred": "Ridge", "rf_pred": "Random Forest",
               "xgb_pred": "XGBoost", "pred_lstm": "LSTM", "pred_gnn": "GNN",
               "pred_gnn_nograph": "GNN (no neighbours)", "CDI2_target": "Actual"}
BASELINES = ["Zero (climatology)", "Persistence"]


def classify(values):
    """Index value -> drought category (same bins as the rest of the project)."""
    v = np.asarray(values, dtype=float)
    out = np.select([v <= -2.0, v <= -1.5, v <= -1.0, v < 1.0],
                    ["Extreme drought", "Severe drought", "Moderate drought", "Near normal"],
                    default="Wet").astype(object)
    out[np.isnan(v)] = "No data"
    return out


def load_composite(path):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    return df


def national_summary(snap, index):
    valid = snap[index].notna()
    n = int(valid.sum())
    in_d = int((snap[index] <= DROUGHT).sum())
    return {"n_districts": int(len(snap)), "n_valid": n, "no_data": int((~valid).sum()),
            "in_drought": in_d, "pct_drought": (in_d / n * 100) if n else float("nan"),
            "severe_or_worse": int((snap[index] <= -1.5).sum()),
            "mean_index": float(snap[index].mean()) if n else float("nan")}


def state_table(snap, index):
    d = snap.dropna(subset=[index]).copy()
    d["in_drought"] = d[index] <= DROUGHT
    t = d.groupby("state", as_index=False).agg(districts=(index, "size"), in_drought=("in_drought", "sum"),
                                               mean_index=(index, "mean"))
    t["pct_in_drought"] = t["in_drought"] / t["districts"] * 100
    return t.sort_values(["pct_in_drought", "mean_index"], ascending=[False, True]).reset_index(drop=True)


def national_trend(df, index):
    d = df.dropna(subset=[index]).copy()
    d["in_drought"] = d[index] <= DROUGHT
    t = d.groupby("date", as_index=False).agg(pct_drought=("in_drought", "mean"), mean_index=(index, "mean"),
                                              districts=(index, "size"))
    t["pct_drought"] *= 100
    return t


def drought_frequency(df, index):
    """Per district: share of months in drought over the whole record."""
    d = df.dropna(subset=[index]).copy()
    d["in_drought"] = d[index] <= DROUGHT
    g = d.groupby(["district_id", "state", "district"], as_index=False).agg(months=(index, "size"),
                                                                           drought_months=("in_drought", "sum"))
    g["pct_months_in_drought"] = g["drought_months"] / g["months"] * 100
    return g


def longest_spell(series, index):
    """Longest run of consecutive drought months -> (length, start, end). A missing month ends a run."""
    s = series.sort_values("date")
    flag = ((s[index] <= DROUGHT) & s[index].notna()).to_numpy()
    if not flag.any():
        return 0, None, None
    run_id = np.cumsum(np.r_[True, flag[1:] != flag[:-1]])
    best = (0, None, None)
    for rid in np.unique(run_id[flag]):
        g = s[(run_id == rid) & flag]
        if len(g) > best[0]:
            best = (len(g), g["date"].iloc[0], g["date"].iloc[-1])
    return best


def spell_stats(df, index):
    rows = []
    for did, g in df.groupby("district_id"):
        n, start, end = longest_spell(g, index)
        rows.append({"district_id": did, "longest_spell_months": n,
                     "spell_period": "-" if n == 0 else f"{start:%b %Y} to {end:%b %Y}"})
    return pd.DataFrame(rows)


def calendar_matrix(series, index):
    return series.pivot_table(index="year", columns="month", values=index, aggfunc="mean").reindex(columns=range(1, 13))


def state_average(df, state, index):
    return df[df["state"] == state].groupby("date", as_index=False)[index].mean()


def percentile_drier_than(freq, district_id):
    """Share of districts (%) that had drought in fewer months than this one."""
    v = freq.loc[freq["district_id"] == district_id, "pct_months_in_drought"]
    if v.empty:
        return float("nan")
    return float((freq["pct_months_in_drought"] < v.iloc[0]).mean() * 100)


def coverage_by_year(df, column="GWSI"):
    c = df.groupby("year")[column].apply(lambda s: s.notna().mean() * 100).reset_index()
    c.columns = ["year", "pct_rows_with_data"]
    return c


def load_predictions(data_dir):
    """model_predictions.csv + LSTM / GNN predictions, dated at the month being PREDICTED."""
    data_dir = Path(data_dir)
    p = data_dir / "model_predictions.csv"
    if not p.exists() or "district_id" not in pd.read_csv(p, nrows=1).columns:
        return None
    df = pd.read_csv(p)
    keys = ["district_id", "year", "month"]
    for fname, col in [("lstm_predictions.csv", "pred_lstm"), ("gnn_predictions.csv", "pred_gnn"),
                       ("gnn_nograph_predictions.csv", "pred_gnn_nograph")]:
        fp = data_dir / fname
        if fp.exists():
            extra = pd.read_csv(fp)
            if col in extra.columns:
                df = df.merge(extra[keys + [col]], on=keys, how="left")
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1)) + pd.DateOffset(months=1)
    return df.rename(columns={k: v for k, v in MODEL_NAMES.items() if k in df.columns})


def model_columns(pred):
    return [c for c in ["Persistence", "Ridge", "Random Forest", "XGBoost", "LSTM", "GNN", "GNN (no neighbours)"]
            if c in pred.columns]


def error_by_month(pred, model):
    d = pred.dropna(subset=["Actual", model]).copy()
    d["sq"] = (d["Actual"] - d[model]) ** 2
    out = d.groupby(d["date"].dt.month)["sq"].mean().pow(0.5).rename("RMSE").reset_index()
    out.columns = ["month", "RMSE"]
    return out


def error_by_state(pred, model):
    d = pred.dropna(subset=["Actual", model]).copy()
    d["sq"] = (d["Actual"] - d[model]) ** 2
    out = d.groupby("state")["sq"].mean().pow(0.5).rename("RMSE").reset_index()
    return out.sort_values("RMSE", ascending=False).reset_index(drop=True)