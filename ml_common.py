"""Shared data preparation for the LSTM and the GNN (numpy / pandas only).

Builds a panel  X[time, district, feature]  from composite_drought_index.csv and cuts it
into windows. Split matches train_baseline_models.py: split on the year of the LAST input
month, target = CDI2 of the NEXT month.
    train: <= 2020   validation (early stopping): 2021   test: 2022-2023
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd

FEATURES = ["CDI2", "SPI", "VCI_scaled", "GWSI", "GWSI_known", "month_sin", "month_cos"]
WINDOW = 6
TRAIN_END_YEAR, VAL_YEAR = 2020, 2021


@dataclass
class Panel:
    ids: list          # district_id for each node, sorted
    times: np.ndarray  # t = year*12 + month, complete monthly axis
    X: np.ndarray      # (T, N, F) inputs, missing values -> 0 ("normal")
    Y: np.ndarray      # (T, N) CDI2, NaN where unknown (never used as a target)


def load_panel(path="data/composite_drought_index.csv") -> Panel:
    df = pd.read_csv(path)
    df["t"] = df["year"] * 12 + df["month"]
    ids = sorted(df["district_id"].unique())
    times = np.arange(df["t"].min(), df["t"].max() + 1)
    ii = pd.Categorical(df["district_id"], categories=ids).codes
    tt = (df["t"] - times[0]).to_numpy()
    T, N, F = len(times), len(ids), len(FEATURES)

    Y = np.full((T, N), np.nan, dtype=np.float32)
    Y[tt, ii] = df["CDI2"].to_numpy()

    df["GWSI_known"] = df["GWSI"].notna().astype(float)
    for c in ["CDI2", "SPI", "VCI_scaled", "GWSI"]:
        df[c] = df[c].fillna(0.0)

    X = np.zeros((T, N, F), dtype=np.float32)
    for k, c in enumerate(FEATURES[:5]):
        X[tt, ii, k] = df[c].to_numpy()
    month = ((times - 1) % 12) + 1
    X[:, :, 5] = np.sin(2 * np.pi * month / 12)[:, None]
    X[:, :, 6] = np.cos(2 * np.pi * month / 12)[:, None]
    return Panel(ids, times, X, Y)


def build_windows(p: Panel, window: int = WINDOW):
    """Xw (S,N,W,F): the last `window` months ending at t_end; Y (S,N): CDI2 at t_end+1."""
    T = len(p.times)
    t_ends = np.arange(window - 1, T - 1)
    Xw = np.stack([p.X[t - window + 1: t + 1] for t in t_ends])   # (S, W, N, F)
    Xw = Xw.transpose(0, 2, 1, 3).astype(np.float32)               # (S, N, W, F)
    return Xw, p.Y[t_ends + 1], t_ends


def split_masks(p: Panel, t_ends: np.ndarray) -> dict:
    year = (p.times[t_ends] - 1) // 12
    return {"train": year <= TRAIN_END_YEAR, "val": year == VAL_YEAR, "test": year > VAL_YEAR}


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    e = y_pred[ok] - y_true[ok]
    ss_res, ss_tot = (e ** 2).sum(), ((y_true[ok] - y_true[ok].mean()) ** 2).sum()
    return {"RMSE": float(np.sqrt((e ** 2).mean())), "MAE": float(np.abs(e).mean()),
            "R2": float(1 - ss_res / ss_tot), "n": int(ok.sum())}


def predictions_frame(p: Panel, t_end_sel: np.ndarray, pred: np.ndarray, col: str) -> pd.DataFrame:
    """pred (S_sel, N) -> long table keyed like model_predictions.csv (district_id, year, month
    of the LAST INPUT month; the prediction is for the following month)."""
    t = p.times[t_end_sel]
    return pd.DataFrame({
        "district_id": np.tile(np.array(p.ids), len(t)),
        "year": np.repeat((t - 1) // 12, len(p.ids)),
        "month": np.repeat(((t - 1) % 12) + 1, len(p.ids)),
        col: np.asarray(pred).reshape(-1),
    })
