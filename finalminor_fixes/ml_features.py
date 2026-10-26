"""Feature definitions shared by train_baseline_models.py and forecast_next_month.py.

Row for month t predicts CDI2 of month t+1. Inputs: the CURRENT month (t) values plus the
previous 3 months. (The first version left the current month out, which made every model
a 2-month-ahead forecast compared against a 1-month persistence baseline - unfair.)
"""
import pandas as pd

TARGET = "CDI2_target"
CURRENT = ["CDI2", "SPI", "VCI_scaled", "GWSI"]
CDI_LAGS = [f"CDI2_lag{k}" for k in (1, 2, 3)]
SV_LAGS = [f"{p}_lag{k}" for p in ("SPI", "VCI") for k in (1, 2, 3)]
GW_LAGS = [f"GWSI_lag{k}" for k in (1, 2, 3)]
FEATURES = CURRENT + CDI_LAGS + SV_LAGS + GW_LAGS + ["GWSI_known", "month_sin", "month_cos"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Missing standardized values -> 0 ('normal'); GWSI_known says if groundwater was real."""
    out = df.copy()
    out["GWSI_known"] = out["GWSI"].notna().astype(int)      # before filling!
    fill = ["CDI2", "SPI", "VCI_scaled", "GWSI"] + SV_LAGS + GW_LAGS
    out[fill] = out[fill].fillna(0.0)
    return out
