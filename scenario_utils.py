"""What-if logic for the dashboard (pandas / numpy / scipy only, no Streamlit).

Question answered: "If the next 3 months bring X% of normal rainfall, how many districts end up in drought?"
Method: the same gamma fit as calculate_spi.py, per district and calendar month. The scenario rainfall total is
X% of the district's average 3-month total; it is converted to SPI-3 and averaged with the latest vegetation
signal (VCI_scaled, held fixed), exactly as CDI2 is built. This is a what-if, not a forecast."""
import numpy as np
import pandas as pd
from scipy import stats


def scenario_window(last_date, months=3):
    """First and last month of the scenario window, e.g. data to Sep 2026 -> Oct 2026 .. Dec 2026."""
    return last_date + pd.DateOffset(months=1), last_date + pd.DateOffset(months=months)


def fit_gamma_table(rain, target_month, scale=3):
    """rain needs: district_id, year, month, rainfall_mm.
    Returns one row per district: zero-probability p0, gamma shape and scale, and the mean 3-month total
    for the window that ends in target_month."""
    r = rain.sort_values(["district_id", "year", "month"]).copy()
    r["accum"] = r.groupby("district_id")["rainfall_mm"].transform(lambda s: s.rolling(scale, min_periods=scale).sum())
    r = r[r["month"] == target_month].dropna(subset=["accum"])
    rows = []
    for did, g in r.groupby("district_id"):
        v = g["accum"].to_numpy()
        zero = v <= 0
        pos = v[~zero]
        if len(pos) < 5 or np.all(pos == pos[0]):
            continue
        try:
            shape, _, sc = stats.gamma.fit(pos, floc=0)
        except Exception:
            continue
        rows.append((did, float(zero.mean()), float(shape), float(sc), float(v.mean())))
    return pd.DataFrame(rows, columns=["district_id", "p0", "shape", "scale", "mean_accum"])


def scenario_spi(table, pct_of_normal):
    """SPI-3 if the 3-month rainfall total is pct_of_normal % of the district's average total."""
    total = table["mean_accum"].to_numpy() * pct_of_normal / 100.0
    cdf = table["p0"].to_numpy() + (1 - table["p0"].to_numpy()) * stats.gamma.cdf(
        total, table["shape"].to_numpy(), scale=table["scale"].to_numpy())
    return stats.norm.ppf(np.clip(cdf, 1e-4, 1 - 1e-4))


def scenario_cdi2(spi, vci_scaled):
    """Same rule as calculate_composite_index.py: mean of SPI and scaled VCI, skipping a missing one."""
    return np.nanmean(np.vstack([spi, vci_scaled]), axis=0)
