"""Step 4e: Streamlit dashboard.   Run:  streamlit run app.py
Needs: streamlit, plotly; data/composite_drought_index.csv; (optional) data/districts_simplified.geojson
(from build_graph.py), data/model_*.csv, data/shap_feature_importance.csv"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path("data")
st.set_page_config(page_title="India Drought Monitor", layout="wide")

COLORS = {"Extreme drought": "#7f0000", "Severe drought": "#d7301f", "Moderate drought": "#fc8d59",
          "Near normal": "#ffffbf", "Wet": "#4575b4", "No data": "#bdbdbd"}


def classify(c):
    c = np.asarray(c, dtype=float)
    out = np.select([c <= -2.0, c <= -1.5, c <= -1.0, c < 1.0],
                    ["Extreme drought", "Severe drought", "Moderate drought", "Near normal"], default="Wet")
    out = out.astype(object)
    out[np.isnan(c)] = "No data"
    return out


@st.cache_data
def load_composite():
    df = pd.read_csv(DATA / "composite_drought_index.csv")
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    df["category"] = classify(df["CDI"].to_numpy())
    return df


@st.cache_data
def load_predictions():
    path = DATA / "model_predictions.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    for f, col in [("lstm_predictions.csv", "pred_lstm"), ("gnn_predictions.csv", "pred_gnn")]:
        if (DATA / f).exists():
            df = df.merge(pd.read_csv(DATA / f)[["district_id", "year", "month", col]],
                          on=["district_id", "year", "month"], how="left")
    # predictions are keyed by the last INPUT month; they forecast the next month
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1)) + pd.DateOffset(months=1)
    return df.rename(columns={"CDI2_target": "Actual", "persistence": "Persistence", "rf_pred": "Random Forest",
                              "xgb_pred": "XGBoost", "pred_lstm": "LSTM", "pred_gnn": "GNN"})


@st.cache_data
def load_geojson():
    path = DATA / "districts_simplified.geojson"
    return json.load(open(path, encoding="utf-8")) if path.exists() else None


if not (DATA / "composite_drought_index.csv").exists():
    st.error("data/composite_drought_index.csv not found. Run calculate_composite_index.py first.")
    st.stop()

df = load_composite()
st.title("India District Drought Monitor")
st.caption("Composite Drought Index (CDI) from rainfall (SPI), vegetation (VCI) and groundwater (GWSI). "
           "Lower = drier. CDI <= -1 is drought.")

# ---------------- sidebar ----------------
state = st.sidebar.selectbox("State / UT", sorted(df["state"].unique()))
district = st.sidebar.selectbox("District", sorted(df.loc[df["state"] == state, "district"].unique()))
dates = sorted(df["date"].unique())
when = pd.Timestamp(st.sidebar.select_slider("Month", options=dates, value=dates[-1],
                                             format_func=lambda d: pd.Timestamp(d).strftime("%b %Y")))
sel = df[(df["state"] == state) & (df["district"] == district)].sort_values("date")
did = sel["district_id"].iloc[0]

tab1, tab2, tab3 = st.tabs(["District view", "India map", "Forecast & models"])

# ---------------- tab 1 ----------------
with tab1:
    now = sel[sel["date"] == when]
    if len(now):
        r = now.iloc[0]
        c = st.columns(5)
        c[0].metric("CDI", "-" if pd.isna(r["CDI"]) else f"{r['CDI']:.2f}")
        c[1].metric("SPI (rain)", "-" if pd.isna(r["SPI"]) else f"{r['SPI']:.2f}")
        c[2].metric("VCI (vegetation)", "-" if pd.isna(r["VCI"]) else f"{r['VCI']:.0f}")
        c[3].metric("GWSI (groundwater)", "no data" if pd.isna(r["GWSI"]) else f"{r['GWSI']:.2f}")
        c[4].metric("Category", r["category"])
    fig = px.line(sel, x="date", y="CDI", title=f"CDI: {district}, {state}")
    for y, lab in [(-1.0, "Moderate"), (-1.5, "Severe"), (-2.0, "Extreme")]:
        fig.add_hline(y=y, line_dash="dot", line_color="red", annotation_text=lab)
    st.plotly_chart(fig)
    comp = sel.melt(id_vars="date", value_vars=["SPI", "VCI_scaled", "GWSI"], var_name="index", value_name="value")
    st.plotly_chart(px.line(comp, x="date", y="value", color="index", title="Component indices (all standardised)"))
    st.caption("GWSI has gaps where no groundwater measurement exists for this district/season.")

# ---------------- tab 2 ----------------
with tab2:
    snap = df[df["date"] == when]
    gj = load_geojson()
    if gj is None:
        st.info("Run build_graph.py once to create data/districts_simplified.geojson and enable the map.")
    else:
        fig = px.choropleth(snap, geojson=gj, locations="district_id", featureidkey="properties.district_id",
                            color="CDI", color_continuous_scale="RdYlBu", range_color=(-2.5, 2.5),
                            hover_name="district", hover_data={"state": True, "category": True, "district_id": False})
        fig.update_geos(fitbounds="locations", visible=False)
        fig.update_layout(height=650, margin=dict(l=0, r=0, t=30, b=0))
        st.plotly_chart(fig)
    left, right = st.columns(2)
    drought = snap.assign(in_drought=snap["CDI"] <= -1.0)
    by_state = (drought.groupby("state")["in_drought"].mean().mul(100).round(1)
                .sort_values(ascending=False).rename("% districts in drought").reset_index())
    left.subheader("States by share of districts in drought")
    left.dataframe(by_state, hide_index=True)
    right.subheader("10 driest districts")
    right.dataframe(snap.nsmallest(10, "CDI")[["state", "district", "CDI", "category"]].round(2), hide_index=True)

# ---------------- tab 3 ----------------
with tab3:
    comp_path = DATA / "model_comparison.csv"
    if comp_path.exists():
        st.subheader("Model comparison (test set 2022-2023, same rows for every model)")
        st.dataframe(pd.read_csv(comp_path), hide_index=True)
    else:
        st.info("Run compare_models.py to create the comparison table.")
    shap_path = DATA / "shap_feature_importance.csv"
    if shap_path.exists():
        sh = pd.read_csv(shap_path).sort_values("mean_abs_shap")
        st.plotly_chart(px.bar(sh, x="mean_abs_shap", y="feature", orientation="h", title="What drives the forecast (SHAP)"))
    pred = load_predictions()
    if pred is not None:
        dp = pred[pred["district_id"] == did]
        cols = [c for c in ["Actual", "Persistence", "Random Forest", "XGBoost", "LSTM", "GNN"] if c in dp.columns]
        if len(dp):
            long = dp.melt(id_vars="date", value_vars=cols, var_name="series", value_name="CDI2")
            st.plotly_chart(px.line(long, x="date", y="CDI2", color="series",
                                    title=f"Actual vs forecast (next month): {district}"))
    st.caption("CDI2 = mean of SPI and VCI (no groundwater), the forecast target.")
