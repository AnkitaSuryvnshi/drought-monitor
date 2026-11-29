"""India Drought Monitor, "Monsoon Sunrise" edition.   Run:  streamlit run app.py
Bright colour, one idea per screen, and a chart type chosen to fit each question:
 gauge + timeline (district), donut + stacked bars + stacked area (India), range chart (forecast),
 response curve (what-if), skill bars + bubble reliability chart (trust), pipeline steps (method).
Reads the CSV files the pipeline scripts write into data/ (missing optional files are skipped).
Earlier versions: app_v3_dark_backup.py, app_v2_backup.py, app_classic.py."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import dashboard_utils as du
import scenario_utils as su
from district_keys import add_district_id

DATA = Path("data")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
st.set_page_config(page_title="India Drought Monitor", page_icon="🌦️", layout="wide",
                   initial_sidebar_state="collapsed")

# ------------------------------------------------------------------ colours
INK, PAPER, MUTED, LINE = "#1B1F3B", "#FFF9F2", "#6B7090", "#E9E4F5"
INDIGO, VIOLET, MAGENTA, CORAL, TEAL, AMBER, SKY = "#4F46E5", "#7C3AED", "#D946EF", "#FF6B6B", "#14B8A6", "#F59E0B", "#38BDF8"
CATS = {"Extreme drought": "#991B1B", "Severe drought": "#EA580C", "Moderate drought": "#FBBF24",
        "Near normal": "#A7F3D0", "Wet": "#3B82F6", "No data": "#E5E7EB"}
CAT5 = ["Extreme drought", "Severe drought", "Moderate drought", "Near normal", "Wet"]
DROUGHT_CATS = CAT5[:3]
# dry (deep red) -> normal (cream) -> wet (indigo)
DIVERGING = [[0.0, "#991B1B"], [0.2, "#EA580C"], [0.4, "#FBBF24"], [0.5, "#FEF9E7"],
             [0.62, "#7DD3FC"], [0.8, "#3B82F6"], [1.0, "#4338CA"]]
SEQUENTIAL = [[0.0, "#F5F3FF"], [0.35, "#C4B5FD"], [0.65, "#F472B6"], [1.0, "#DC2626"]]
COLORWAY = [INDIGO, CORAL, TEAL, AMBER, MAGENTA, SKY]
PAGES = ["India now", "My district", "Forecast", "What if?", "Can we trust it?", "How it works"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');
html, body, .stApp, [data-testid="stMarkdownContainer"] { font-family: 'Inter', system-ui, 'Segoe UI', sans-serif; color: __INK__; }
.stApp { background: radial-gradient(900px 480px at 100% -5%, rgba(217,70,239,0.14), transparent 60%),
                     radial-gradient(900px 520px at -5% 8%, rgba(56,189,248,0.18), transparent 60%), __PAPER__; }
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 1.4rem; padding-bottom: 4rem; max-width: 1260px; }
h1, h2, h3, h4 { font-family: 'Outfit', 'Inter', sans-serif !important; color: __INK__; letter-spacing: -0.01em;
                 line-height: 1.25 !important; padding: 0.25rem 0 0.4rem 0 !important; overflow-wrap: anywhere; }
h3 { font-size: 1.4rem !important; margin-top: 1.1rem; }
.stMarkdown p, [data-testid="stCaptionContainer"] { line-height: 1.55; }

/* bordered panels hold the charts */
div[data-testid="stVerticalBlockBorderWrapper"] { background: #FFFFFF; border: 1px solid __LINE__ !important; border-radius: 22px !important;
        box-shadow: 0 10px 30px rgba(79,70,229,0.08); padding: 0.4rem 0.6rem; }

/* top bar + navigation pills */
.topbar { display: flex; align-items: center; justify-content: space-between; margin-bottom: 12px; }
.logo { font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 1.25rem; }
.logo span { background: linear-gradient(90deg, __INDIGO__, __MAGENTA__, __CORAL__); -webkit-background-clip: text; background-clip: text; color: transparent; }
.live { font-size: 0.84rem; color: __MUTED__; background: #FFFFFF; border: 1px solid __LINE__; border-radius: 999px; padding: 5px 14px; }
.live i { width: 8px; height: 8px; border-radius: 50%; background: __TEAL__; display: inline-block; margin-right: 8px; }
div[role="radiogroup"] { gap: 8px; flex-wrap: wrap; }
div[role="radiogroup"] > label { background: #FFFFFF; border: 1px solid __LINE__; border-radius: 999px; padding: 6px 18px; cursor: pointer; transition: all .15s; }
div[role="radiogroup"] > label:hover { border-color: __INDIGO__; transform: translateY(-1px); }
div[role="radiogroup"] > label > div:first-child { display: none; }
div[role="radiogroup"] > label p { font-weight: 600; font-size: 0.95rem; color: __MUTED__; margin: 0; }
div[role="radiogroup"] > label:has(input:checked) { background: linear-gradient(90deg, __INDIGO__, __VIOLET__ 55%, __MAGENTA__); border-color: transparent;
        box-shadow: 0 8px 20px rgba(124,58,237,0.30); }
div[role="radiogroup"] > label:has(input:checked) p { color: #FFFFFF; }

/* hero */
.hero { border-radius: 26px; padding: 32px 38px 24px; margin: 14px 0 22px; color: #FFFFFF;
        background: linear-gradient(120deg, #3B2BC9 0%, #7C3AED 45%, #E0457B 80%, #FF8A5B 100%); box-shadow: 0 18px 40px rgba(124,58,237,0.28); }
.eyebrow { font-size: 0.8rem; letter-spacing: 0.16em; text-transform: uppercase; color: rgba(255,255,255,0.8); margin-bottom: 10px; }
.hero h1 { font-weight: 700; font-size: 2.6rem; line-height: 1.12; margin: 0 0 10px 0; padding: 0; max-width: 26ch; color: #FFFFFF !important; }
.hero h1 b { color: #FFE08A; }
.hero p.lead { font-size: 1.08rem; color: rgba(255,255,255,0.9); max-width: 70ch; margin: 0; }
.stripes { display: flex; height: 54px; border-radius: 12px; overflow: hidden; margin-top: 22px; box-shadow: 0 0 0 3px rgba(255,255,255,0.35); }
.stripes i { flex: 1; display: block; }
.stripes i.now { box-shadow: 0 0 0 2px #1B1F3B inset; }
.axis { position: relative; height: 22px; margin-top: 6px; }
.axis span { position: absolute; font-size: 0.78rem; color: rgba(255,255,255,0.85); transform: translateX(-50%); }
.cap { font-size: 0.86rem; color: rgba(255,255,255,0.85); margin-top: 2px; }

/* cards */
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin: 6px 0 20px; }
.kpi { background: #FFFFFF; border: 1px solid __LINE__; border-top: 5px solid __INDIGO__; border-radius: 18px; padding: 14px 18px 14px; box-shadow: 0 8px 22px rgba(79,70,229,0.07); }
.kpi.warn { border-top-color: __AMBER__; } .kpi.bad { border-top-color: __CORAL__; } .kpi.good { border-top-color: __TEAL__; } .kpi.cool { border-top-color: __SKY__; } .kpi.pop { border-top-color: __MAGENTA__; }
.kpi .kl { font-size: 0.8rem; color: __MUTED__; text-transform: uppercase; letter-spacing: 0.08em; }
.kpi .kv { font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 2.1rem; line-height: 1.2; margin-top: 6px; overflow-wrap: anywhere; }
.kpi .ks { font-size: 0.86rem; color: __MUTED__; margin-top: 4px; }
.say { border-radius: 16px; padding: 13px 18px; margin: 4px 0 18px; font-size: 1.04rem; line-height: 1.5;
       background: linear-gradient(90deg, rgba(79,70,229,0.10), rgba(217,70,239,0.07)); border: 1px solid rgba(79,70,229,0.18); }
.say.warn { background: linear-gradient(90deg, rgba(245,158,11,0.16), rgba(255,107,107,0.10)); border-color: rgba(245,158,11,0.35); }
.card { background: #FFFFFF; border: 1px solid __LINE__; border-radius: 18px; padding: 18px 20px; height: 100%; box-shadow: 0 8px 22px rgba(79,70,229,0.07); }
.card h4 { margin: 0 0 6px 0 !important; padding: 0 !important; font-size: 1.12rem !important; }
.card p { color: #4B5072; margin: 0; font-size: 0.97rem; }
.card .ico { font-size: 1.6rem; margin-bottom: 4px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 14px; margin: 8px 0 18px; }
.steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 10px; margin: 8px 0 20px; }
.step { position: relative; color: #FFFFFF; border-radius: 18px; padding: 16px 18px; min-height: 120px; }
.step b { display: block; font-family: 'Outfit', sans-serif; font-size: 1.1rem; margin-bottom: 4px; }
.step span { font-size: 0.9rem; opacity: 0.95; }
.s1 { background: linear-gradient(135deg, #4F46E5, #7C3AED); } .s2 { background: linear-gradient(135deg, #7C3AED, #D946EF); }
.s3 { background: linear-gradient(135deg, #D946EF, #FF6B6B); } .s4 { background: linear-gradient(135deg, #FF6B6B, #F59E0B); }
.s5 { background: linear-gradient(135deg, #14B8A6, #38BDF8); }
.chart-title { font-family: 'Outfit', sans-serif; font-weight: 600; font-size: 1.08rem; margin: 6px 0 0; }
.chart-sub { font-size: 0.86rem; color: __MUTED__; margin: 0 0 4px; }
[data-testid="stExpander"] { border: 1px solid __LINE__; border-radius: 16px; background: #FFFFFF; }
[data-testid="stAlert"] { border-radius: 14px; }
</style>
"""
for _k, _v in {"__INK__": INK, "__PAPER__": PAPER, "__MUTED__": MUTED, "__LINE__": LINE, "__INDIGO__": INDIGO,
               "__VIOLET__": VIOLET, "__MAGENTA__": MAGENTA, "__CORAL__": CORAL, "__TEAL__": TEAL,
               "__AMBER__": AMBER, "__SKY__": SKY}.items():
    CSS = CSS.replace(_k, _v)
st.markdown(CSS, unsafe_allow_html=True)


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def scale_color(pos, scale=DIVERGING):
    """Colour at position 0..1 on a plotly-style [[pos, hex], ...] scale."""
    pos = min(1.0, max(0.0, float(pos)))
    for (p0, c0), (p1, c1) in zip(scale[:-1], scale[1:]):
        if pos <= p1:
            t = 0 if p1 == p0 else (pos - p0) / (p1 - p0)
            a, b = _hex_to_rgb(c0), _hex_to_rgb(c1)
            return "#%02x%02x%02x" % tuple(int(round(x + (y - x) * t)) for x, y in zip(a, b))
    return scale[-1][1]


def show(fig, height=None, **layout):
    """Apply the shared chart style, then draw. Works on old and new Streamlit versions."""
    fig.update_layout(
        font=dict(family="Inter, system-ui, sans-serif", size=13, color=INK),
        colorway=COLORWAY, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor=INK, bordercolor=INK, font=dict(color="#FFFFFF", family="Inter, sans-serif")),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title_text=""))
    if height:
        fig.update_layout(height=height)
    if layout:
        fig.update_layout(**layout)
    n_legend = sum(1 for t in fig.data if getattr(t, "showlegend", None) is not False)
    if n_legend > 1:
        fig.update_layout(margin=dict(t=max(fig.layout.margin.t or 0, 50)))
    fig.update_xaxes(gridcolor="#EEE9F8", zerolinecolor="#D9D2EE", linecolor="#D9D2EE")
    fig.update_yaxes(gridcolor="#EEE9F8", zerolinecolor="#D9D2EE", linecolor="#D9D2EE")
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def panel():
    """A white rounded card around a chart (falls back to a plain container on old Streamlit)."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


def say(text, kind=""):
    st.markdown(f'<div class="say {kind}">{text}</div>', unsafe_allow_html=True)


def kpis(items):
    """items: (label, value, sub, tone). Cards wrap on small screens, so text never overlaps."""
    html = "".join(f'<div class="kpi {t}"><div class="kl">{l}</div><div class="kv">{v}</div>'
                   f'<div class="ks">{s}</div></div>' for l, v, s, t in items)
    st.markdown(f'<div class="kpis">{html}</div>', unsafe_allow_html=True)


def chart_title(text, sub=""):
    st.markdown(f'<div class="chart-title">{text}</div>' + (f'<div class="chart-sub">{sub}</div>' if sub else ""),
                unsafe_allow_html=True)


# ------------------------------------------------------------------ data loading
@st.cache_data
def load_composite():
    return du.load_composite(DATA / "composite_drought_index.csv")


@st.cache_data
def load_geojson():
    p = DATA / "districts_simplified.geojson"
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


@st.cache_data
def load_csv(name):
    p = DATA / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_predictions():
    return du.load_predictions(DATA)


@st.cache_data
def district_stats(index):
    d = load_composite()
    return du.drought_frequency(d, index), du.spell_stats(d, index)


@st.cache_data
def category_trend(index):
    """Share (%) of districts in each category for every month."""
    d = load_composite()
    cat = pd.Series(du.classify(d[index]), index=d.index, name="category")
    tr = pd.crosstab(d["date"], cat).reindex(columns=CAT5, fill_value=0)
    tr = tr.loc[tr.sum(axis=1) > 0]
    return tr.div(tr.sum(axis=1), axis=0) * 100


@st.cache_data
def load_rain():
    p = DATA / "rainfall_district_clean_ALLINDIA.csv"
    return add_district_id(pd.read_csv(p)) if p.exists() else None


@st.cache_data
def gamma_table(target_month):
    return su.fit_gamma_table(load_rain(), target_month)


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


# ------------------------------------------------------------------ maps
def _geo_style(fig, height):
    fig.update_geos(fitbounds="locations", visible=False, bgcolor="rgba(0,0,0,0)")
    fig.update_traces(marker_line_width=0.3, marker_line_color="#FFFFFF", selector=dict(type="choropleth"))
    show(fig, height=height, margin=dict(l=0, r=0, t=0, b=0))


def draw_map(data, color, scale, rng=None, label=None, hover=None, height=600):
    """Continuous colour map (index values, chances)."""
    gj = load_geojson()
    if gj is None:
        st.info("Run `python build_graph.py` once to create data/districts_simplified.geojson and show the map.")
        return
    fig = px.choropleth(data, geojson=gj, locations="district_id", featureidkey="properties.district_id",
                        color=color, color_continuous_scale=scale, range_color=rng,
                        hover_name="district", hover_data=hover or {}, labels={color: label or color})
    fig.update_layout(coloraxis_colorbar=dict(thickness=12, len=0.55, title=dict(text=label or color),
                                              outlinewidth=0, tickfont=dict(size=11)))
    _geo_style(fig, height)
    on_map = {f["properties"]["district_id"] for f in gj["features"]}
    missing = len(set(data["district_id"]) - on_map)
    if missing:
        st.caption(f"{missing} districts could not be drawn because their names do not match the shapefile.")


def draw_cat_map(data, value_col, height=620):
    """Five-colour category map: easier to read than a gradient."""
    gj = load_geojson()
    if gj is None:
        st.info("Run `python build_graph.py` once to create data/districts_simplified.geojson and show the map.")
        return
    fig = px.choropleth(data, geojson=gj, locations="district_id", featureidkey="properties.district_id",
                        color="category", color_discrete_map=CATS, category_orders={"category": CAT5 + ["No data"]},
                        hover_name="district", hover_data={"state": True, value_col: ":.2f", "district_id": False, "category": False})
    _geo_style(fig, height)


def timelapse(view, index, y0, y1):
    """Animated map: one frame per month. Only the colours change between frames, so it stays light."""
    gj = load_geojson()
    if gj is None:
        st.info("Run `python build_graph.py` once to create data/districts_simplified.geojson and show the map.")
        return
    sub = view[(view["date"].dt.year >= y0) & (view["date"].dt.year <= y1)]
    pv = sub.pivot_table(index="date", columns="district_id", values=index)
    if len(pv) > 144:
        pv = pv.iloc[-144:]
        st.caption("Showing the most recent 144 months (12 years) to keep the animation smooth.")
    ids = list(pv.columns)
    meta = sub.drop_duplicates("district_id").set_index("district_id").reindex(ids)
    names = (meta["district"] + ", " + meta["state"]).tolist()
    pct = (pv <= du.DROUGHT).sum(axis=1) / pv.notna().sum(axis=1).clip(lower=1) * 100
    labels = [f"{d:%b %Y}  |  {p:.0f}% of districts in drought" for d, p in zip(pv.index, pct)]
    base = go.Choropleth(geojson=gj, locations=ids, z=pv.iloc[0].tolist(), featureidkey="properties.district_id",
                         colorscale=DIVERGING, zmin=-2.5, zmax=2.5, text=names,
                         hovertemplate="%{text}<br>" + index + ": %{z:.2f}<extra></extra>",
                         marker_line_width=0.3, marker_line_color="#FFFFFF",
                         colorbar=dict(thickness=12, len=0.5, title=dict(text=index), outlinewidth=0))
    frames = [go.Frame(data=[go.Choropleth(z=pv.iloc[i].tolist())], name=labels[i]) for i in range(len(pv))]
    fig = go.Figure(data=[base], frames=frames)
    fig.update_geos(fitbounds="locations", visible=False, bgcolor="rgba(0,0,0,0)")
    play = dict(frame=dict(duration=220, redraw=True), fromcurrent=True, transition=dict(duration=0))
    stop = dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))
    fig.update_layout(
        updatemenus=[dict(type="buttons", direction="left", x=0.0, y=0.0, xanchor="left", yanchor="top",
                          pad=dict(t=34, r=8), bgcolor="#FFFFFF", bordercolor=INDIGO, font=dict(color=INDIGO),
                          buttons=[dict(label="Play", method="animate", args=[None, play]),
                                   dict(label="Pause", method="animate", args=[[None], stop])])],
        sliders=[dict(active=0, x=0.16, len=0.84, y=0, yanchor="top", pad=dict(t=30, b=0), ticklen=0, minorticklen=0,
                      bgcolor="#E9E4F5", bordercolor="rgba(0,0,0,0)", tickcolor="rgba(0,0,0,0)",
                      font=dict(color="rgba(0,0,0,0)", size=1),
                      currentvalue=dict(prefix="", font=dict(size=16, color=INK), xanchor="left", offset=10),
                      steps=[dict(method="animate", label=lab, args=[[lab], dict(mode="immediate",
                              frame=dict(duration=0, redraw=True), transition=dict(duration=0))]) for lab in labels])])
    show(fig, height=700, margin=dict(l=0, r=0, t=0, b=110))


def gauge(value, height=290):
    """Speedometer coloured with the five drought categories."""
    steps = [dict(range=[-3, -2], color=CATS["Extreme drought"]), dict(range=[-2, -1.5], color=CATS["Severe drought"]),
             dict(range=[-1.5, -1], color=CATS["Moderate drought"]), dict(range=[-1, 1], color=CATS["Near normal"]),
             dict(range=[1, 3], color=CATS["Wet"])]
    fig = go.Figure(go.Indicator(mode="gauge+number", value=value, number=dict(valueformat=".2f", font=dict(size=46, color=INK)),
                                 gauge=dict(axis=dict(range=[-3, 3], tickvals=[-3, -2, -1, 0, 1, 2, 3], tickfont=dict(size=12)),
                                            bar=dict(color=INK, thickness=0.26), bgcolor="white", borderwidth=0, steps=steps)))
    show(fig, height=height, margin=dict(l=20, r=20, t=30, b=0))


if not (DATA / "composite_drought_index.csv").exists():
    st.error("data/composite_drought_index.csv not found. Run calculate_composite_index.py first.")
    st.stop()

df = load_composite()
dates = [pd.Timestamp(d) for d in sorted(df["date"].unique())]

# ------------------------------------------------------------------ top bar, navigation, controls
st.markdown(f'<div class="topbar"><div class="logo">🌦️ <span>India Drought Monitor</span></div>'
            f'<div class="live"><i></i>Data to {dates[-1]:%B %Y} &middot; {df["district_id"].nunique()} districts</div></div>',
            unsafe_allow_html=True)
page = st.radio("Screen", PAGES, horizontal=True, label_visibility="collapsed")

c_idx, c_when = st.columns([2, 3])
index_choice = c_idx.radio("Index", ["CDI2: rainfall + vegetation", "CDI: adds groundwater"], horizontal=True,
                           help="CDI2 exists for every district and month. CDI also uses groundwater where it is measured.")
INDEX = "CDI2" if index_choice.startswith("CDI2") else "CDI"
when = c_when.select_slider("Month", options=dates, value=dates[-1], format_func=lambda d: d.strftime("%b %Y"))

view = df.assign(category=du.classify(df[INDEX]))
freq, spells = district_stats(INDEX)
fc = load_csv("forecast_next_month.csv")
snap = view[view["date"] == when]
prev = view[view["date"] == when - pd.DateOffset(months=1)]
s_now = du.national_summary(snap, INDEX)
s_prev = du.national_summary(prev, INDEX) if len(prev) else None
states = du.state_table(snap, INDEX)

# ================================================================== 1. India now
if page == PAGES[0]:
    if s_prev is not None:
        diff = s_now["in_drought"] - s_prev["in_drought"]
        pm = (when - pd.DateOffset(months=1)).strftime("%B")
        change = (f"Same as {pm}." if diff == 0 else f"{abs(diff)} {'more' if diff > 0 else 'fewer'} than in {pm}.")
    else:
        change = ""
    if len(states) and states.iloc[0]["in_drought"] > 0:
        w = states.iloc[0]
        where = f"{w['state']} is hit hardest, with {w['pct_in_drought']:.0f}% of its districts affected."
    else:
        where = "No state has districts in drought this month."
    trend_all = du.national_trend(view, INDEX)
    lo_v, hi_v = -1.2, 1.2
    cells = []
    for _, r in trend_all.iterrows():
        cls = ' class="now"' if r["date"] == when else ""
        cells.append(f'<i{cls} style="background:{scale_color((r["mean_index"] - lo_v) / (hi_v - lo_v))}" '
                     f'title="{r["date"]:%b %Y}: {r["pct_drought"]:.0f}% of districts in drought"></i>')
    n_cells = max(len(cells), 1)
    years = sorted(trend_all["date"].dt.year.unique())
    labels = "".join(
        f'<span style="left:{(trend_all["date"].searchsorted(pd.Timestamp(year=y, month=1, day=1)) + 0.5) / n_cells * 100:.2f}%">{y}</span>'
        for y in years if y % 5 == 1 or y == years[0])
    st.markdown(
        f'<div class="hero"><div class="eyebrow">Situation report &middot; {when:%B %Y}</div>'
        f'<h1><b>{s_now["in_drought"]} of {s_now["n_valid"]}</b> districts are in drought.</h1>'
        f'<p class="lead">{change} {where}</p>'
        f'<div class="stripes">{"".join(cells)}</div><div class="axis">{labels}</div>'
        f'<div class="cap">One stripe per month since {dates[0]:%Y}. Red and orange mean India was drier than usual, '
        f'blue wetter. The dark outline is the month you picked.</div></div>', unsafe_allow_html=True)

    delta = "" if s_prev is None else f"{s_now['in_drought'] - s_prev['in_drought']:+d} vs previous month"
    worst_name = states.iloc[0]["state"] if len(states) and states.iloc[0]["in_drought"] > 0 else "None"
    kpis([("Districts in drought", f"{s_now['in_drought']}", delta or f"of {s_now['n_valid']} with data", "warn"),
          ("Severe or extreme", f"{s_now['severe_or_worse']}", "index below -1.5", "bad"),
          ("India average index", f"{s_now['mean_index']:.2f}", "0 is normal; negative is drier", "cool"),
          ("Most affected state", worst_name, "", "pop")])

    mode = st.radio("Map", ["This month", "Drought-prone districts", "Time-lapse"], horizontal=True,
                    label_visibility="collapsed")
    with panel():
        if mode == "This month":
            chart_title(f"Drought category by district, {when:%B %Y}", "Hover a district for its name, state and value.")
            draw_cat_map(snap, INDEX)
        elif mode == "Drought-prone districts":
            chart_title("Which districts are dry again and again", "Share of months since 2001 spent in drought.")
            draw_map(freq, "pct_months_in_drought", SEQUENTIAL, label="% of months in drought",
                     hover={"state": True, "months": True})
        else:
            yrs = sorted(view["date"].dt.year.unique())
            y0, y1 = st.select_slider("Years to replay", options=yrs, value=(max(yrs[0], yrs[-1] - 7), yrs[-1]))
            chart_title("Time-lapse", "Press Play under the map, or drag the slider.")
            timelapse(view, INDEX, y0, y1)

    left, right = st.columns([2, 3])
    with left:
        with panel():
            chart_title("Mix of conditions", f"All districts, {when:%b %Y}")
            counts = snap["category"].value_counts().reindex(CAT5).fillna(0)
            fig = go.Figure(go.Pie(labels=list(counts.index), values=counts.tolist(), hole=0.62, sort=False,
                                   marker=dict(colors=[CATS[c] for c in counts.index], line=dict(color="white", width=3)),
                                   textinfo="percent", textfont=dict(size=13),
                                   hovertemplate="%{label}: %{value} districts (%{percent})<extra></extra>"))
            fig.add_annotation(text=f"<b>{s_now['in_drought']}</b><br>in drought", x=0.5, y=0.5, showarrow=False,
                               font=dict(size=22, color=INK))
            show(fig, height=380, margin=dict(l=10, r=10, t=10, b=60), legend=dict(orientation="h", y=-0.05, x=0.5, xanchor="center"))
    with right:
        with panel():
            chart_title("State by state", "Share of each state's districts in each category (worst 12 states).")
            mix = snap.groupby(["state", "category"]).size().unstack(fill_value=0).reindex(columns=CAT5, fill_value=0)
            pct = mix.div(mix.sum(axis=1).clip(lower=1), axis=0) * 100
            order = pct[DROUGHT_CATS].sum(axis=1).sort_values(ascending=False).head(12).index.tolist()
            fig = go.Figure()
            for c in CAT5:
                fig.add_trace(go.Bar(y=order, x=pct.loc[order, c].tolist(), name=c, orientation="h", marker_color=CATS[c],
                                     hovertemplate="%{y}: %{x:.0f}% " + c + "<extra></extra>"))
            fig.update_layout(barmode="stack", bargap=0.25)
            fig.update_xaxes(range=[0, 100], ticksuffix="%")
            fig.update_yaxes(autorange="reversed")
            show(fig, height=380, margin=dict(l=0, r=10, t=50, b=0))

    with panel():
        chart_title("India's drought footprint over time",
                    "Share of districts in each category, month by month. The dotted line is the month you picked.")
        tr = category_trend(INDEX)
        fig = go.Figure()
        for c in CAT5:
            fig.add_trace(go.Scatter(x=tr.index, y=tr[c], name=c, mode="lines", stackgroup="one",
                                     line=dict(width=0.5, color=CATS[c]), fillcolor=CATS[c],
                                     hovertemplate="%{y:.0f}% " + c + "<extra></extra>"))
        fig.add_shape(type="line", x0=when, x1=when, y0=0, y1=1, yref="paper", line=dict(color=INK, width=2, dash="dot"))
        fig.update_yaxes(range=[0, 100], ticksuffix="%")
        show(fig, height=360, margin=dict(l=0, r=10, t=50, b=0), hovermode="x unified")

    with st.expander("Go deeper: the ten most drought-prone districts"):
        hot = freq.merge(spells, on="district_id").sort_values("pct_months_in_drought", ascending=False).head(10)
        hot = hot[["state", "district", "pct_months_in_drought", "longest_spell_months", "spell_period"]].round(1)
        hot.columns = ["State", "District", "% months in drought", "Longest spell (months)", "Longest spell period"]
        st.dataframe(hot, hide_index=True)

# ================================================================== 2. My district
elif page == PAGES[1]:
    c1, c2 = st.columns(2)
    state = c1.selectbox("State / UT", sorted(view["state"].unique()), key="d_state")
    district = c2.selectbox("District", sorted(view.loc[view["state"] == state, "district"].unique()), key="d_district")
    series = view[(view["state"] == state) & (view["district"] == district)].sort_values("date")
    did = series["district_id"].iloc[0]
    row_now = series[series["date"] == when]
    my = freq[freq["district_id"] == did]
    my_spell = spells[spells["district_id"] == did]

    if len(my):
        pct = my["pct_months_in_drought"].iloc[0]
        say(f"<b>{district}</b> has been in drought in <b>{pct:.0f}%</b> of months since {dates[0]:%Y}, more often than "
            f"{du.percentile_drier_than(freq, did):.0f}% of districts.", "warn" if pct > 20 else "")
    has_now = len(row_now) and pd.notna(row_now[INDEX].iloc[0])
    cards = []
    if len(my):
        cards.append(("Months in drought", f"{my['pct_months_in_drought'].iloc[0]:.0f}%", "whole record", "warn"))
    if len(my_spell):
        cards.append(("Longest spell", f"{my_spell['longest_spell_months'].iloc[0]} months", my_spell["spell_period"].iloc[0], "pop"))
    if fc is not None and did in set(fc["district_id"]):
        f = fc[fc["district_id"] == did].iloc[0]
        lab = pd.Timestamp(year=int(f["forecast_year"]), month=int(f["forecast_month"]), day=1).strftime("%b %Y")
        cards.append((f"Chance of drought, {lab}", f"{f['prob_drought'] * 100:.0f}%",
                      f"likely {f['range_low_80']:.2f} to {f['range_high_80']:.2f}", "bad" if f["prob_drought"] >= 0.5 else "good"))
    kpis(cards)

    g, t = st.columns([2, 5])
    with g:
        with panel():
            chart_title(f"{INDEX} in {when:%b %Y}", row_now["category"].iloc[0] if has_now else "no data this month")
            if has_now:
                gauge(float(row_now[INDEX].iloc[0]))
            else:
                st.info("No data for this district in the chosen month.")
    with t:
        with panel():
            chart_title(f"{district}, {state}: the long view", "Red fill = months in drought. Dashed line is the -1.0 drought threshold.")
            compare = st.checkbox("Compare with the state average")
            vals = series[INDEX]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=series["date"], y=[-1.0] * len(series), mode="lines", line=dict(width=0),
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=series["date"], y=np.minimum(vals.fillna(0).to_numpy(), -1.0), mode="lines",
                                     line=dict(width=0), fill="tonexty", fillcolor="rgba(220,38,38,0.35)",
                                     showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=series["date"], y=vals, mode="lines", name=district, line=dict(color=INDIGO, width=2.4)))
            if compare:
                sa = du.state_average(view, state, INDEX)
                fig.add_trace(go.Scatter(x=sa["date"], y=sa[INDEX], mode="lines", name=f"{state} average",
                                         line=dict(dash="dot", color=CORAL, width=2)))
            fig.add_hline(y=-1.0, line_dash="dash", line_color=CATS["Severe drought"], line_width=1.5)
            fig.update_yaxes(title=INDEX)
            show(fig, height=310, margin=dict(l=0, r=10, t=40, b=0))

    with panel():
        chart_title("What is behind it", "Rainfall, vegetation and groundwater each in their own lane.")
        lanes = [("SPI", "Rainfall (SPI-3)", SKY), ("VCI_scaled", "Vegetation (VCI, scaled)", TEAL), ("GWSI", "Groundwater (GWSI)", VIOLET)]
        fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=[l[1] for l in lanes])
        for i, (col, name, colr) in enumerate(lanes, start=1):
            fig.add_trace(go.Scatter(x=series["date"], y=series[col], mode="lines", name=name, line=dict(color=colr, width=2),
                                     fill="tozeroy", showlegend=False), row=i, col=1)
            fig.add_hline(y=0, line_color="#D9D2EE", line_width=1, row=i, col=1)
        show(fig, height=520, margin=dict(l=0, r=10, t=40, b=0))
        st.caption("Gaps in the groundwater lane mean no measurement exists for those months.")

    with st.expander("Go deeper: year-by-month view and download"):
        mat = du.calendar_matrix(series, INDEX)
        fig = px.imshow(mat.to_numpy(), x=MONTHS, y=[str(y) for y in mat.index], color_continuous_scale=DIVERGING,
                        zmin=-2.5, zmax=2.5, aspect="auto", labels=dict(color=INDEX))
        fig.update_traces(xgap=2, ygap=2)
        fig.update_layout(coloraxis_colorbar=dict(thickness=12, outlinewidth=0))
        chart_title("Year by month")
        show(fig, height=520, margin=dict(l=0, r=10, t=10, b=0))
        st.download_button("Download this district's data (CSV)", to_csv_bytes(series.drop(columns=["category"])),
                           file_name=f"{district}_{state}_drought.csv".replace(" ", "_"), mime="text/csv")

# ================================================================== 3. Forecast
elif page == PAGES[2]:
    if fc is None:
        st.info("Run `python forecast_next_month.py` to create data/forecast_next_month.csv.")
    else:
        f_label = pd.Timestamp(year=int(fc["forecast_year"].iloc[0]), month=int(fc["forecast_month"].iloc[0]), day=1).strftime("%B %Y")
        say(f"<b>Outlook for {f_label}.</b> Every district gets a best guess, a likely range and a chance of drought. "
            "Use the chance as an early-warning signal, not a promise.")
        kpis([("Forecast in drought", f"{int((fc['forecast_cdi2'] <= du.DROUGHT).sum())}", "districts", "warn"),
              ("Expected number in drought", f"{fc['prob_drought'].sum():.0f}", "sum of all chances", "cool"),
              ("Chance 50% or more", f"{int((fc['prob_drought'] >= 0.5).sum())}", "districts", "bad"),
              ("Average chance", f"{fc['prob_drought'].mean() * 100:.0f}%", "across all districts", "pop")])
        with panel():
            chart_title(f"Chance of drought in {f_label}", "Lavender is unlikely, red is very likely.")
            draw_map(fc.assign(chance_pct=(fc["prob_drought"] * 100).round(0)), "chance_pct", SEQUENTIAL, rng=(0, 100),
                     label="Chance of drought (%)", hover={"state": True, "forecast_cdi2": ":.2f"})

        a, b = st.columns([3, 2])
        with a:
            with panel():
                chart_title("Districts to watch", "Best guess with its likely (80%) range. Colour shows the chance of drought.")
                top = fc.sort_values("prob_drought", ascending=False).head(15)
                lab = (top["district"] + ", " + top["state"]).tolist()
                fig = go.Figure(go.Scatter(
                    x=top["forecast_cdi2"].tolist(), y=lab, mode="markers",
                    error_x=dict(type="data", symmetric=False, array=(top["range_high_80"] - top["forecast_cdi2"]).tolist(),
                                 arrayminus=(top["forecast_cdi2"] - top["range_low_80"]).tolist(), color="#B8B2D6", thickness=2.5, width=0),
                    marker=dict(size=14, color=top["prob_drought"].tolist(), colorscale=SEQUENTIAL, cmin=0, cmax=1,
                                line=dict(color="white", width=2), colorbar=dict(thickness=10, title=dict(text="Chance"), tickformat=".0%")),
                    hovertemplate="%{y}<br>Forecast %{x:.2f}<extra></extra>"))
                fig.add_vline(x=du.DROUGHT, line_dash="dash", line_color=CATS["Severe drought"], line_width=1.5)
                fig.update_yaxes(autorange="reversed")
                fig.update_xaxes(title="Forecast index (left of the dashed line = drought)")
                show(fig, height=470, margin=dict(l=0, r=10, t=10, b=0))
        with b:
            with panel():
                chart_title("How sure are we, overall?", "Number of districts at each level of chance.")
                fig = go.Figure(go.Histogram(x=(fc["prob_drought"] * 100).tolist(), xbins=dict(start=0, end=100, size=10),
                                             marker=dict(color=MAGENTA, line=dict(color="white", width=1.5)),
                                             hovertemplate="%{x}% chance: %{y} districts<extra></extra>"))
                fig.update_xaxes(title="Chance of drought (%)", range=[0, 100])
                fig.update_yaxes(title="Districts")
                show(fig, height=230, margin=dict(l=0, r=10, t=10, b=0))
                chart_title("Highest average chance by state")
                st_avg = fc.groupby("state")["prob_drought"].mean().sort_values(ascending=False).head(6).sort_values() * 100
                fig = go.Figure(go.Bar(x=st_avg.tolist(), y=st_avg.index.tolist(), orientation="h",
                                       marker=dict(color=st_avg.tolist(), colorscale=SEQUENTIAL, cmin=0, cmax=100),
                                       text=[f"{v:.0f}%" for v in st_avg], textposition="outside",
                                       hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
                fig.update_xaxes(range=[0, max(100, float(st_avg.max()) + 10) if len(st_avg) else 100], title="")
                show(fig, height=230, margin=dict(l=0, r=30, t=10, b=0))

        with st.expander("Alerts: get warned automatically"):
            a1, a2 = st.columns([1, 2])
            thr = a1.slider("Alert when the chance of drought is at least (%)", 30, 90, 50, step=5, key="al_thr")
            watch = a2.multiselect("Watch these states / UTs (empty = all)", sorted(fc["state"].unique()), key="al_states")
            hit = fc[fc["prob_drought"] >= thr / 100]
            if watch:
                hit = hit[hit["state"].isin(watch)]
            hit = hit.sort_values("prob_drought", ascending=False)
            say(f"<b>{len(hit)}</b> district(s) would trigger an alert for {f_label}.", "warn" if len(hit) else "")
            if len(hit):
                pv = hit.head(10).assign(**{"Chance (%)": (hit.head(10)["prob_drought"] * 100).round(0)})
                st.dataframe(pv[["state", "district", "forecast_cdi2", "Chance (%)"]].round(2).rename(
                    columns={"state": "State", "district": "District", "forecast_cdi2": "Forecast"}), hide_index=True)
            cfg = {"threshold": thr / 100, "states": watch, "districts": [], "max_rows": 25}
            st.download_button("Download alerts_config.json", json.dumps(cfg, indent=2).encode("utf-8"),
                               file_name="alerts_config.json", mime="application/json")
            st.markdown("**To switch alerts on:** save this file in the project folder, run `python check_alerts.py --dry` "
                        "to preview, then set `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (or the email settings) and run "
                        "`python check_alerts.py`. It also runs by itself after every monthly update.")
        with st.expander("Go deeper: filter the full table, download, and how to read it"):
            f1, f2 = st.columns([2, 1])
            pick = f1.multiselect("Filter by state / UT", sorted(fc["state"].unique()))
            topn = f2.slider("Rows", 10, 100, 25, step=5)
            tt = fc[fc["state"].isin(pick)] if pick else fc
            tt = tt.sort_values("prob_drought", ascending=False).head(topn)
            tt = tt.assign(**{"Chance of drought (%)": (tt["prob_drought"] * 100).round(0)})
            tt = tt[["state", "district", "forecast_cdi2", "range_low_80", "range_high_80", "Chance of drought (%)",
                     "forecast_category"]].round(2)
            tt.columns = ["State", "District", "Forecast CDI2", "Low (80% range)", "High (80% range)",
                          "Chance of drought (%)", "Forecast category"]
            st.dataframe(tt, hide_index=True)
            st.download_button("Download full forecast (CSV)", to_csv_bytes(fc), file_name="forecast_next_month.csv", mime="text/csv")
            st.markdown("- **Forecast** is the model's best estimate for next month.\n"
                        "- The **80% range** comes from real past errors; about 8 in 10 outcomes should fall inside it.\n"
                        "- **Chance of drought** is the share of those past errors that would push the forecast below -1.0.\n"
                        "- Skill is real but modest, and it fades quickly beyond a month (see *Can we trust it?*).")

# ================================================================== 3b. What if?
elif page == PAGES[3]:
    rain = load_rain()
    if rain is None:
        st.info("data/rainfall_district_clean_ALLINDIA.csv is needed for the what-if screen.")
    else:
        w0, w1 = su.scenario_window(dates[-1])
        window = f"{w0:%b} to {w1:%b %Y}"
        say(f"<b>What if the next three months ({window}) are drier or wetter than normal?</b> Pick a case or drag the "
            "slider. This is a what-if for planning, not a forecast.")
        st.session_state.setdefault("scn_pct", 100)
        presets = [("Normal", 100), ("Weak, 75%", 75), ("Very weak, 50%", 50), ("Wet, 125%", 125)]
        for col, (lab, val) in zip(st.columns(len(presets)), presets):
            col.button(lab, key=f"preset_{val}", on_click=lambda v=val: st.session_state.update(scn_pct=v))
        pct = st.slider("Rainfall over the next 3 months, as % of the district's normal", 30, 150, step=5, key="scn_pct")
        tbl = gamma_table(w1.month)
        info = (df.sort_values("date").groupby("district_id")
                  .agg(state=("state", "last"), district=("district", "last"), vci=("VCI_scaled", "last")).reset_index())
        sc = tbl.merge(info, on="district_id", how="inner")
        vci = sc["vci"].to_numpy()
        sc["spi_scn"] = su.scenario_spi(sc, pct)
        sc["cdi2_scn"] = su.scenario_cdi2(sc["spi_scn"].to_numpy(), vci)
        base = su.scenario_cdi2(su.scenario_spi(sc, 100), vci)
        sc["category"] = du.classify(sc["cdi2_scn"])
        n_scn, n_base = int((sc["cdi2_scn"] <= du.DROUGHT).sum()), int((base <= du.DROUGHT).sum())
        by_state = (sc.assign(in_d=sc["cdi2_scn"] <= du.DROUGHT).groupby("state", as_index=False)
                      .agg(districts=("in_d", "size"), in_drought=("in_d", "sum")))
        by_state["pct"] = by_state["in_drought"] / by_state["districts"] * 100
        by_state = by_state.sort_values(["pct", "in_drought"], ascending=False)
        worst = by_state.iloc[0]["state"] if len(by_state) and by_state.iloc[0]["in_drought"] > 0 else "None"
        kpis([("Districts in drought", f"{n_scn}", f"of {len(sc)}; {n_scn - n_base:+d} vs average rain", "bad" if n_scn > n_base else "warn"),
              ("Severe or extreme", f"{int((sc['cdi2_scn'] <= -1.5).sum())}", "index below -1.5", "pop"),
              ("Average rainfall signal", f"{sc['spi_scn'].mean():.2f}", "SPI-3; 0 is normal", "cool"),
              ("Most affected state", worst, "", "good")])
        with panel():
            chart_title(f"Drought map if rain is {pct}% of normal", f"Window: {window}")
            draw_cat_map(sc, "cdi2_scn")

        l, r = st.columns(2)
        with l:
            with panel():
                chart_title("How fast drought grows as rain falls", "Districts in drought for every rainfall level. The dot is your choice.")
                grid = list(range(30, 155, 5))
                counts = [int((su.scenario_cdi2(su.scenario_spi(sc, p), vci) <= du.DROUGHT).sum()) for p in grid]
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=grid, y=counts, mode="lines", line=dict(color=CORAL, width=3, shape="spline"),
                                         fill="tozeroy", fillcolor="rgba(255,107,107,0.18)", name="Districts in drought",
                                         hovertemplate="%{x}% of normal rain: %{y} districts<extra></extra>"))
                fig.add_trace(go.Scatter(x=[pct], y=[n_scn], mode="markers", name="Your scenario",
                                         marker=dict(size=16, color=INDIGO, line=dict(color="white", width=3))))
                fig.add_vline(x=100, line_dash="dot", line_color=MUTED, line_width=1)
                fig.update_xaxes(title="Rain as % of normal", ticksuffix="%")
                fig.update_yaxes(title="Districts in drought")
                show(fig, height=330, margin=dict(l=0, r=10, t=50, b=0))
        with r:
            with panel():
                chart_title("States most affected", "Share of each state's districts in drought under this scenario.")
                top = by_state.head(10).sort_values("pct")
                fig = go.Figure(go.Bar(x=top["pct"].tolist(), y=top["state"].tolist(), orientation="h",
                                       marker=dict(color=top["pct"].tolist(), colorscale=SEQUENTIAL, cmin=0, cmax=100),
                                       text=[f"{v:.0f}%" for v in top["pct"]], textposition="outside",
                                       hovertemplate="%{y}: %{x:.0f}%<extra></extra>"))
                fig.update_xaxes(range=[0, 115], title="")
                show(fig, height=330, margin=dict(l=0, r=30, t=10, b=0))
        say("How it is worked out: each district's 3-month rainfall total is set to the chosen % of its own normal, turned "
            "into an SPI-3 with the same gamma fit as the main index, and averaged with its latest vegetation signal "
            "(held fixed, because plants react more slowly than rain). Real outcomes will vary.", "warn")
        st.download_button("Download this scenario (CSV)",
                           to_csv_bytes(sc[["state", "district", "spi_scn", "cdi2_scn", "category"]].round(3)),
                           file_name=f"scenario_{pct}pct_rain.csv", mime="text/csv")

# ================================================================== 4. Can we trust it?
elif page == PAGES[4]:
    skill = load_csv("horizon_skill.csv")
    comp = load_csv("model_comparison.csv")
    rel = load_csv("calibration_reliability.csv")
    cards = []
    if comp is not None:
        best = comp.sort_values("RMSE").iloc[0]
        pers = comp.loc[comp["Model"] == "Persistence", "RMSE"]
        sub = (f"{(1 - best['RMSE'] / pers.iloc[0]) * 100:.0f}% lower error than repeating this month"
               if len(pers) else "lowest error on unseen years")
        cards.append(("Best model error (RMSE)", f"{best['RMSE']:.2f}", sub, "good"))
    if skill is not None and len(skill):
        s1 = skill.sort_values("horizon_months").iloc[0]
        cards.append(("Better than 'normal', 1 month", f"{s1['vs_zero_pct']:.0f}%", "falls to about zero by 3 months", "cool"))
    cards.append(("Our honest limit", "~1 month", "beyond that it is mostly climatology", "warn"))
    kpis(cards)
    say("We tested the forecast three ways. Pick a lens below.")
    lens = st.radio("Lens", ["How far ahead?", "Are the probabilities honest?", "Which model is best?"],
                    horizontal=True, label_visibility="collapsed")

    if lens == "How far ahead?":
        if skill is None:
            st.info("Run `python forecast_multi_horizon.py` to create data/horizon_skill.csv.")
        else:
            sk = skill.sort_values("horizon_months")
            a, b = st.columns(2)
            with a:
                with panel():
                    chart_title("How much better than guessing 'normal'", "Teal bars beat the 'normal' guess; red bars do not.")
                    v = sk["vs_zero_pct"].tolist()
                    fig = go.Figure(go.Bar(x=[f"{int(h)} mo" for h in sk["horizon_months"]], y=v,
                                           marker_color=[TEAL if x > 0 else CORAL for x in v],
                                           text=[f"{x:.1f}%" for x in v], textposition="outside",
                                           hovertemplate="%{x} ahead: %{y:.1f}% better<extra></extra>"))
                    fig.add_hline(y=0, line_color=INK, line_width=1)
                    fig.update_yaxes(title="% lower error than 'normal'")
                    show(fig, height=360, margin=dict(l=0, r=10, t=20, b=0))
            with b:
                with panel():
                    chart_title("Forecast error by months ahead", "Lower is better. The gap closes as we look further ahead.")
                    fig = go.Figure()
                    for col, name, colr, dash in [("ridge_rmse", "Model", INDIGO, "solid"), ("zero_rmse", "Always 'normal'", "#94A3B8", "dash"),
                                                  ("persistence_rmse", "Repeat this month", AMBER, "dot")]:
                        fig.add_trace(go.Scatter(x=sk["horizon_months"], y=sk[col], mode="lines+markers", name=name,
                                                 line=dict(color=colr, width=3, dash=dash), marker=dict(size=9, line=dict(color="white", width=1.5))))
                    fig.update_xaxes(title="Months ahead", dtick=1)
                    fig.update_yaxes(title="Error (RMSE)")
                    show(fig, height=360, margin=dict(l=0, r=10, t=50, b=0))
            say("The model clearly wins at one month, then slides back to the 'normal' line. We report this limit instead of hiding it.", "warn")
            with st.expander("Go deeper: the numbers and the outlook at each lead time"):
                tbl = skill[["horizon_months", "ridge_r2", "vs_zero_pct"]].round(3)
                tbl.columns = ["Months ahead", "R2", "Better than 'normal' by (%)"]
                st.dataframe(tbl, hide_index=True)
                fmh = load_csv("forecast_multi_horizon.csv")
                if fmh is not None:
                    h = st.radio("Months ahead", sorted(fmh["horizon_months"].unique()), horizontal=True)
                    fh = fmh[fmh["horizon_months"] == h]
                    if h >= 3:
                        st.warning("At this lead time the model has no skill over climatology. Treat it as a baseline, not a forecast.")
                    draw_map(fh.assign(chance_pct=(fh["prob_drought"] * 100).round(0)), "chance_pct", SEQUENTIAL, rng=(0, 100),
                             label="Chance of drought (%)", hover={"state": True, "forecast_cdi2": ":.2f"}, height=480)

    elif lens == "Are the probabilities honest?":
        if rel is None:
            st.info("Run `python calibration_check.py` to create data/calibration_reliability.csv.")
        else:
            with panel():
                chart_title("Reliability: stated chance versus reality",
                            "Bigger bubbles = more cases. Bubbles on the dashed line mean the chance we state matches what happens.")
                nmax = max(float(rel["n"].max()), 1.0)
                sizes = (12 + 30 * np.sqrt(rel["n"] / nmax)).tolist()
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Perfect", line=dict(dash="dash", color="#94A3B8")))
                fig.add_trace(go.Scatter(x=(rel["forecast_prob"] * 100).tolist(), y=(rel["observed_freq"] * 100).tolist(),
                                         mode="lines+markers", name="This model", line=dict(color=CORAL, width=2.5),
                                         marker=dict(size=sizes, color=CORAL, opacity=0.85, line=dict(color="white", width=2)),
                                         customdata=rel["n"].tolist(),
                                         hovertemplate="We said %{x:.0f}%, it happened %{y:.0f}% of the time<br>%{customdata} cases<extra></extra>"))
                fig.update_xaxes(title="Forecast chance of drought (%)", range=[0, 100])
                fig.update_yaxes(title="How often it really happened (%)", range=[0, 100])
                show(fig, height=440, margin=dict(l=0, r=10, t=50, b=0))
            say("Each year was forecast using only earlier years, so this is an honest test, not a fit to the past.")
            with st.expander("Go deeper: the table behind the chart"):
                st.dataframe(rel[["forecast_prob", "observed_freq", "n"]].assign(
                    forecast_prob=lambda d: (d["forecast_prob"] * 100).round(1),
                    observed_freq=lambda d: (d["observed_freq"] * 100).round(1)).rename(
                    columns={"forecast_prob": "Forecast %", "observed_freq": "Observed %", "n": "Cases"}), hide_index=True)

    else:
        pred = load_predictions()
        if comp is None:
            st.info("Run `python compare_models.py` to create data/model_comparison.csv.")
        else:
            cm = comp.sort_values("RMSE", ascending=False)
            best_name = comp.sort_values("RMSE").iloc[0]["Model"]
            colors = ["#CBD5E1" if m in du.BASELINES else (TEAL if m == best_name else INDIGO) for m in cm["Model"]]
            with panel():
                chart_title("Test error by model", "Lower is better. Grey = simple baselines, teal = best model.")
                fig = go.Figure(go.Bar(x=cm["RMSE"].tolist(), y=cm["Model"].tolist(), orientation="h", marker_color=colors,
                                       text=[f"{v:.3f}" for v in cm["RMSE"]], textposition="outside",
                                       hovertemplate="%{y}: RMSE %{x:.3f}<extra></extra>"))
                fig.update_xaxes(range=[0, float(cm["RMSE"].max()) * 1.15], title="RMSE")
                show(fig, height=380, margin=dict(l=0, r=40, t=10, b=0))
            say("Every real model beats the two baselines, but they are statistically tied with each other. "
                "A simple model is as good as a deep one, so we use the simple one.")
        sig = load_csv("significance_results.csv")
        shap_df = load_csv("shap_feature_importance.csv")
        if sig is not None:
            with st.expander("Go deeper: are the differences real? (block bootstrap)"):
                st.dataframe(sig, hide_index=True)
        if shap_df is not None:
            with st.expander("Go deeper: what the models pay attention to (SHAP)"):
                sh = shap_df.sort_values("mean_abs_shap").tail(12)
                fig = go.Figure(go.Bar(x=sh["mean_abs_shap"].tolist(), y=sh["feature"].tolist(), orientation="h",
                                       marker=dict(color=sh["mean_abs_shap"].tolist(), colorscale=[[0, "#C4B5FD"], [1, INDIGO]])))
                fig.update_xaxes(title="Mean |SHAP|")
                show(fig, height=410, margin=dict(l=0, r=10, t=10, b=0))
                st.caption("_lag1, _lag2, _lag3 are values from 1, 2 and 3 months earlier. GWSI_known says whether groundwater was measured.")
        if pred is not None:
            cols = du.model_columns(pred)
            with st.expander("Go deeper: predicted versus actual, and where the model struggles"):
                st.caption("Uses the district chosen on the My district screen.")
                d_id = None
                if "d_state" in st.session_state and "d_district" in st.session_state:
                    m = view[(view["state"] == st.session_state["d_state"]) & (view["district"] == st.session_state["d_district"])]
                    d_id = m["district_id"].iloc[0] if len(m) else None
                dp = pred[pred["district_id"] == d_id] if d_id else pred.iloc[0:0]
                shown = st.multiselect("Models to show", cols, default=[c for c in ["Persistence", "Ridge"] if c in cols])
                if len(dp):
                    long = dp.melt(id_vars="date", value_vars=["Actual"] + shown, var_name="series", value_name="CDI2")
                    fig = px.line(long, x="date", y="CDI2", color="series", labels={"date": ""}, color_discrete_map={"Actual": INK})
                    fig.update_traces(selector=dict(name="Actual"), line=dict(width=3.5))
                    show(fig, height=360, margin=dict(l=0, r=10, t=50, b=0))
                else:
                    st.info("Pick a district on the My district screen first.")
                ref = "Ridge" if "Ridge" in cols else cols[0]
                e1, e2 = st.columns(2)
                em = du.error_by_month(pred, ref)
                fig = go.Figure(go.Bar(x=[MONTHS[int(m) - 1] for m in em["month"]], y=em["RMSE"].tolist(),
                                       marker=dict(color=em["RMSE"].tolist(), colorscale=[[0, "#FDE68A"], [1, CORAL]])))
                with e1:
                    chart_title(f"{ref}: error by month")
                    show(fig, height=320, margin=dict(l=0, r=10, t=20, b=0))
                e2.markdown(f"**{ref}: the 10 hardest states (RMSE)**")
                e2.dataframe(du.error_by_state(pred, ref).head(10).round(3), hide_index=True)

# ================================================================== 5. How it works
else:
    say("Three signals answer three different questions. We combine them into one number per district per month, then forecast it.")
    st.markdown(
        '<div class="steps">'
        '<div class="step s1"><b>1. Collect</b><span>Satellites and records: rainfall, plants, climate, groundwater.</span></div>'
        '<div class="step s2"><b>2. Score</b><span>Compare each month with that district\'s own normal.</span></div>'
        '<div class="step s3"><b>3. Combine</b><span>One index per district per month (CDI2).</span></div>'
        '<div class="step s4"><b>4. Forecast</b><span>Look ahead with a range and a chance of drought.</span></div>'
        '<div class="step s5"><b>5. Show</b><span>Maps, charts, what-if and alerts.</span></div>'
        '</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cards">'
        '<div class="card"><div class="ico">🌧️</div><h4>Rainfall (SPI-3)</h4><p>Is the last 3 months wetter or drier than usual for this district? Source: CHIRPS satellite rainfall.</p></div>'
        '<div class="card"><div class="ico">🌱</div><h4>Vegetation (VCI)</h4><p>Are plants greener or browner than usual for this month? Source: MODIS NDVI at 1 km, detrended so slow greening is not mistaken for wet years.</p></div>'
        '<div class="card"><div class="ico">💧</div><h4>Groundwater (GWSI)</h4><p>Is the water table deeper than normal for the season? Where measured; records thin out after 2019.</p></div>'
        '<div class="card"><div class="ico">🔮</div><h4>Forecast</h4><p>A ridge regression on this month and the last three, trained to 2021 and tested 2022 onward. Ranges and chances come from real past errors.</p></div>'
        '</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cards">'
        '<div class="card"><h4>CDI2</h4><p>Rainfall plus vegetation. Exists for every district and month, so it is the forecast target.</p></div>'
        '<div class="card"><h4>CDI</h4><p>Adds groundwater wherever it is measured, so it is not available everywhere.</p></div>'
        '<div class="card"><h4>Drought means</h4><p>Index at or below -1.0. Severe is -1.5, extreme is -2.0.</p></div>'
        '</div>', unsafe_allow_html=True)
    st.markdown("### What it cannot tell us")
    st.markdown(
        '<div class="cards">'
        '<div class="card"><h4>Short horizon</h4><p>Skill is real at 1 month and fades by 3 months.</p></div>'
        '<div class="card"><h4>Groundwater gaps</h4><p>Measured mostly 2013 to 2019, almost none from 2022.</p></div>'
        '<div class="card"><h4>Climate drivers</h4><p>ENSO and ERA5 added no robust gain, even though summer ENSO and monsoon rain are linked (r about -0.6).</p></div>'
        '<div class="card"><h4>Deep learning</h4><p>LSTM and graph networks were not significantly better than the simple model.</p></div>'
        '</div>', unsafe_allow_html=True)
    with st.expander("Go deeper: groundwater coverage by year"):
        cov = du.coverage_by_year(df)
        no_gw = int((~df.groupby("district_id")["GWSI"].apply(lambda s: s.notna().any())).sum())
        fig = go.Figure(go.Bar(x=cov["year"].tolist(), y=cov["pct_rows_with_data"].tolist(),
                               marker=dict(color=cov["pct_rows_with_data"].tolist(), colorscale=[[0, "#E9E4F5"], [1, VIOLET]])))
        fig.update_yaxes(title="% of district-months with data", range=[0, 100])
        show(fig, height=300, margin=dict(l=0, r=10, t=10, b=0))
        st.caption(f"{no_gw} districts have no groundwater data at all. Districts created after 2011 are matched to 2011 boundaries.")
    st.caption("Data: CHIRPS rainfall, MODIS vegetation and ERA5-Land climate via Google Earth Engine; NOAA ENSO index; district groundwater records.")