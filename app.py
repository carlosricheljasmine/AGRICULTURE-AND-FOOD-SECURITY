import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

# ===== data =====

REQUIRED = ["province", "year", "quarter", "area_harvested_ha", "production_mt",
            "rainfall_mm", "farmgate_price_php_kg", "consumption_mt"]

# province: (base yield mt/ha, base area ha/qtr, mean rain mm/qtr, population)
_PROV = {
    "Nueva Ecija": (4.6, 60000, 300, 2.3e6), "Isabela": (4.3, 55000, 280, 1.7e6),
    "Pangasinan": (4.1, 50000, 320, 3.0e6), "Iloilo": (3.9, 40000, 350, 2.5e6),
    "Cotabato": (3.8, 38000, 310, 1.4e6), "Bulacan": (4.2, 22000, 290, 3.8e6),
    "Leyte": (3.4, 25000, 380, 1.9e6), "Davao del Sur": (3.7, 18000, 330, 2.2e6),
    "Ilocos Norte": (4.4, 12000, 220, 0.6e6), "Palawan": (3.2, 20000, 340, 1.1e6),
    "Camarines Sur": (3.3, 24000, 400, 2.1e6), "Bukidnon": (3.6, 16000, 300, 1.5e6),
}


def generate_sample(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    season = np.array([0.88, 1.12, 1.00, 0.97])  # Q1 dry .. Q2 wet harvest
    rows = []
    for p, (by, ba, rm, pop) in _PROV.items():
        vol = rng.uniform(0.03, 0.09)
        for t, (y, q) in enumerate((y, q) for y in range(2012, 2025) for q in range(1, 5)):
            rain = max(40, rm * (1.25 if q in (2, 3) else 0.75) + rng.normal(0, 40))
            yld = by * (1 + 0.012 * t / 4) * season[q - 1] * (1 + 0.0003 * (rain - rm)) \
                  * (1 + rng.normal(0, vol))
            area = ba * rng.uniform(0.9, 1.1) * (1.3 if q in (2, 4) else 0.7)
            prod = yld * area
            price = 17 + 0.35 * t / 4 - 2.5 * (yld / by - 1) + rng.normal(0, 0.6)
            cons = pop * 0.032 * (1.008 ** (t / 4)) * rng.uniform(0.97, 1.03)
            rows.append([p, y, q, round(area), round(prod), round(rain, 1),
                         round(price, 2), round(cons)])
    return pd.DataFrame(rows, columns=REQUIRED)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    df = df.copy()
    df["date"] = pd.PeriodIndex(df["year"].astype(str) + "Q" + df["quarter"].astype(str),
                                freq="Q").to_timestamp()
    df["yield_mt_ha"] = df["production_mt"] / df["area_harvested_ha"]
    return df.sort_values(["province", "date"]).reset_index(drop=True)


def load(file=None) -> pd.DataFrame:
    return prepare(pd.read_csv(file) if file is not None else generate_sample())



# ===== models =====

warnings.filterwarnings("ignore")
SP = 4  # quarterly seasonality


def hw_forecast(values, h: int) -> np.ndarray:
    m = ExponentialSmoothing(np.asarray(values, float), trend="add", damped_trend=True,
                             seasonal="add", seasonal_periods=SP).fit()
    return np.clip(m.forecast(h), 0, None)


def seasonal_naive(values, h: int) -> np.ndarray:
    v = np.asarray(values, float)
    return np.array([v[-SP + (i % SP)] for i in range(h)])


def metrics(actual, pred) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return {"MAE": np.mean(np.abs(a - p)), "RMSE": np.sqrt(np.mean((a - p) ** 2)),
            "MAPE_%": np.mean(np.abs((a - p) / a)) * 100}


def backtest(df: pd.DataFrame, col: str, test: int = 8) -> pd.DataFrame:
    """Hold out the last `test` quarters per province; compare HW to seasonal-naive."""
    out = []
    for prov, g in df.groupby("province"):
        v = g[col].to_numpy()
        tr, te = v[:-test], v[-test:]
        for name, f in (("Holt-Winters", hw_forecast), ("Seasonal Naive", seasonal_naive)):
            out.append({"province": prov, "model": name, **metrics(te, f(tr, test))})
    return pd.DataFrame(out)


def forecast_all(df: pd.DataFrame, col: str, h: int) -> pd.DataFrame:
    rows = []
    for prov, g in df.groupby("province"):
        last = g["date"].max()
        dates = pd.date_range(last + pd.offsets.QuarterBegin(startingMonth=1), periods=h, freq="QS")
        for d, v in zip(dates, hw_forecast(g[col].to_numpy(), h)):
            rows.append({"province": prov, "date": d, col: v})
    return pd.DataFrame(rows)


def province_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("province")
    f = pd.DataFrame({
        "avg_yield": g["yield_mt_ha"].mean(),
        "yield_cv": g["yield_mt_ha"].std() / g["yield_mt_ha"].mean(),
        "avg_price": g["farmgate_price_php_kg"].mean(),
        "avg_rainfall": g["rainfall_mm"].mean(),
        "self_sufficiency": g["production_mt"].sum() / g["consumption_mt"].sum(),
    })
    return f


def cluster(feat: pd.DataFrame, k: int | None = None, kmax: int = 6):
    X = StandardScaler().fit_transform(feat)
    scores = {kk: silhouette_score(X, KMeans(kk, n_init=10, random_state=42).fit_predict(X))
              for kk in range(2, min(kmax, len(feat) - 1) + 1)}
    k = k or max(scores, key=scores.get)
    labels = KMeans(k, n_init=10, random_state=42).fit_predict(X)
    out = feat.copy()
    out["cluster"] = [f"Cluster {l + 1}" for l in labels]
    return out, scores, k


def supply_demand(df: pd.DataFrame, h: int, tol: float = 0.10) -> pd.DataFrame:
    p = forecast_all(df, "production_mt", h).groupby("province")["production_mt"].sum()
    c = forecast_all(df, "consumption_mt", h).groupby("province")["consumption_mt"].sum()
    r = pd.DataFrame({"forecast_production_mt": p, "forecast_demand_mt": c})
    r["balance_mt"] = r.forecast_production_mt - r.forecast_demand_mt
    r["balance_ratio"] = r.balance_mt / r.forecast_demand_mt
    r["status"] = np.where(r.balance_ratio > tol, "Surplus",
                           np.where(r.balance_ratio < -tol, "Deficit", "Balanced"))
    return r

# ===== decision =====

ACTIONS = {
    "Deficit": "Plan inbound supply (NFA buffer release / inter-provincial transfer) and prioritise input support to raise yields.",
    "Surplus": "Plan outbound logistics/storage, link farmers to buyers, and monitor farmgate price floors.",
    "Balanced": "Maintain current production support; monitor monthly for drift.",
}


def build(sd: pd.DataFrame, clusters: pd.DataFrame) -> pd.DataFrame:
    d = sd.join(clusters[["cluster", "yield_cv", "avg_yield"]])
    deficit = (-d.balance_ratio).clip(lower=0)
    surplus = d.balance_ratio.clip(lower=0)
    cv = (d.yield_cv - d.yield_cv.min()) / (d.yield_cv.max() - d.yield_cv.min() + 1e-9)
    d["priority_score"] = (100 * (0.7 * deficit / (deficit.max() + 1e-9)
                                  + 0.2 * surplus / (surplus.max() + 1e-9) + 0.1 * cv)).round(1)
    d["recommended_action"] = d.status.map(ACTIONS)
    d.loc[d.yield_cv > d.yield_cv.quantile(0.75), "recommended_action"] += \
        " High yield volatility: consider crop insurance and irrigation review."
    return d.sort_values("priority_score", ascending=False)


def report_md(horizon: int, bt: pd.DataFrame, dec: pd.DataFrame) -> str:
    m = bt.groupby("model")["MAPE_%"].mean().round(2)
    lines = ["# Agricultural Supply-Demand Decision Report",
             f"\nForecast horizon: next {horizon} quarters\n",
             "## Model evaluation (mean MAPE %, hold-out)", m.to_string(),
             "\n## Priority provinces\n",
             dec[["status", "balance_mt", "priority_score", "cluster"]].round(2).to_markdown()
             if _has_tabulate() else dec[["status", "balance_mt", "priority_score", "cluster"]].round(2).to_string(),
             "\n## Recommended actions\n"]
    lines += [f"- **{p}** ({r.status}): {r.recommended_action}" for p, r in dec.iterrows()]
    lines.append("\n_Forecasts are model estimates, not observed results._")
    return "\n".join(lines)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False

# ===== app =====

st.set_page_config(page_title="Agri Supply-Demand DSS", page_icon="🌾", layout="wide")


@st.cache_data
def get_data(file):
    return load(file)


@st.cache_data
def run_backtest(df, col):
    return backtest(df, col)


# ---------- Sidebar ----------
st.sidebar.title("🌾 Agri DSS")
up = st.sidebar.file_uploader("Upload your CSV (optional)", type="csv")
try:
    raw = get_data(up)
except Exception as e:
    st.error(f"Data error: {e}\nRequired columns: {REQUIRED}")
    st.stop()
if up is None:
    st.sidebar.warning("Using SYNTHETIC sample data. Upload real PSA/DA data for actual findings.")

provs = st.sidebar.multiselect("Provinces", sorted(raw.province.unique()),
                               default=sorted(raw.province.unique()))
yr = st.sidebar.slider("Year range", int(raw.year.min()), int(raw.year.max()),
                       (int(raw.year.min()), int(raw.year.max())))
horizon = st.sidebar.slider("Forecast horizon (quarters)", 4, 12, 8)
k_manual = st.sidebar.selectbox("Clusters (k)", ["Auto (silhouette)", 2, 3, 4, 5])
tol = st.sidebar.slider("Balanced tolerance (±%)", 0, 25, 10) / 100

df = raw[raw.province.isin(provs) & raw.year.between(*yr)]
if df.province.nunique() < 3:
    st.warning("Select at least 3 provinces."); st.stop()

st.title("Crop Yield Forecasting & Agricultural Supply-Demand Decision Support")
tabs = st.tabs(["1 Data Exploration", "2 Data Mining", "3 Visualization",
                "4 Insights", "5 Decision Support", "6 Reporting"])

# ---------- 1 Exploration ----------
with tabs[0]:
    c = st.columns(4)
    c[0].metric("Records", f"{len(df):,}"); c[1].metric("Provinces", df.province.nunique())
    c[2].metric("Avg yield (mt/ha)", f"{df.yield_mt_ha.mean():.2f}")
    c[3].metric("Missing cells", int(df[REQUIRED].isna().sum().sum()))
    st.dataframe(df[REQUIRED].describe().T.round(2), width="stretch")
    var = st.selectbox("Distribution of", ["yield_mt_ha", "production_mt", "rainfall_mm",
                                           "farmgate_price_php_kg", "consumption_mt"])
    st.plotly_chart(px.histogram(df, x=var, color="province", nbins=40), width="stretch")
    st.write("Missing values per column"); st.dataframe(df[REQUIRED].isna().sum().to_frame("missing").T)

# ---------- 2 Data mining ----------
with tabs[1]:
    st.subheader("Time-series forecasting: Holt-Winters vs seasonal-naive baseline")
    st.caption("Hold-out = last 8 quarters per province.")
    bt = run_backtest(df, "production_mt")
    st.dataframe(bt.groupby("model")[["MAE", "RMSE", "MAPE_%"]].mean().round(2), width="stretch")
    st.plotly_chart(px.box(bt, x="model", y="MAPE_%", points="all", hover_name="province"),
                    width="stretch")
    st.subheader("K-Means clustering of provinces")
    feat = province_features(df)
    clus, sil, k = cluster(feat, None if k_manual.__class__ is str else k_manual)
    st.write(f"Selected k = **{k}**  |  silhouette = **{sil.get(k, float('nan')):.3f}**")
    st.plotly_chart(px.line(x=list(sil), y=list(sil.values()), markers=True,
                            labels={"x": "k", "y": "silhouette"}), width="stretch")
    st.dataframe(clus.groupby("cluster").mean(numeric_only=True).round(2), width="stretch")

# ---------- 3 Visualization ----------
with tabs[2]:
    p = st.selectbox("Drill down: province", sorted(df.province.unique()))
    metric = st.radio("Metric", ["production_mt", "yield_mt_ha", "farmgate_price_php_kg",
                                 "consumption_mt"], horizontal=True)
    g = df[df.province == p]
    fig = px.line(g, x="date", y=metric, title=f"{p}: history")
    if metric in ("production_mt", "consumption_mt"):
        fc = forecast_all(g, metric, horizon)
        fig.add_scatter(x=fc.date, y=fc[metric], name="Forecast", line=dict(dash="dash"))
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(px.scatter(df, x="rainfall_mm", y="yield_mt_ha", color="province",
                               trendline="ols" if False else None), width="stretch")
    st.plotly_chart(px.imshow(df[REQUIRED[2:] + ["yield_mt_ha"]].corr().round(2), text_auto=True,
                              title="Correlation matrix"), width="stretch")

# ---------- 4 Insights ----------
sd = supply_demand(df, horizon, tol)
dec = build(sd, clus)
with tabs[3]:
    best = bt.groupby("model")["MAPE_%"].mean()
    st.info(f"Holt-Winters mean MAPE **{best['Holt-Winters']:.1f}%** vs seasonal-naive "
            f"**{best['Seasonal Naive']:.1f}%** on the hold-out period.")
    n = sd.status.value_counts()
    st.write(f"Over the next {horizon} quarters the model projects "
             f"**{n.get('Deficit', 0)} deficit**, **{n.get('Surplus', 0)} surplus**, and "
             f"**{n.get('Balanced', 0)} balanced** provinces.")
    for cl, g in clus.groupby("cluster"):
        st.write(f"**{cl}** ({len(g)} provinces): avg yield {g.avg_yield.mean():.2f} mt/ha, "
                 f"volatility CV {g.yield_cv.mean():.2f}, self-sufficiency {g.self_sufficiency.mean():.2f}x "
                 f"→ {', '.join(g.index)}")
    st.caption("Findings are model outputs on the loaded data; on sample data they are illustrative only.")

# ---------- 5 Decision support ----------
with tabs[4]:
    st.plotly_chart(px.bar(dec.reset_index(), x="province", y="balance_mt", color="status",
                           color_discrete_map={"Deficit": "#C62828", "Surplus": "#2E7D32",
                                               "Balanced": "#F9A825"},
                           title="Forecast supply-demand balance (mt)"), width="stretch")
    st.dataframe(dec[["status", "balance_mt", "priority_score", "cluster", "recommended_action"]]
                 .round(2), width="stretch")

# ---------- 6 Reporting ----------
with tabs[5]:
    md = report_md(horizon, bt, dec)
    st.markdown(md)
    st.download_button("⬇ Report (Markdown)", md, "agri_dss_report.md")
    st.download_button("⬇ Decision table (CSV)", dec.round(3).to_csv().encode(), "decision_table.csv")
