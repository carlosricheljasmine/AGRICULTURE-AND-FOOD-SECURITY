import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.resolve()))
import pandas as pd
import plotly.express as px
import streamlit as st

from agrilib import data as D, decision as DS, models as M

st.set_page_config(page_title="Agri Supply-Demand DSS", page_icon="🌾", layout="wide")


@st.cache_data
def get_data(file):
    return D.load(file)


@st.cache_data
def run_backtest(df, col):
    return M.backtest(df, col)


# ---------- Sidebar ----------
st.sidebar.title("🌾 Agri DSS")
up = st.sidebar.file_uploader("Upload your CSV (optional)", type="csv")
try:
    raw = get_data(up)
except Exception as e:
    st.error(f"Data error: {e}\nRequired columns: {D.REQUIRED}")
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
    c[3].metric("Missing cells", int(df[D.REQUIRED].isna().sum().sum()))
    st.dataframe(df[D.REQUIRED].describe().T.round(2), width="stretch")
    var = st.selectbox("Distribution of", ["yield_mt_ha", "production_mt", "rainfall_mm",
                                           "farmgate_price_php_kg", "consumption_mt"])
    st.plotly_chart(px.histogram(df, x=var, color="province", nbins=40), width="stretch")
    st.write("Missing values per column"); st.dataframe(df[D.REQUIRED].isna().sum().to_frame("missing").T)

# ---------- 2 Data mining ----------
with tabs[1]:
    st.subheader("Time-series forecasting: Holt-Winters vs seasonal-naive baseline")
    st.caption("Hold-out = last 8 quarters per province.")
    bt = run_backtest(df, "production_mt")
    st.dataframe(bt.groupby("model")[["MAE", "RMSE", "MAPE_%"]].mean().round(2), width="stretch")
    st.plotly_chart(px.box(bt, x="model", y="MAPE_%", points="all", hover_name="province"),
                    width="stretch")
    st.subheader("K-Means clustering of provinces")
    feat = M.province_features(df)
    clus, sil, k = M.cluster(feat, None if k_manual.__class__ is str else k_manual)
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
        fc = M.forecast_all(g, metric, horizon)
        fig.add_scatter(x=fc.date, y=fc[metric], name="Forecast", line=dict(dash="dash"))
    st.plotly_chart(fig, width="stretch")
    st.plotly_chart(px.scatter(df, x="rainfall_mm", y="yield_mt_ha", color="province",
                               trendline="ols" if False else None), width="stretch")
    st.plotly_chart(px.imshow(df[D.REQUIRED[2:] + ["yield_mt_ha"]].corr().round(2), text_auto=True,
                              title="Correlation matrix"), width="stretch")

# ---------- 4 Insights ----------
sd = M.supply_demand(df, horizon, tol)
dec = DS.build(sd, clus)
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
    md = DS.report_md(horizon, bt, dec)
    st.markdown(md)
    st.download_button("⬇ Report (Markdown)", md, "agri_dss_report.md")
    st.download_button("⬇ Decision table (CSV)", dec.round(3).to_csv().encode(), "decision_table.csv")
