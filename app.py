import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from src.forecasting import forecast_yield
from src.clustering import cluster_regions
from src.optimization import supply_demand_summary

st.set_page_config(page_title="AgriFood Decision Support", page_icon="🌾", layout="wide")
st.title("🌾 Crop Yield Forecasting & Agricultural Supply-Demand Dashboard")
st.caption("Research prototype: time-series forecasting, regional clustering, and supply-demand decision support.")

DATA_PATH = Path(__file__).parent / "data" / "agriculture_data.csv"
df = pd.read_csv(DATA_PATH)

with st.sidebar:
    st.header("Dashboard filters")
    crops = sorted(df["crop"].unique())
    crop = st.selectbox("Crop", crops)
    regions = sorted(df["region"].unique())
    selected_regions = st.multiselect("Regions", regions, default=regions)
    horizon = st.slider("Forecast horizon (years)", 1, 5, 3)

filtered = df[(df.crop == crop) & (df.region.isin(selected_regions))]
if filtered.empty:
    st.warning("Choose at least one region.")
    st.stop()

latest = filtered.sort_values("year").iloc[-1]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Selected crop", crop)
c2.metric("Latest average yield", f"{filtered.groupby('year').yield_t_ha.mean().iloc[-1]:.2f} t/ha")
c3.metric("Regions selected", len(selected_regions))
c4.metric("Forecast horizon", f"{horizon} year(s)")

st.subheader("Historical crop yield")
hist = filtered.groupby("year", as_index=False).yield_t_ha.mean()
st.plotly_chart(px.line(hist, x="year", y="yield_t_ha", markers=True,
                        labels={"yield_t_ha":"Yield (tonnes/hectare)", "year":"Year"},
                        title=f"{crop}: average historical yield"), use_container_width=True)

st.subheader("Yield forecast")
forecast = forecast_yield(hist, horizon)
st.dataframe(forecast.round(2), use_container_width=True)
plot_data = pd.concat([hist.assign(type="Historical"),
                       forecast.rename(columns={"forecast_yield":"yield_t_ha"}).assign(type="Forecast")])
st.plotly_chart(px.line(plot_data, x="year", y="yield_t_ha", color="type", markers=True,
                        labels={"yield_t_ha":"Yield (tonnes/hectare)"}),
                use_container_width=True)

st.subheader("Regional production and supply-demand position")
summary = supply_demand_summary(filtered)
st.dataframe(summary.round(2), use_container_width=True)
st.plotly_chart(px.bar(summary, x="region", y=["production_tons","demand_tons"],
                        barmode="group", title=f"{crop}: estimated production vs demand"),
                use_container_width=True)

st.subheader("Regional clustering")
clustered = cluster_regions(filtered)
st.dataframe(clustered.round(2), use_container_width=True)
st.plotly_chart(px.scatter(clustered, x="avg_yield", y="surplus_deficit_tons",
                           color=clustered["cluster"].astype(str), hover_name="region",
                           title="Regional clusters: yield vs. supply-demand balance"),
                use_container_width=True)

st.info("Decision-support use: prioritize monitoring in low-yield/deficit regions, review storage and transport capacity in surplus regions, and validate forecasts with current field data.")
st.caption("This is a research prototype using illustrative sample data, not an official agricultural forecast.")
