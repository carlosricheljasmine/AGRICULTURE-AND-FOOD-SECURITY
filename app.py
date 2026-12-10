import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
from src.auth import init_db, login_user, register_user
from src.forecasting import compare_forecasts, forecast_with_interval
from src.optimization import optimize_distribution
from src.analytics import regional_clusters

st.set_page_config(page_title="Agri-Food Decision Support", page_icon="🌾", layout="wide")
init_db()
if "user" not in st.session_state: st.session_state.user = None

def login_screen():
    st.title("🌾 Agri-Food Security Decision Support")
    st.caption("Sign in or create an account to access the research dashboard.")
    a,b=st.columns(2)
    with a:
        st.subheader("Sign in")
        with st.form("login_form"):
            username=st.text_input("Username")
            password=st.text_input("Password",type="password")
            submitted=st.form_submit_button("Login")
        if submitted:
            user=login_user(username,password)
            if user:
                st.session_state.user=user; st.rerun()
            else: st.error("Invalid username or password.")
    with b:
        st.subheader("Create account")
        with st.form("register_form"):
            new_user=st.text_input("New username")
            new_pass=st.text_input("New password",type="password")
            confirm=st.text_input("Confirm password",type="password")
            create=st.form_submit_button("Register")
        if create:
            if len(new_pass)<8: st.error("Use a password with at least 8 characters.")
            elif new_pass!=confirm: st.error("Passwords do not match.")
            else:
                ok,msg=register_user(new_user,new_pass)
                (st.success if ok else st.error)(msg)
    st.info("Accounts are stored locally in SQLite. This prototype is intended for local/demo use; add production security before public deployment.")

if not st.session_state.user:
    login_screen(); st.stop()

with st.sidebar:
    st.write(f"Signed in as **{st.session_state.user}**")
    if st.button("Log out"):
        st.session_state.user=None; st.rerun()
    st.divider()
    st.header("Dashboard filters")
    data_path=Path(__file__).parent/"data"/"agriculture_data.csv"
    data=pd.read_csv(data_path)
    crop=st.selectbox("Crop",sorted(data.crop.unique()))
    chosen=st.multiselect("Regions",sorted(data.region.unique()),default=sorted(data.region.unique()))
    horizon=st.slider("Forecast horizon (years)",1,5,3)

st.title("🌾 Crop Yield Forecasting & Supply-Demand Optimization")
st.caption("Advanced research prototype | Time-series models • clustering • constrained distribution")
d=data[(data.crop==crop)&(data.region.isin(chosen))].copy()
if d.empty: st.warning("Select at least one region."); st.stop()

c1,c2,c3,c4=st.columns(4)
c1.metric("Crop",crop)
c2.metric("Latest average yield",f"{d.groupby('year').yield_t_ha.mean().iloc[-1]:.2f} t/ha")
c3.metric("Regions",len(chosen))
c4.metric("Forecast horizon",f"{horizon} years")

st.subheader("1. Historical yield and environmental drivers")
annual=d.groupby("year",as_index=False).agg(yield_t_ha=("yield_t_ha","mean"),rainfall_mm=("rainfall_mm","mean"),
    temperature_c=("temperature_c","mean"),soil_ph=("soil_ph","mean"),fertilizer_kg_ha=("fertilizer_kg_ha","mean"),
    planted_area_ha=("planted_area_ha","mean"))
st.plotly_chart(px.line(annual,x="year",y="yield_t_ha",markers=True,title=f"{crop} average yield trend"),use_container_width=True)
st.dataframe(annual.round(2),use_container_width=True)

st.subheader("2. Forecast model comparison")
models=compare_forecasts(annual[["year","yield_t_ha"]])
st.dataframe(models.round(3),use_container_width=True)
model=st.selectbox("Forecast model",["Exponential Smoothing","ARIMA","Random Forest","Linear Trend"])
forecast=forecast_with_interval(annual[["year","yield_t_ha"]],horizon,model)
st.plotly_chart(px.line(pd.concat([annual[["year","yield_t_ha"]].assign(type="Historical"),
    forecast.rename(columns={"forecast_yield":"yield_t_ha"})[["year","yield_t_ha"]].assign(type="Forecast")]),
    x="year",y="yield_t_ha",color="type",markers=True,title=f"{model} forecast"),use_container_width=True)
st.dataframe(forecast.round(3),use_container_width=True)
st.caption("Intervals are approximate residual-based prediction bands, not guaranteed statistical confidence intervals.")

st.subheader("3. Regional clustering")
clusters=regional_clusters(d)
st.dataframe(clusters.round(2),use_container_width=True)
st.plotly_chart(px.scatter(clusters,x="avg_yield",y="surplus_deficit_tons",color=clusters.cluster.astype(str),
    hover_name="region",title="Regional groups by yield and supply-demand balance"),use_container_width=True)

st.subheader("4. Supply-demand distribution optimization")
st.write("Allocate available surplus from supplying regions to deficit regions while respecting supply, demand, transport cost, and storage limits.")
transport_cost=st.slider("Transport cost multiplier",0.5,3.0,1.0,0.1)
optimized=optimize_distribution(d,transport_cost)
st.dataframe(optimized["shipments"].round(2),use_container_width=True)
m1,m2,m3=st.columns(3)
m1.metric("Estimated transport cost",f"{optimized['total_cost']:,.2f}")
m2.metric("Demand served",f"{optimized['demand_served']:,.1f} tons")
m3.metric("Unmet demand",f"{optimized['unmet_demand']:,.1f} tons")
st.caption("The optimization is a linear-programming allocation prototype. It does not model road networks, spoilage, contracts, or time windows.")

st.subheader("5. Download filtered research data")
st.download_button("Download filtered CSV",d.to_csv(index=False).encode("utf-8"),file_name="filtered_agriculture_data.csv",mime="text/csv")
st.info("Research note: all bundled observations are synthetic demonstration data. Replace with verified farm, weather, soil, price, storage, and demand records before drawing real-world conclusions.")
