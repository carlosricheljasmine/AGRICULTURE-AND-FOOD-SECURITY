import os
import sys

# Ensure project root is on sys.path for Streamlit Cloud
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.auth import init_db, login_user, register_user
from src.data_generator import generate_agri_data
from src.forecasting import forecast_series
from src.clustering import cluster_regions
from src.optimization import optimize_supply_allocation

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Agri-Food Security Decision Support", layout="wide")
init_db()

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False
if "username" not in st.session_state:
    st.session_state.username = ""

def render_auth():
    st.title("🌾 Agribusiness & Food Security Decision Support")
    st.markdown("Sign in or create an account to access forecasting, regional clustering, and supply-demand optimization.")
    
    tab_login, tab_reg = st.tabs(["Login", "Register"])
    with tab_login:
        with st.form("login_form"):
            user = st.text_input("Username")
            pwd = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In")
            if submitted:
                if login_user(user, pwd):
                    st.session_state.authenticated = True
                    st.session_state.username = user
                    st.rerun()
                else:
                    st.error("Invalid username or password.")
    with tab_reg:
        with st.form("register_form"):
            new_user = st.text_input("Choose Username")
            new_pwd = st.text_input("Choose Password", type="password")
            reg_submitted = st.form_submit_button("Create Account")
            if reg_submitted:
                if register_user(new_user, new_pwd):
                    st.success("Account created! Switch to the Login tab to sign in.")
                else:
                    st.error("Username already taken or invalid input.")

@st.cache_data
def load_data():
    data_path = os.path.join(ROOT_DIR, "data", "agri_supply_demand_data.csv")
    if not os.path.exists(data_path):
        return generate_agri_data(output_path=data_path)
    return pd.read_csv(data_path)

if not st.session_state.authenticated:
    render_auth()
    st.stop()

df = load_data()

st.sidebar.success(f"Logged in as **{st.session_state.username}**")
if st.sidebar.button("Logout"):
    st.session_state.authenticated = False
    st.session_state.username = ""
    st.rerun()

st.title("🌾 Crop Yield Forecasting & Agricultural Supply-Demand Decision Support")
st.markdown("Integrated Time-Series Forecasting, Regional Clustering, and Linear Programming Distribution Optimization.")

st.sidebar.header("Decision Parameters")
selected_crop = st.sidebar.selectbox("Select Commodity", df["crop"].unique())
selected_region = st.sidebar.selectbox("Select Target Region (Time-Series)", df["region"].unique())
forecast_horizon = st.sidebar.slider("Forecast Horizon (Months)", 6, 24, 12)
transport_rate = st.sidebar.slider("Transport Cost ($ / Ton-km)", 0.05, 0.50, 0.15, 0.01)

latest_date = df["date"].max()
latest_crop_df = df[(df["date"] == latest_date) & (df["crop"] == selected_crop)]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Regional Supply (Tons)", f"{latest_crop_df['net_supply_tons'].sum():,.0f}")
col2.metric("Total Regional Demand (Tons)", f"{latest_crop_df['demand_tons'].sum():,.0f}")
net_bal = latest_crop_df["surplus_deficit_tons"].sum()
col3.metric("Net National Balance (Tons)", f"{net_bal:,.0f}", delta="Surplus" if net_bal >= 0 else "Deficit")
col4.metric("Avg Yield (Tons / Ha)", f"{latest_crop_df['yield_t_ha'].mean():.2f}")

st.divider()

tab1, tab2, tab3 = st.tabs([
    "📈 1. Time-Series Supply & Demand Forecasting",
    "🗺️ 2. Agro-Ecological & Market Clustering",
    "🚚 3. Supply-Demand Logistics Optimization"
])

with tab1:
    st.subheader(f"{selected_crop} Supply vs. Demand Forecast — {selected_region}")
    hist_sup, fc_sup, sup_metrics = forecast_series(df, selected_region, selected_crop, "net_supply_tons", forecast_horizon)
    hist_dem, fc_dem, dem_metrics = forecast_series(df, selected_region, selected_crop, "demand_tons", forecast_horizon)
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Supply Backtest MAPE", f"{sup_metrics['MAPE (%)']}%")
    m2.metric("Supply Backtest RMSE", f"{sup_metrics['RMSE (Tons)']:,.0f} t")
    m3.metric("Demand Backtest MAPE", f"{dem_metrics['MAPE (%)']}%")
    m4.metric("Demand Backtest RMSE", f"{dem_metrics['RMSE (Tons)']:,.0f} t")
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist_sup["date"], y=hist_sup["net_supply_tons"], name="Historical Net Supply", line=dict(color="#2e7d32")))
    fig.add_trace(go.Scatter(x=fc_sup["date"], y=fc_sup["forecast"], name="Forecast Supply", line=dict(color="#2e7d32", dash="dash")))
    fig.add_trace(go.Scatter(x=hist_dem["date"], y=hist_dem["demand_tons"], name="Historical Demand", line=dict(color="#d32f2f")))
    fig.add_trace(go.Scatter(x=fc_dem["date"], y=fc_dem["forecast"], name="Forecast Demand", line=dict(color="#d32f2f", dash="dash")))
    fig.update_layout(height=420, xaxis_title="Date", yaxis_title="Metric Tons", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader(f"Regional Production & Deficit Clustering ({selected_crop})")
    cluster_df, sil_score = cluster_regions(df, selected_crop, n_clusters=3)
    st.caption(f"K-Means Clustering Silhouette Score: **{sil_score}**")
    
    c_left, c_right = st.columns([1.2, 1])
    with c_left:
        fig_cluster = px.scatter(
            cluster_df,
            x="yield_t_ha",
            y="surplus_deficit_tons",
            size="demand_tons",
            color="cluster_label",
            text="region",
            title="Yield Efficiency vs. Net Surplus/Deficit by Region",
            labels={"yield_t_ha": "Mean Yield (Tons/Ha)", "surplus_deficit_tons": "Avg Monthly Balance (Tons)"}
        )
        fig_cluster.update_traces(textposition="top center")
        st.plotly_chart(fig_cluster, use_container_width=True)
    with c_right:
        st.dataframe(cluster_df[["region", "cluster_label", "yield_t_ha", "net_supply_tons", "demand_tons", "surplus_deficit_tons"]], use_container_width=True)

with tab3:
    st.subheader(f"Optimal Inter-Regional Redistribution Plan ({latest_date} — {selected_crop})")
    routes_df, opt_summary = optimize_supply_allocation(latest_crop_df, transport_cost_per_ton_km=transport_rate)
    
    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Allocated Relief Volume", f"{opt_summary['total_shipped_tons']:,.1f} t")
    o2.metric("Total Transport Cost", f"${opt_summary['total_logistics_cost']:,.2f}")
    o3.metric("Deficit Fulfillment Rate", f"{opt_summary['fulfillment_rate_%']}%")
    o4.metric("Unmet Deficit", f"{opt_summary['unmet_deficit_tons']:,.1f} t")
    
    if not routes_df.empty:
        st.dataframe(routes_df, use_container_width=True)
    else:
        st.info("No inter-regional transfers required or no surplus available for redistribution.")
