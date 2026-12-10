import numpy as np
import pandas as pd
from scipy.optimize import linprog

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0)**2
    return 2 * R * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

def optimize_supply_allocation(region_df: pd.DataFrame, transport_cost_per_ton_km: float = 0.15):
    """
    Solves a Linear Programming transportation problem to reallocate crop surplus
    from surplus regions to deficit regions at minimum logistics cost.
    """
    surplus_df = region_df[region_df["surplus_deficit_tons"] > 0].copy().reset_index(drop=True)
    deficit_df = region_df[region_df["surplus_deficit_tons"] < 0].copy().reset_index(drop=True)
    
    if surplus_df.empty or deficit_df.empty:
        return pd.DataFrame(), {"total_shipped_tons": 0, "total_logistics_cost": 0, "unmet_deficit_tons": 0}
        
    n_s = len(surplus_df)
    n_d = len(deficit_df)
    
    supplies = surplus_df["surplus_deficit_tons"].values
    demands = np.abs(deficit_df["surplus_deficit_tons"].values)
    
    # Cost matrix C[i, j]
    cost_matrix = np.zeros((n_s, n_d))
    dist_matrix = np.zeros((n_s, n_d))
    for i in range(n_s):
        for j in range(n_d):
            d = haversine_km(
                surplus_df.loc[i, "lat"], surplus_df.loc[i, "lon"],
                deficit_df.loc[j, "lat"], deficit_df.loc[j, "lon"]
            )
            dist_matrix[i, j] = d
            cost_matrix[i, j] = d * transport_cost_per_ton_km
            
    # Maximize fulfilled demand while minimizing transport cost
    # Objective: min sum(c_ij * x_ij) - M * sum(x_ij) where M incentivizes fulfillment
    M = 10000.0
    c = (cost_matrix - M).flatten()
    
    # Inequality constraints:
    # 1. Outbound shipments from surplus region i <= supplies[i]
    A_ub = []
    b_ub = []
    for i in range(n_s):
        row = np.zeros((n_s, n_d))
        row[i, :] = 1.0
        A_ub.append(row.flatten())
        b_ub.append(supplies[i])
        
    # 2. Inbound shipments to deficit region j <= demands[j]
    for j in range(n_d):
        row = np.zeros((n_s, n_d))
        row[:, j] = 1.0
        A_ub.append(row.flatten())
        b_ub.append(demands[j])
        
    bounds = [(0, None) for _ in range(n_s * n_d)]
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
    
    x_opt = res.x.reshape((n_s, n_d))
    routes = []
    for i in range(n_s):
        for j in range(n_d):
            if x_opt[i, j] > 1.0:
                routes.append({
                    "Origin (Surplus)": surplus_df.loc[i, "region"],
                    "Destination (Deficit)": deficit_df.loc[j, "region"],
                    "Distance (km)": round(dist_matrix[i, j], 1),
                    "Allocated_Tons": round(x_opt[i, j], 1),
                    "Transport_Cost ($)": round(x_opt[i, j] * cost_matrix[i, j], 2)
                })
                
    routes_df = pd.DataFrame(routes)
    total_shipped = routes_df["Allocated_Tons"].sum() if not routes_df.empty else 0.0
    total_cost = routes_df["Transport_Cost ($)"].sum() if not routes_df.empty else 0.0
    unmet = max(0.0, demands.sum() - total_shipped)
    
    summary = {
        "total_shipped_tons": round(total_shipped, 1),
        "total_logistics_cost": round(total_cost, 2),
        "unmet_deficit_tons": round(unmet, 1),
        "fulfillment_rate_%": round((total_shipped / demands.sum()) * 100, 1) if demands.sum() > 0 else 100.0
    }
    return routes_df, summary
