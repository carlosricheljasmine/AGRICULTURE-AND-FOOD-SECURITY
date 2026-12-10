import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def cluster_regions(df: pd.DataFrame, crop: str, n_clusters: int = 3):
    """
    Clusters regions into supply-demand & agro-ecological archetypes:
    e.g., High-Surplus Breadbasket, Balanced Producer, High-Deficit Consumption Hub.
    """
    sub = df[df["crop"] == crop].copy()
    agg = sub.groupby(["region", "lat", "lon"], as_index=False).agg({
        "yield_t_ha": "mean",
        "rainfall_mm": "mean",
        "soil_index": "mean",
        "net_supply_tons": "mean",
        "demand_tons": "mean",
        "surplus_deficit_tons": "mean"
    })
    
    features = ["yield_t_ha", "rainfall_mm", "soil_index", "surplus_deficit_tons"]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(agg[features])
    
    k = min(n_clusters, len(agg) - 1)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    agg["cluster_id"] = kmeans.fit_predict(X_scaled)
    
    sil_score = silhouette_score(X_scaled, agg["cluster_id"]) if k > 1 else 0.0
    
    # Assign interpretable semantic labels based on average surplus/deficit
    cluster_means = agg.groupby("cluster_id")["surplus_deficit_tons"].mean().sort_values(ascending=False)
    label_map = {}
    archetypes = ["Surplus Breadbasket", "Balanced Agro-Zone", "Deficit Consumption Hub"]
    for idx, cid in enumerate(cluster_means.index):
        label_map[cid] = archetypes[idx] if idx < len(archetypes) else f"Zone {idx+1}"
        
    agg["cluster_label"] = agg["cluster_id"].map(label_map)
    return agg, round(sil_score, 3)
