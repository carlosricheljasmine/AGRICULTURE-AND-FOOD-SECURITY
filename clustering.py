import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def cluster_regions(data: pd.DataFrame, n_clusters: int = 3) -> pd.DataFrame:
    agg = data.groupby("region").agg(
        avg_yield=("yield_t_ha", "mean"),
        production_tons=("production_tons", "mean"),
        demand_tons=("demand_tons", "mean")
    ).reset_index()
    agg["surplus_deficit_tons"] = agg["production_tons"] - agg["demand_tons"]
    if len(agg) < 2:
        agg["cluster"] = 0
        return agg
    k = min(n_clusters, len(agg))
    features = agg[["avg_yield", "surplus_deficit_tons"]]
    scaled = StandardScaler().fit_transform(features)
    agg["cluster"] = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(scaled)
    return agg
