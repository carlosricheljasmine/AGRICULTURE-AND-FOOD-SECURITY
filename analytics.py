import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def regional_clusters(data,n_clusters=3):
    out=data.groupby("region").agg(avg_yield=("yield_t_ha","mean"),
        production_tons=("production_tons","mean"),demand_tons=("demand_tons","mean"),
        rainfall_mm=("rainfall_mm","mean"),soil_ph=("soil_ph","mean"),
        fertilizer_kg_ha=("fertilizer_kg_ha","mean")).reset_index()
    out["surplus_deficit_tons"]=out.production_tons-out.demand_tons
    if len(out)<2: out["cluster"]=0; return out
    features=out[["avg_yield","surplus_deficit_tons"]]
    out["cluster"]=KMeans(n_clusters=min(n_clusters,len(out)),random_state=42,n_init=10).fit_predict(StandardScaler().fit_transform(features))
    return out
