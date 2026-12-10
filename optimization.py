import pandas as pd

def supply_demand_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Aggregate estimated production and demand by region."""
    result = data.groupby("region").agg(
        production_tons=("production_tons", "mean"),
        demand_tons=("demand_tons", "mean")
    ).reset_index()
    result["surplus_deficit_tons"] = result["production_tons"] - result["demand_tons"]
    result["status"] = result["surplus_deficit_tons"].apply(
        lambda x: "Surplus" if x > 0 else ("Deficit" if x < 0 else "Balanced")
    )
    return result
