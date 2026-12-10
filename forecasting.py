import numpy as np
import pandas as pd

def forecast_yield(history: pd.DataFrame, horizon: int = 3) -> pd.DataFrame:
    """Forecast yield with a linear trend baseline; returns point forecasts."""
    data = history[["year", "yield_t_ha"]].dropna().sort_values("year")
    if len(data) < 2:
        raise ValueError("At least two annual observations are required.")
    x = data["year"].to_numpy(dtype=float)
    y = data["yield_t_ha"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    years = np.arange(int(x.max()) + 1, int(x.max()) + horizon + 1)
    values = np.maximum(0, slope * years + intercept)
    return pd.DataFrame({"year": years, "forecast_yield": values})
