"""Time-series forecasting (Holt-Winters vs seasonal-naive) and K-Means clustering."""
import warnings
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")
SP = 4  # quarterly seasonality


def hw_forecast(values, h: int) -> np.ndarray:
    m = ExponentialSmoothing(np.asarray(values, float), trend="add", damped_trend=True,
                             seasonal="add", seasonal_periods=SP).fit()
    return np.clip(m.forecast(h), 0, None)


def seasonal_naive(values, h: int) -> np.ndarray:
    v = np.asarray(values, float)
    return np.array([v[-SP + (i % SP)] for i in range(h)])


def metrics(actual, pred) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return {"MAE": np.mean(np.abs(a - p)), "RMSE": np.sqrt(np.mean((a - p) ** 2)),
            "MAPE_%": np.mean(np.abs((a - p) / a)) * 100}


def backtest(df: pd.DataFrame, col: str, test: int = 8) -> pd.DataFrame:
    """Hold out the last `test` quarters per province; compare HW to seasonal-naive."""
    out = []
    for prov, g in df.groupby("province"):
        v = g[col].to_numpy()
        tr, te = v[:-test], v[-test:]
        for name, f in (("Holt-Winters", hw_forecast), ("Seasonal Naive", seasonal_naive)):
            out.append({"province": prov, "model": name, **metrics(te, f(tr, test))})
    return pd.DataFrame(out)


def forecast_all(df: pd.DataFrame, col: str, h: int) -> pd.DataFrame:
    rows = []
    for prov, g in df.groupby("province"):
        last = g["date"].max()
        dates = pd.date_range(last + pd.offsets.QuarterBegin(startingMonth=1), periods=h, freq="QS")
        for d, v in zip(dates, hw_forecast(g[col].to_numpy(), h)):
            rows.append({"province": prov, "date": d, col: v})
    return pd.DataFrame(rows)


def province_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("province")
    f = pd.DataFrame({
        "avg_yield": g["yield_mt_ha"].mean(),
        "yield_cv": g["yield_mt_ha"].std() / g["yield_mt_ha"].mean(),
        "avg_price": g["farmgate_price_php_kg"].mean(),
        "avg_rainfall": g["rainfall_mm"].mean(),
        "self_sufficiency": g["production_mt"].sum() / g["consumption_mt"].sum(),
    })
    return f


def cluster(feat: pd.DataFrame, k: int | None = None, kmax: int = 6):
    X = StandardScaler().fit_transform(feat)
    scores = {kk: silhouette_score(X, KMeans(kk, n_init=10, random_state=42).fit_predict(X))
              for kk in range(2, min(kmax, len(feat) - 1) + 1)}
    k = k or max(scores, key=scores.get)
    labels = KMeans(k, n_init=10, random_state=42).fit_predict(X)
    out = feat.copy()
    out["cluster"] = [f"Cluster {l + 1}" for l in labels]
    return out, scores, k


def supply_demand(df: pd.DataFrame, h: int, tol: float = 0.10) -> pd.DataFrame:
    p = forecast_all(df, "production_mt", h).groupby("province")["production_mt"].sum()
    c = forecast_all(df, "consumption_mt", h).groupby("province")["consumption_mt"].sum()
    r = pd.DataFrame({"forecast_production_mt": p, "forecast_demand_mt": c})
    r["balance_mt"] = r.forecast_production_mt - r.forecast_demand_mt
    r["balance_ratio"] = r.balance_mt / r.forecast_demand_mt
    r["status"] = np.where(r.balance_ratio > tol, "Surplus",
                           np.where(r.balance_ratio < -tol, "Deficit", "Balanced"))
    return r
