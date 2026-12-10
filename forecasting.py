import pandas as pd
import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_percentage_error, root_mean_squared_error
import warnings

warnings.filterwarnings("ignore")

def forecast_series(df: pd.DataFrame, region: str, crop: str, target_col: str = "net_supply_tons", horizon: int = 12):
    """
    Fits Holt-Winters Seasonal Exponential Smoothing on monthly agricultural series
    and returns historical fit, backtest accuracy metrics, and future forecast.
    """
    sub = df[(df["region"] == region) & (df["crop"] == crop)].copy()
    sub["date"] = pd.to_datetime(sub["date"])
    sub = sub.sort_values("date").set_index("date")
    series = sub[target_col].asfreq("MS")
    
    # Train / Test split for evaluation (last 12 months)
    train = series.iloc[:-12]
    test = series.iloc[-12:]
    
    eval_model = ExponentialSmoothing(
        train, trend="add", seasonal="add", seasonal_periods=12
    ).fit(optimized=True)
    test_pred = eval_model.forecast(12)
    
    mape = mean_absolute_percentage_error(test, test_pred) * 100
    rmse = root_mean_squared_error(test, test_pred)
    
    # Full model for future horizon
    full_model = ExponentialSmoothing(
        series, trend="add", seasonal="add", seasonal_periods=12
    ).fit(optimized=True)
    future_pred = full_model.forecast(horizon)
    
    # Confidence bounds (empirical residual std)
    resid_std = np.std(full_model.resid)
    lower_ci = np.maximum(0, future_pred - 1.96 * resid_std)
    upper_ci = future_pred + 1.96 * resid_std
    
    forecast_df = pd.DataFrame({
        "date": future_pred.index,
        "forecast": future_pred.values,
        "lower_ci": lower_ci.values,
        "upper_ci": upper_ci.values
    })
    
    metrics = {"MAPE (%)": round(mape, 2), "RMSE (Tons)": round(rmse, 1)}
    return series.reset_index(), forecast_df, metrics
