import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression

def _predict(train, future_years, model):
    x=train.year.to_numpy().reshape(-1,1); y=train.yield_t_ha.to_numpy()
    xf=np.asarray(future_years).reshape(-1,1)
    if model=="Random Forest":
        m=RandomForestRegressor(n_estimators=250,random_state=42,min_samples_leaf=1); m.fit(x,y); return m.predict(xf)
    if model=="ARIMA":
        try:
            from statsmodels.tsa.arima.model import ARIMA
            m=ARIMA(y,order=(1,1,1)).fit()
            return np.asarray(m.forecast(len(future_years)))
        except Exception:
            pass
    if model=="Exponential Smoothing":
        try:
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            m=ExponentialSmoothing(y,trend="add",initialization_method="estimated").fit()
            return np.asarray(m.forecast(len(future_years)))
        except Exception:
            pass
    m=LinearRegression().fit(x,y); return m.predict(xf)

def compare_forecasts(history):
    data=history.dropna().sort_values("year").reset_index(drop=True)
    if len(data)<5: return pd.DataFrame([{"model":"Need 5+ years for holdout evaluation","MAE":np.nan,"RMSE":np.nan,"MAPE_%":np.nan}])
    train,test=data.iloc[:-2],data.iloc[-2:]
    rows=[]
    for name in ["Linear Trend","Exponential Smoothing","ARIMA","Random Forest"]:
        pred=_predict(train,test.year.tolist(),name)
        mae=mean_absolute_error(test.yield_t_ha,pred)
        rmse=np.sqrt(mean_squared_error(test.yield_t_ha,pred))
        mape=np.mean(np.abs((test.yield_t_ha-pred)/np.maximum(np.abs(test.yield_t_ha),1e-8)))*100
        rows.append({"model":name,"MAE":mae,"RMSE":rmse,"MAPE_%":mape})
    return pd.DataFrame(rows)

def forecast_with_interval(history,horizon,model):
    data=history.dropna().sort_values("year").reset_index(drop=True)
    if len(data)<3: raise ValueError("At least three annual observations are needed.")
    years=list(range(int(data.year.max())+1,int(data.year.max())+horizon+1))
    pred=np.maximum(0,_predict(data,years,model))
    fitted=_predict(data.iloc[:-1],data.year.iloc[-1:].tolist(),model)
    residual=float(data.yield_t_ha.iloc[-1]-fitted[0])
    # Approximate band based on in-sample trend residual spread
    trend=np.polyfit(data.year,data.yield_t_ha,1)
    resid=data.yield_t_ha-(trend[0]*data.year+trend[1])
    spread=max(float(np.std(resid,ddof=1))*1.96,abs(residual)*0.5,0.03)
    return pd.DataFrame({"year":years,"forecast_yield":pred,
                         "lower_approx":np.maximum(0,pred-spread*np.sqrt(np.arange(1,horizon+1))),
                         "upper_approx":pred+spread*np.sqrt(np.arange(1,horizon+1))})
