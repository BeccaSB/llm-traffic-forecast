"""Forecasters. Every prediction for minute t uses only data up to t - horizon
(Prophet: only days before t)."""
import logging

import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor

QUANTILES = [0.05, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99]
LAGS = [0, 1, 2, 3, 4, 9, 14, 29]  # minutes before the forecast origin


def make_features(y, horizon):
    x = {f"lag_{k}": y.shift(horizon + k) for k in LAGS}
    x["mean_15"] = y.shift(horizon).rolling(15).mean()
    x["std_15"] = y.shift(horizon).rolling(15).std()
    minute = y.index.hour * 60 + y.index.minute
    x["day_sin"] = pd.Series(np.sin(2 * np.pi * minute / 1440), index=y.index)
    x["day_cos"] = pd.Series(np.cos(2 * np.pi * minute / 1440), index=y.index)
    return pd.DataFrame(x)


def naive(y, horizon):
    """Baseline: demand stays what it was at the forecast origin."""
    return y.shift(horizon)


def quantile_forecast(y, horizon, train_end, quantiles=QUANTILES):
    """Linear quantile regression, fitted once on data before train_end."""
    x = make_features(y, horizon)
    ok = x.notna().all(axis=1) & y.notna()
    train = ok & (y.index < train_end)
    mean, std = x[train].mean(), x[train].std()
    z = (x - mean) / std
    scale = y[train].mean()
    out = pd.DataFrame(index=y.index)
    for q in quantiles:
        model = QuantileRegressor(quantile=q, alpha=0.0, solver="highs")
        model.fit(z[train], y[train] / scale)
        out.loc[ok, q] = model.predict(z[ok]) * scale
    # Separately fitted quantiles can cross; sorting each row repairs that.
    out.loc[ok] = np.sort(out.loc[ok].to_numpy(), axis=1)
    return out.clip(lower=0)


def prophet_forecast(y, first_day, width=0.90):
    """Capstone-style Prophet, refitted each midnight on all earlier days."""
    from prophet import Prophet

    logging.getLogger("cmdstanpy").disabled = True
    parts = []
    for day in pd.date_range(first_day, y.index.max().normalize(), freq="D"):
        past = y[y.index < day].dropna()
        model = Prophet(interval_width=width, daily_seasonality=True,
                        weekly_seasonality=False, yearly_seasonality=False)
        model.fit(pd.DataFrame({"ds": past.index, "y": past.to_numpy()}))
        index = y.index[y.index.normalize() == day]
        fc = model.predict(pd.DataFrame({"ds": index}))
        parts.append(pd.DataFrame(
            fc[["yhat_lower", "yhat", "yhat_upper"]].to_numpy().clip(min=0),
            index=index, columns=["low", "mid", "high"]))
    return pd.concat(parts)
