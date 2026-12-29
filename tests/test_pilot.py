import io

import numpy as np
import pandas as pd

from download import per_minute
from forecast import naive, quantile_forecast
from scaling import actions, replicas_needed, score, tune


def series(n=600, seed=0):
    index = pd.date_range("2024-01-01", periods=n, freq="min")
    rng = np.random.default_rng(seed)
    return pd.Series(1000 + rng.normal(0, 50, n), index=index)


def test_per_minute_counts_and_keeps_gaps():
    raw = io.StringIO(
        "TIMESTAMP,ContextTokens,GeneratedTokens\n"
        "2024-05-10 00:00:00.1+00:00,10,1\n"
        "2024-05-10 00:00:59.9+00:00,20,2\n"
        "2024-05-10 00:02:00.0+00:00,30,3\n")
    out = per_minute(raw, chunksize=1)
    assert out["requests"].iloc[0] == 2
    assert out["tokens"].iloc[0] == 33
    assert np.isnan(out["tokens"].iloc[1])


def test_no_look_ahead():
    y = series()
    cut, horizon = y.index[500], 5
    changed = y.copy()
    changed[changed.index >= cut] *= 10
    before = y.index < cut + pd.Timedelta(minutes=horizon)
    for make in (lambda s: naive(s, horizon),
                 lambda s: quantile_forecast(s, horizon, y.index[400], [0.5])[0.5]):
        pd.testing.assert_series_equal(make(y)[before], make(changed)[before],
                                       check_dtype=False)


def test_quantiles_do_not_cross():
    y = series()
    q = quantile_forecast(y, 5, y.index[400], [0.05, 0.5, 0.95]).dropna()
    assert (q[0.05] <= q[0.5]).all() and (q[0.5] <= q[0.95]).all()


def test_replicas_and_score():
    n = replicas_needed([0, 100, 101], capacity=100)
    assert list(n) == [1, 1, 2]
    r = score([150, 90, 150], n, capacity=100)
    assert r["replica_hours"] == 4 / 60
    assert np.isclose(r["exceeded_pct"], 100 / 3)
    assert list(actions(n)) == ["hold", "hold", "scale_up"]


def test_tune_picks_cheapest_that_meets_target():
    actual = np.full(10, 150.0)
    candidates = {k: np.full(10, v) for k, v in {"low": 90, "ok": 160, "big": 900}.items()}
    assert tune(actual, candidates, 100, 5) == ("ok", True)
    assert tune(actual, {"low": candidates["low"]}, 100, 5) == ("low", False)
