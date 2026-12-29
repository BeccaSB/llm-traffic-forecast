"""Run the pilot: forecast, check the ranges, simulate scaling, plot."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from forecast import QUANTILES, naive, prophet_forecast, quantile_forecast  # noqa: E402
from scaling import replicas_needed, score, tune  # noqa: E402

BUFFERS = [round(b, 2) for b in np.arange(0, 1.501, 0.05)]


def load(path):
    d = pd.read_csv(path, index_col="minute", parse_dates=True)
    return d["tokens"].asfreq("min")


def mape(actual, pred):
    return 100 * np.mean(np.abs(actual - pred) / actual)


def pinball(actual, pred, q):
    diff = actual - pred
    return np.mean(np.maximum(q * diff, (q - 1) * diff))


def matched(actual, policies, capacity, targets=(3.0, 5.0)):
    """Replica-hours each policy needs for the SAME overload on the test days.

    This reads the test curves after the fact, so it compares the policies but is
    not a setting you could have chosen in advance.
    """
    rows = []
    for name, settings in policies.items():
        pts = [score(actual, replicas_needed(d[actual.index], capacity), capacity)
               for d in settings.values()]
        pts = sorted((r["exceeded_pct"], r["replica_hours"]) for r in pts)
        x, hours = zip(*pts)
        for t in targets:
            value = np.interp(t, x, hours) if x[0] <= t <= x[-1] else np.nan
            rows.append({"policy": name, "overload_pct": t, "replica_hours": value})
    return pd.DataFrame(rows)


def run(y, horizon=5, target_pct=5.0, use_prophet=True):
    """Days 1-4 train, day 5 tunes the safety settings, days 6+ are the test."""
    start = y.index.min().normalize()
    val_start, test_start = start + pd.Timedelta("4D"), start + pd.Timedelta("5D")

    q = quantile_forecast(y, horizon, val_start)
    point = {"baseline": naive(y, horizon), "quantile regression": q[0.5]}
    low, high = {"quantile regression": q[0.05]}, {"quantile regression": q[0.95]}
    if use_prophet:
        p = prophet_forecast(y, val_start).reindex(y.index)
        point["Prophet"], low["Prophet"], high["Prophet"] = p["mid"], p["low"], p["high"]

    val = (y.index >= val_start) & (y.index < test_start) & y.notna()
    test = (y.index >= test_start) & y.notna()
    # One replica serves a tenth of the median training load (an assumption).
    capacity = float(y[y.index < val_start].median() / 10)

    accuracy = []
    for name, pred in point.items():
        row = {"model": name, "MAPE_pct": mape(y[test], pred[test])}
        if name in low:
            inside = (y[test] >= low[name][test]) & (y[test] <= high[name][test])
            row["coverage_of_90pct_range"] = 100 * inside.mean()
        accuracy.append(row)

    policies = {f"{n} + buffer": {b: s * (1 + b) for b in BUFFERS}
                for n, s in point.items()}
    policies["quantile upper bound"] = {k: q[k] for k in QUANTILES if k >= 0.5}

    curves, chosen = [], []
    for name, settings in policies.items():
        for k, demand in settings.items():
            r = score(y[test], replicas_needed(demand[test], capacity), capacity)
            curves.append({"policy": name, "setting": k, **r})
        best, met = tune(y[val], {k: v[val] for k, v in settings.items()},
                         capacity, target_pct)
        r = score(y[test], replicas_needed(settings[best][test], capacity), capacity)
        chosen.append({"policy": name, "setting": best,
                       "met_target_in_tuning": met, **r})

    calibration = [{"quantile": k, "share_below_pct": 100 * np.mean(y[test] <= q[k][test]),
                    "pinball": pinball(y[test], q[k][test], k)} for k in QUANTILES]
    same = [matched(y[test], policies, capacity).assign(days="all test days")]
    for day, part in y[test].groupby(y[test].index.date):
        same.append(matched(part, policies, capacity).assign(days=str(day)))

    peak = y[y.index < test_start].max()
    static = score(y[test], replicas_needed(np.full(test.sum(), peak), capacity), capacity)
    return {"accuracy": pd.DataFrame(accuracy), "curves": pd.DataFrame(curves),
            "chosen": pd.DataFrame(chosen), "calibration": pd.DataFrame(calibration),
            "static": static, "matched": pd.concat(same), "capacity": capacity,
            "forecasts": pd.DataFrame({"actual": y, **{f"q{int(k*1000):03d}": q[k]
                                                       for k in QUANTILES}})[test]}


def plot(result, path, target_pct):
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, g in result["curves"].groupby("policy", sort=False):
        g = g.sort_values("replica_hours")
        ax.plot(g["replica_hours"], g["exceeded_pct"], marker=".", label=name)
    ax.axhline(target_pct, color="grey", ls=":", lw=1)
    ax.set_xlabel("Replica-hours on the test days (lower is cheaper)")
    ax.set_ylabel("Minutes where demand exceeded capacity (%)")
    ax.set_ylim(0, 25)
    ax.set_title("Cost against overload (lower left is better)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data", default="data/per_minute.csv")
    a.add_argument("--out", default="results")
    a.add_argument("--horizon", type=int, default=5, help="minutes ahead")
    a.add_argument("--target", type=float, default=5.0, help="allowed overload %%")
    a.add_argument("--no-prophet", action="store_true")
    args = a.parse_args()

    r = run(load(args.data), args.horizon, args.target, not args.no_prophet)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for key in ["accuracy", "curves", "chosen", "calibration", "matched"]:
        r[key].to_csv(out / f"{key}.csv", index=False)
    r["forecasts"].to_csv(out / "forecasts.csv")
    plot(r, out / "tradeoff.png", args.target)
    print(r["accuracy"].round(1).to_string(index=False))
    print(r["calibration"].round(1).to_string(index=False))
    print(r["chosen"].round(2).to_string(index=False))
    print(r["matched"].round(0).to_string(index=False))
    print("static peak:", {k: round(v, 2) for k, v in r["static"].items()},
          "capacity:", round(r["capacity"]))


if __name__ == "__main__":
    main()
