"""Turn a demand forecast into replica counts and score the result."""
import numpy as np
import pandas as pd


def replicas_needed(demand, capacity, min_replicas=1):
    n = np.ceil(np.asarray(demand, dtype=float) / capacity)
    return np.maximum(n, min_replicas).astype(int)


def actions(replicas):
    """Label each minute like an autoscaler log."""
    step = np.diff(replicas, prepend=replicas[0])
    return np.where(step > 0, "scale_up", np.where(step < 0, "scale_down", "hold"))


def score(actual, replicas, capacity):
    actual = np.asarray(actual, dtype=float)
    replicas = np.asarray(replicas)
    return {"replica_hours": replicas.sum() / 60,
            "exceeded_pct": 100 * np.mean(actual > replicas * capacity),
            "changes": int(np.count_nonzero(np.diff(replicas)))}


def tune(actual, candidates, capacity, target_pct):
    """Cheapest setting that meets the target. candidates: {setting: demand}.

    Returns (setting, met_target). If none meets it, the safest one is used.
    """
    results = {k: score(actual, replicas_needed(v, capacity), capacity)
               for k, v in candidates.items()}
    good = [k for k, r in results.items() if r["exceeded_pct"] <= target_pct]
    if good:
        return min(good, key=lambda k: results[k]["replica_hours"]), True
    return min(results, key=lambda k: results[k]["exceeded_pct"]), False
