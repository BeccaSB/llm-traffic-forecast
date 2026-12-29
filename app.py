"""Streamlit dashboard. Run `python src/evaluate.py` first, then `streamlit run app.py`."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from scaling import actions, replicas_needed, score  # noqa: E402

st.title("LLM traffic: forecast and scaling")
f = pd.read_csv(ROOT / "results/forecasts.csv", index_col="minute", parse_dates=True)

mode = st.sidebar.radio("Scaling policy", ["Upper quantile", "Median + safety buffer"])
if mode == "Upper quantile":
    q = st.sidebar.select_slider(
        "Quantile", [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.925, 0.95, 0.975, 0.99], 0.95)
    demand = f[f"q{int(q * 1000):03d}"]
else:
    demand = f["q500"] * (1 + st.sidebar.slider("Buffer (%)", 0, 150, 25, 5) / 100)
capacity = st.sidebar.number_input(
    "Tokens per minute per replica (assumption)", 10_000, 2_000_000, 188_907)

replicas = replicas_needed(demand, capacity)
result = score(f["actual"], replicas, capacity)
a, b, c = st.columns(3)
a.metric("Replica-hours", f"{result['replica_hours']:.0f}")
b.metric("Minutes over capacity", f"{result['exceeded_pct']:.1f}%")
c.metric("Replica changes", result["changes"])

day = st.selectbox("Day", sorted({d.date() for d in f.index}))
view = f.index.date == day
chart = pd.DataFrame({"actual": f["actual"], "90% low": f["q050"], "90% high": f["q950"],
                      "capacity": replicas * capacity}, index=f.index)[view]
st.line_chart(chart)

log = pd.DataFrame({"replicas": replicas, "action": actions(replicas)}, index=f.index)[view]
st.subheader("Scaling actions")
st.dataframe(log[log["action"] != "hold"])
st.caption("Data: Azure Public Dataset, LLM inference trace 2024 (CC-BY). Simulation only.")
