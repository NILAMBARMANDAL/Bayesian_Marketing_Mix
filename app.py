"""Interactive what-if budget planner.

Run with: streamlit run app.py

Reads the artifacts written by run_pipeline.py (outputs/trace.nc,
data/simulated_mmm_data.csv) - run the pipeline at least once before
launching this app.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import channel_names, load_config
from src.model import load_trace
from src.optimize import allocation_risk_profile, extract_posterior_params, optimize_allocation, steady_state_revenue

st.set_page_config(page_title="Bayesian MMM - Budget Planner", layout="wide")

cfg = load_config()
channels = channel_names(cfg)
data_dir = Path(cfg["paths"]["data_dir"])
out_dir = Path(cfg["paths"]["outputs_dir"])
l_max = cfg["simulation"]["adstock_l_max"]

trace_path = out_dir / "trace.nc"
data_path = data_dir / "simulated_mmm_data.csv"

st.title("Bayesian Marketing-Mix Model — What-If Budget Planner")

if not trace_path.exists() or not data_path.exists():
    st.error(
        "No fitted model found yet. Run `python run_pipeline.py` first - it "
        "writes the files this app reads from `data/` and `outputs/`."
    )
    st.stop()

idata = load_trace(trace_path)
df = pd.read_csv(data_path, parse_dates=["date"])
params = extract_posterior_params(idata, cfg)
current_avg = {c: float(df[f"spend_{c}"].mean()) for c in channels}
default_budget = sum(current_avg.values())

st.sidebar.header("Weekly budget")
total_budget = st.sidebar.slider(
    "Total weekly budget ($)", min_value=0.0, max_value=default_budget * 2, value=float(default_budget), step=500.0
)

st.sidebar.header("Manual split (%)")
st.sidebar.caption("Leave at the suggested split, or drag to explore a what-if scenario.")
even_pct = 100.0 / len(channels)
manual_pct = {}
remaining = 100.0
for i, c in enumerate(channels):
    default_pct = 100.0 * current_avg[c] / default_budget
    manual_pct[c] = st.sidebar.slider(c, 0.0, 100.0, float(round(default_pct, 1)), step=1.0, key=f"pct_{c}")

manual_alloc = {c: total_budget * manual_pct[c] / 100.0 for c in channels}

col1, col2 = st.columns(2)

with col1:
    st.subheader("Your manual allocation")
    manual_df = pd.DataFrame({"channel": channels, "weekly spend": [manual_alloc[c] for c in channels]})
    st.bar_chart(manual_df.set_index("channel"))
    manual_revenue = steady_state_revenue(manual_alloc, params, l_max)
    st.metric("Expected weekly revenue (posterior mean)", f"${manual_revenue:,.0f}")

with col2:
    st.subheader("Optimiser-recommended allocation")
    if st.button("Optimise this budget", type="primary"):
        st.session_state["optimal_alloc"] = optimize_allocation(params, total_budget, l_max)

    optimal_alloc = st.session_state.get("optimal_alloc")
    if optimal_alloc is not None:
        opt_df = pd.DataFrame({"channel": channels, "weekly spend": [optimal_alloc[c] for c in channels]})
        st.bar_chart(opt_df.set_index("channel"))
        optimal_revenue = steady_state_revenue(optimal_alloc, params, l_max)
        st.metric("Expected weekly revenue (posterior mean)", f"${optimal_revenue:,.0f}")

        risk = allocation_risk_profile(optimal_alloc, params, l_max)
        st.caption(
            f"Uncertainty across the posterior: P10 = ${risk['p10']:,.0f}, "
            f"median = ${risk['p50']:,.0f}, P90 = ${risk['p90']:,.0f}"
        )
    else:
        st.info("Click **Optimise this budget** to get the recommended split for the budget above.")

st.divider()
st.subheader("Model diagnostics (from the last `run_pipeline.py` run)")
diag_col1, diag_col2 = st.columns(2)
ppc_path = out_dir / "posterior_predictive.png"
shap_path = out_dir / "shap_importance.png"
if ppc_path.exists():
    diag_col1.image(str(ppc_path), caption="Posterior predictive check")
if shap_path.exists():
    diag_col2.image(str(shap_path), caption="LightGBM + SHAP channel importance (baseline)")
