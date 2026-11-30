"""Convergence and fit diagnostics: r-hat/ESS summary, trace plots, and a
posterior-predictive check plot.
"""
from __future__ import annotations

import json
from pathlib import Path

import arviz as az
import matplotlib

matplotlib.use("Agg")  # headless - this project never needs an interactive window
import matplotlib.pyplot as plt
import pandas as pd


def summarize_convergence(idata: az.InferenceData, out_dir: str | Path) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = az.summary(idata)
    summary.to_csv(out_dir / "convergence_summary.csv")

    rhat = summary["r_hat"]
    ess_bulk = summary["ess_bulk"]
    report = {
        "max_r_hat": float(rhat.max()),
        "n_params_r_hat_gt_1_01": int((rhat > 1.01).sum()),
        "min_ess_bulk": float(ess_bulk.min()),
        "n_divergences": int(idata.sample_stats["diverging"].sum()) if "diverging" in idata.sample_stats else None,
        "n_params": int(len(summary)),
    }
    with open(out_dir / "convergence_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def plot_trace(idata: az.InferenceData, out_dir: str | Path, var_names: list[str] | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    var_names = var_names or ["intercept", "trend_coef", "sigma"]
    az.plot_trace(idata, var_names=var_names)
    path = out_dir / "trace_plot.png"
    plt.gcf().savefig(path, dpi=110, bbox_inches="tight")
    plt.close("all")
    return path


def plot_posterior_predictive(idata: az.InferenceData, df: pd.DataFrame, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ppc = idata.posterior_predictive["revenue_obs"]
    ppc_mean = ppc.mean(dim=("chain", "draw")).values
    ppc_lo = ppc.quantile(0.05, dim=("chain", "draw")).values
    ppc_hi = ppc.quantile(0.95, dim=("chain", "draw")).values

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(df["date"], df["revenue"], label="observed", color="black", linewidth=1.2)
    ax.plot(df["date"], ppc_mean, label="posterior predictive mean", color="C0")
    ax.fill_between(df["date"], ppc_lo, ppc_hi, alpha=0.25, color="C0", label="90% interval")
    ax.set_title("Posterior predictive check: observed vs. modelled weekly revenue")
    ax.set_ylabel("Revenue")
    ax.legend()
    fig.tight_layout()
    path = out_dir / "posterior_predictive.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def run_all_diagnostics(idata: az.InferenceData, df: pd.DataFrame, out_dir: str | Path) -> dict:
    report = summarize_convergence(idata, out_dir)
    plot_trace(idata, out_dir)
    plot_posterior_predictive(idata, df, out_dir)
    return report


if __name__ == "__main__":
    from .config import load_config
    from .model import load_trace
    from .simulate import simulate

    cfg = load_config()
    df, _ = simulate(cfg)
    idata = load_trace(Path(cfg["paths"]["outputs_dir"]) / "trace.nc")
    report = run_all_diagnostics(idata, df, cfg["paths"]["outputs_dir"])
    print(json.dumps(report, indent=2))
