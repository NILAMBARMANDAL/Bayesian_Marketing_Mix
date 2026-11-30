"""The actual validation step: does the fitted Bayesian MMM recover the
TRUE, known ROI that the synthetic data was generated with? And how does the
LightGBM+SHAP baseline's channel ranking compare?

This is the whole point of simulating data with a known ground truth instead
of jumping straight to a real (unknowable-truth) spend dataset.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .config import channel_names
from .transforms import geometric_adstock_numpy, hill_saturation_numpy


def recovered_roi_from_posterior(df: pd.DataFrame, idata, cfg: dict) -> dict[str, float]:
    """Same marginal-contribution definition used for the ground truth in
    simulate.py (with-channel revenue minus channel-zeroed revenue, divided
    by spend), but using the fitted posterior-mean parameters instead of the
    true generative ones, over the same observed spend trajectory.
    """
    channels = channel_names(cfg)
    l_max = cfg["simulation"]["adstock_l_max"]
    post = idata.posterior.mean(dim=("chain", "draw"))

    roi = {}
    for c in channels:
        spend = df[f"spend_{c}"].to_numpy(dtype=float)
        alpha = float(post[f"adstock_alpha_{c}"].values)
        K = float(post[f"sat_K_{c}"].values)
        S = float(post[f"sat_S_{c}"].values)
        beta = float(post[f"beta_{c}"].values)

        adstocked = geometric_adstock_numpy(spend, alpha, l_max=l_max)
        saturated = hill_saturation_numpy(adstocked, K, S)
        contribution = beta * saturated

        total_spend = float(spend.sum())
        roi[c] = float(contribution.sum()) / total_spend if total_spend > 0 else 0.0
    return roi


def compare_roi(true_roi: dict[str, float], recovered_roi: dict[str, float]) -> dict:
    channels = list(true_roi.keys())
    rows = []
    for c in channels:
        t, r = true_roi[c], recovered_roi[c]
        rows.append(
            {
                "channel": c,
                "true_roi": t,
                "recovered_roi": r,
                "abs_error": abs(r - t),
                "pct_error": 100.0 * abs(r - t) / t if t != 0 else None,
            }
        )
    mape = float(np.mean([row["pct_error"] for row in rows if row["pct_error"] is not None]))
    rank_corr = spearmanr([true_roi[c] for c in channels], [recovered_roi[c] for c in channels]).correlation
    return {"per_channel": rows, "mean_abs_pct_error": mape, "rank_spearman_corr": float(rank_corr)}


def compare_baseline_ranking(true_roi: dict[str, float], shap_importance: dict[str, float]) -> dict:
    channels = list(true_roi.keys())
    rank_corr = spearmanr([true_roi[c] for c in channels], [shap_importance[c] for c in channels]).correlation
    return {"rank_spearman_corr": float(rank_corr)}


def run_evaluation(df: pd.DataFrame, idata, ground_truth: dict, baseline_result: dict, cfg: dict, out_dir: str | Path) -> dict:
    true_roi = ground_truth["true_roi"]
    recovered_roi = recovered_roi_from_posterior(df, idata, cfg)
    mmm_comparison = compare_roi(true_roi, recovered_roi)
    baseline_comparison = compare_baseline_ranking(true_roi, baseline_result["channel_importance"])

    report = {
        "true_roi": true_roi,
        "mmm_recovered_roi": recovered_roi,
        "mmm_vs_truth": mmm_comparison,
        "lightgbm_shap_vs_truth_ranking": baseline_comparison,
    }

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    import json as _json

    from .baseline import fit_baseline
    from .config import load_config
    from .model import load_trace
    from .simulate import simulate

    cfg = load_config()
    df, ground_truth = simulate(cfg)
    idata = load_trace(Path(cfg["paths"]["outputs_dir"]) / "trace.nc")
    baseline_output = fit_baseline(df, cfg)
    report = run_evaluation(df, idata, ground_truth, baseline_output["result"], cfg, cfg["paths"]["outputs_dir"])
    print(_json.dumps(report, indent=2))
