"""End-to-end pipeline: simulate -> fit -> diagnose -> baseline -> optimise -> evaluate.

Usage:
    python run_pipeline.py                      # use config.yaml as-is
    python run_pipeline.py --weeks 52 --draws 300 --tune 300 --chains 1   # a quick smoke run
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src.baseline import fit_baseline, save_baseline_outputs
from src.config import load_config
from src.diagnostics import run_all_diagnostics
from src.evaluate import run_evaluation
from src.model import fit, save_trace
from src.optimize import allocation_risk_profile, compare_to_current_spend, extract_posterior_params
from src.simulate import simulate


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weeks", type=int, default=None)
    p.add_argument("--draws", type=int, default=None)
    p.add_argument("--tune", type=int, default=None)
    p.add_argument("--chains", type=int, default=None)
    p.add_argument("--nuts-sampler", type=str, default=None, choices=["pymc", "numpyro", "blackjax"])
    p.add_argument("--config", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.weeks is not None:
        cfg["simulation"]["weeks"] = args.weeks
    if args.draws is not None:
        cfg["model"]["draws"] = args.draws
    if args.tune is not None:
        cfg["model"]["tune"] = args.tune
    if args.chains is not None:
        cfg["model"]["chains"] = args.chains
    if args.nuts_sampler is not None:
        cfg["model"]["nuts_sampler"] = args.nuts_sampler

    data_dir = Path(cfg["paths"]["data_dir"])
    out_dir = Path(cfg["paths"]["outputs_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[1/6] Simulating {cfg['simulation']['weeks']} weeks of data ...")
    df, ground_truth = simulate(cfg, out_dir=data_dir)
    print(f"      true ROI: { {k: round(v, 3) for k, v in ground_truth['true_roi'].items()} }")

    print(f"[2/6] Fitting Bayesian MMM (sampler={cfg['model']['nuts_sampler']}, "
          f"draws={cfg['model']['draws']}, tune={cfg['model']['tune']}, chains={cfg['model']['chains']}) ...")
    model, idata = fit(df, cfg)
    save_trace(idata, out_dir)

    print("[3/6] Running convergence + posterior-predictive diagnostics ...")
    convergence = run_all_diagnostics(idata, df, out_dir)
    print(f"      max r_hat={convergence['max_r_hat']:.4f}, "
          f"params with r_hat>1.01={convergence['n_params_r_hat_gt_1_01']}, "
          f"divergences={convergence['n_divergences']}")

    print("[4/6] Fitting LightGBM + SHAP baseline ...")
    baseline_output = fit_baseline(df, cfg)
    save_baseline_outputs(baseline_output, out_dir)
    print(f"      baseline test R^2={baseline_output['result']['metrics']['test_r2']:.3f}")

    print("[5/6] Evaluating recovered ROI against ground truth ...")
    evaluation = run_evaluation(df, idata, ground_truth, baseline_output["result"], cfg, out_dir)
    print(f"      mean abs %% ROI error={evaluation['mmm_vs_truth']['mean_abs_pct_error']:.1f}%, "
          f"rank correlation={evaluation['mmm_vs_truth']['rank_spearman_corr']:.3f}")

    print("[6/6] Running the posterior-based budget optimiser ...")
    params = extract_posterior_params(idata, cfg)
    l_max = cfg["simulation"]["adstock_l_max"]
    comparison = compare_to_current_spend(df, cfg, params, l_max)
    risk = allocation_risk_profile(comparison["optimal_allocation"], params, l_max)
    optimizer_report = {**comparison, "optimal_allocation_risk_profile": risk}
    with open(out_dir / "optimizer_report.json", "w", encoding="utf-8") as f:
        json.dump(optimizer_report, f, indent=2)
    print(f"      recommended uplift vs. historical-average split: {comparison['uplift_pct']:.1f}%")

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s. All artifacts written to {out_dir}/")


if __name__ == "__main__":
    main()
