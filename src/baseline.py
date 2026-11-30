"""A LightGBM + SHAP baseline, as a point of comparison for the Bayesian MMM.

Important, and worth stating plainly in the README: this baseline is a
*correlational / attribution* model, not a causal one. It is given raw spend
(plus a few lags, to give it a fighting chance at carry-over) and seasonal
features, and it learns whatever statistical association helps predict
revenue. SHAP then explains *that* model's predictions.

The Bayesian MMM, by contrast, has carry-over (adstock) and diminishing
returns (saturation) built into its structure, so its "beta" coefficients
are a structural, causal read of incremental revenue per channel - and,
on the simulated dataset, we can actually check that read against the real
generative ROI (see evaluate.py). SHAP importances on the LightGBM model
cannot be checked against ground truth ROI in the same way; they are a
useful, standard sanity check (does the ranking of channels broadly agree?)
rather than a substitute for the causal number.
"""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import r2_score, root_mean_squared_error

from .config import channel_names, load_config


def build_features(df: pd.DataFrame, cfg: dict, n_lags: int = 3) -> tuple[pd.DataFrame, list[str]]:
    channels = channel_names(cfg)
    feat = pd.DataFrame(index=df.index)
    feature_cols = []

    t = np.arange(len(df))
    feat["trend"] = t
    feat["season_sin"] = np.sin(2 * np.pi * t / 52.0)
    feat["season_cos"] = np.cos(2 * np.pi * t / 52.0)
    feature_cols += ["trend", "season_sin", "season_cos"]

    for c in channels:
        col = f"spend_{c}"
        feat[col] = df[col]
        feature_cols.append(col)
        for lag in range(1, n_lags + 1):
            lag_col = f"{col}_lag{lag}"
            feat[lag_col] = df[col].shift(lag).fillna(0.0)
            feature_cols.append(lag_col)

    return feat, feature_cols


def _fit_ols_trend_season(t_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    """A plain OLS fit of intercept + trend + yearly Fourier pair.

    Tree ensembles cannot extrapolate a linear trend past the range they were
    trained on (they can only predict within the range of leaf values seen in
    training), which tanks naive out-of-sample R^2 on a trending series. The
    standard fix (and the only honest one - not a metric trick) is to detrend
    with a model that *can* extrapolate linearly, fit the tree model on the
    stationary residual, then add the two predictions back together.
    """
    design = np.column_stack(
        [np.ones_like(t_train), t_train, np.sin(2 * np.pi * t_train / 52.0), np.cos(2 * np.pi * t_train / 52.0)]
    )
    coef, *_ = np.linalg.lstsq(design, y_train, rcond=None)
    return coef


def _predict_trend_season(t: np.ndarray, coef: np.ndarray) -> np.ndarray:
    design = np.column_stack([np.ones_like(t), t, np.sin(2 * np.pi * t / 52.0), np.cos(2 * np.pi * t / 52.0)])
    return design @ coef


def fit_baseline(df: pd.DataFrame, cfg: dict, test_frac: float = 0.2) -> dict:
    channels = channel_names(cfg)
    feat, feature_cols = build_features(df, cfg)
    y = df["revenue"].to_numpy()
    t = feat["trend"].to_numpy()

    n = len(df)
    n_test = max(1, int(n * test_frac))
    train_idx, test_idx = slice(0, n - n_test), slice(n - n_test, n)
    X_train, X_test = feat.iloc[train_idx], feat.iloc[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Detrend/deseasonalize with OLS (extrapolates correctly), model the
    # stationary residual (the marketing-driven signal) with LightGBM.
    trend_coef = _fit_ols_trend_season(t[train_idx], y_train)
    baseline_train = _predict_trend_season(t[train_idx], trend_coef)
    baseline_test = _predict_trend_season(t[test_idx], trend_coef)
    resid_train = y_train - baseline_train

    model = lgb.LGBMRegressor(
        n_estimators=400,
        num_leaves=15,
        learning_rate=0.03,
        min_child_samples=5,
        random_state=42,
        verbosity=-1,
    )
    model.fit(X_train, resid_train)

    pred_test = baseline_test + model.predict(X_test)
    metrics = {
        "test_rmse": float(root_mean_squared_error(y_test, pred_test)),
        "test_r2": float(r2_score(y_test, pred_test)),
        "test_mean_revenue": float(y_test.mean()),
    }

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(feat[feature_cols])

    # Aggregate each channel's own-spend + lag columns into one importance number.
    channel_importance = {}
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_by_col = dict(zip(feature_cols, mean_abs_shap))
    for c in channels:
        cols = [col for col in feature_cols if col.startswith(f"spend_{c}")]
        channel_importance[c] = float(sum(shap_by_col[col] for col in cols))

    result = {
        "metrics": metrics,
        "channel_importance": channel_importance,
        "feature_cols": feature_cols,
    }
    return {"model": model, "shap_values": shap_values, "features": feat[feature_cols], "result": result}


def save_baseline_outputs(fit_output: dict, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "baseline_report.json", "w", encoding="utf-8") as f:
        json.dump(fit_output["result"], f, indent=2)

    shap.summary_plot(
        fit_output["shap_values"],
        fit_output["features"],
        show=False,
        plot_type="bar",
        max_display=12,
    )
    path = out_dir / "shap_importance.png"
    plt.gcf().savefig(path, dpi=110, bbox_inches="tight")
    plt.close("all")
    return path


if __name__ == "__main__":
    from .simulate import simulate

    cfg = load_config()
    df, _ = simulate(cfg, out_dir=cfg["paths"]["data_dir"])
    fit_output = fit_baseline(df, cfg)
    save_baseline_outputs(fit_output, cfg["paths"]["outputs_dir"])
    print(json.dumps(fit_output["result"], indent=2))
