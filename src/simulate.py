"""Simulate a synthetic weekly e-commerce revenue dataset with a known,
ground-truth per-channel ROI.

Why simulate instead of using a real dataset? Real MMM datasets never come
with a known causal ROI - that's exactly the number a business wants the
model to recover. Simulating from a known generative process is the standard
way (used throughout the MMM literature, e.g. Google's LightweightMMM paper)
to validate that a model recovers the right answer *before* trusting it on
real spend data where the truth is unknown.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .transforms import geometric_adstock_numpy, hill_saturation_numpy


def _simulate_channel_spend(rng: np.random.Generator, weeks: int, mean: float, std: float) -> np.ndarray:
    """Weekly spend with occasional pauses and bursts, on top of normal noise.

    A channel that only ever spends within a narrow band around its mean
    never lets the model see the full saturation curve (the data only probes
    one small neighbourhood of it), which makes K/S/beta only weakly
    identifiable from each other - exactly the real-world MMM identifiability
    problem (see e.g. Chan & Perry, "Challenges and Opportunities in Media
    Mix Modeling", 2017). Real marketing calendars DO have this variation
    (campaign pauses, seasonal pushes, launch bursts), so adding it here both
    makes the simulation more realistic and makes the parameters recoverable.
    """
    base = rng.normal(mean, std, size=weeks)
    regime = rng.choice(["pause", "burst", "normal"], size=weeks, p=[0.14, 0.14, 0.72])
    multiplier = np.ones(weeks)
    multiplier[regime == "pause"] = rng.uniform(0.0, 0.10, size=(regime == "pause").sum())
    multiplier[regime == "burst"] = rng.uniform(2.2, 3.4, size=(regime == "burst").sum())
    spend = base * multiplier
    return np.clip(spend, 0, None)


def _channel_contribution(spend: np.ndarray, decay: float, K: float, S: float, beta: float, l_max: int) -> np.ndarray:
    adstocked = geometric_adstock_numpy(spend, decay, l_max=l_max)
    saturated = hill_saturation_numpy(adstocked, K, S)
    return beta * saturated


def simulate(cfg: dict | None = None, out_dir: str | Path | None = None) -> tuple[pd.DataFrame, dict]:
    cfg = cfg or load_config()
    sim_cfg = cfg["simulation"]
    weeks = sim_cfg["weeks"]
    rng = np.random.default_rng(sim_cfg["seed"])
    l_max = sim_cfg["adstock_l_max"]

    dates = pd.date_range("2023-01-02", periods=weeks, freq="W-MON")
    t = np.arange(weeks)

    baseline = (
        sim_cfg["baseline_level"]
        + sim_cfg["trend_per_week"] * t
        + sim_cfg["seasonal_amplitude"] * np.sin(2 * np.pi * t / 52.0)
    )

    data = {"date": dates}
    contributions = {}
    channel_spends = {}
    for ch in sim_cfg["channels"]:
        name = ch["name"]
        spend = _simulate_channel_spend(rng, weeks, ch["weekly_spend_mean"], ch["weekly_spend_std"])
        contrib = _channel_contribution(spend, ch["true_decay"], ch["true_K"], ch["true_S"], ch["true_beta"], l_max)
        data[f"spend_{name}"] = spend
        contributions[name] = contrib
        channel_spends[name] = spend

    noise = rng.normal(0, sim_cfg["noise_std"], size=weeks)
    revenue = baseline + sum(contributions.values()) + noise
    data["revenue"] = revenue
    df = pd.DataFrame(data)

    ground_truth = _compute_ground_truth_roi(sim_cfg, channel_spends, l_max)
    ground_truth["baseline_level"] = sim_cfg["baseline_level"]
    ground_truth["channels"] = {c["name"]: c for c in sim_cfg["channels"]}

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "simulated_mmm_data.csv", index=False)
        with open(out_dir / "ground_truth.json", "w", encoding="utf-8") as f:
            json.dump(ground_truth, f, indent=2)

    return df, ground_truth


def _compute_ground_truth_roi(sim_cfg: dict, channel_spends: dict[str, np.ndarray], l_max: int) -> dict:
    """ROI_c := (total revenue with channel c) - (total revenue with channel c's
    spend zeroed out), divided by total spend on channel c, using the TRUE
    generative parameters. This is the real, causal marginal return - exactly
    what the fitted model's own marginal-ROI calculation (see evaluate.py) is
    trying to recover without seeing these numbers.
    """
    roi = {}
    for ch in sim_cfg["channels"]:
        name = ch["name"]
        spend = channel_spends[name]
        with_contrib = _channel_contribution(spend, ch["true_decay"], ch["true_K"], ch["true_S"], ch["true_beta"], l_max)
        total_spend = float(spend.sum())
        total_contrib = float(with_contrib.sum())
        roi[name] = total_contrib / total_spend if total_spend > 0 else 0.0
    return {"true_roi": roi}


if __name__ == "__main__":
    cfg = load_config()
    df, gt = simulate(cfg, out_dir=cfg["paths"]["data_dir"])
    print(df.head())
    print("True ROI per channel:", gt["true_roi"])
