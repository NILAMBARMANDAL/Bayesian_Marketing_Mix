"""Posterior-based weekly budget optimiser.

Given the fitted posterior, we ask: for a fixed total weekly budget, what
per-channel split maximises expected revenue? We reason in terms of the
*steady-state* adstocked spend - i.e. "if you kept spending this amount on
this channel every week, every week", which is exactly the question a weekly
budget planner needs answered (as opposed to a one-off single-week spend,
whose effect also depends on the history of spend in prior weeks).

"Uncertainty-aware" here means: the chosen allocation is not evaluated at a
single point estimate. We re-evaluate it against many posterior draws of
(alpha, K, S, beta) to produce a *distribution* of expected revenue - giving
a risk-adjusted forecast (e.g. "a 10th-percentile outcome") alongside the
posterior-mean-optimal point.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from .config import channel_names
from .transforms import hill_saturation_numpy


@dataclass
class PosteriorParams:
    channels: list[str]
    alpha: dict[str, np.ndarray]  # each: shape (n_draws,)
    K: dict[str, np.ndarray]
    S: dict[str, np.ndarray]
    beta: dict[str, np.ndarray]


def extract_posterior_params(idata, cfg: dict) -> PosteriorParams:
    channels = channel_names(cfg)
    post = idata.posterior.stack(sample=("chain", "draw"))
    alpha, K, S, beta = {}, {}, {}, {}
    for c in channels:
        alpha[c] = post[f"adstock_alpha_{c}"].values
        K[c] = post[f"sat_K_{c}"].values
        S[c] = post[f"sat_S_{c}"].values
        beta[c] = post[f"beta_{c}"].values
    return PosteriorParams(channels=channels, alpha=alpha, K=K, S=S, beta=beta)


def steady_state_adstock(spend: float, alpha: float, l_max: int) -> float:
    """Sum_{i=0}^{l_max-1} alpha^i * spend - the adstocked value once spend
    has been constant for at least l_max weeks."""
    weights = alpha ** np.arange(l_max)
    return spend * weights.sum()


def steady_state_revenue(spend_by_channel: dict[str, float], params: PosteriorParams, l_max: int, draw: int | None = None) -> float:
    """Total expected weekly revenue contribution across channels, for one
    posterior draw (or the posterior mean, if draw is None)."""
    total = 0.0
    for c in params.channels:
        if draw is None:
            alpha, K, S, beta = params.alpha[c].mean(), params.K[c].mean(), params.S[c].mean(), params.beta[c].mean()
        else:
            alpha, K, S, beta = params.alpha[c][draw], params.K[c][draw], params.S[c][draw], params.beta[c][draw]
        adstocked = steady_state_adstock(spend_by_channel[c], alpha, l_max)
        total += beta * hill_saturation_numpy(np.array([adstocked]), K, S)[0]
    return total


def optimize_allocation(params: PosteriorParams, total_budget: float, l_max: int) -> dict[str, float]:
    """Maximise posterior-mean steady-state revenue for a fixed total budget."""
    channels = params.channels
    n = len(channels)
    x0 = np.full(n, total_budget / n)

    def neg_revenue(x):
        spend_by_channel = dict(zip(channels, x))
        return -steady_state_revenue(spend_by_channel, params, l_max, draw=None)

    constraints = [{"type": "eq", "fun": lambda x: x.sum() - total_budget}]
    bounds = [(0.0, total_budget) for _ in channels]

    result = minimize(
        neg_revenue,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 200, "ftol": 1e-9},
    )
    if not result.success:  # pragma: no cover - SLSQP is robust for this convex-ish problem
        raise RuntimeError(f"Budget optimisation failed to converge: {result.message}")
    return dict(zip(channels, np.clip(result.x, 0, None)))


def allocation_risk_profile(
    allocation: dict[str, float], params: PosteriorParams, l_max: int, n_draws: int = 500, seed: int = 42
) -> dict:
    """Evaluate a fixed allocation against many posterior draws to get a
    revenue distribution, not just a point estimate."""
    n_available = len(next(iter(params.alpha.values())))
    rng = np.random.default_rng(seed)
    draw_idx = rng.choice(n_available, size=min(n_draws, n_available), replace=False)

    revenues = np.array([steady_state_revenue(allocation, params, l_max, draw=int(i)) for i in draw_idx])
    return {
        "mean": float(revenues.mean()),
        "p10": float(np.percentile(revenues, 10)),
        "p50": float(np.percentile(revenues, 50)),
        "p90": float(np.percentile(revenues, 90)),
        "std": float(revenues.std()),
    }


def compare_to_current_spend(df, cfg: dict, params: PosteriorParams, l_max: int) -> dict:
    """Compare the optimiser's recommendation against the (simulated)
    historical average spend split, at the same total budget."""
    channels = params.channels
    current_avg = {c: float(df[f"spend_{c}"].mean()) for c in channels}
    total_budget = sum(current_avg.values())

    optimal = optimize_allocation(params, total_budget, l_max)
    current_revenue = steady_state_revenue(current_avg, params, l_max)
    optimal_revenue = steady_state_revenue(optimal, params, l_max)

    return {
        "total_budget": total_budget,
        "current_allocation": current_avg,
        "current_expected_revenue": current_revenue,
        "optimal_allocation": optimal,
        "optimal_expected_revenue": optimal_revenue,
        "uplift_pct": 100.0 * (optimal_revenue - current_revenue) / current_revenue,
    }
