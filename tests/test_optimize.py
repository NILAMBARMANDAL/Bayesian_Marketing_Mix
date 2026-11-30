import numpy as np

from src.optimize import PosteriorParams, allocation_risk_profile, optimize_allocation, steady_state_adstock


def _toy_params(n_draws: int = 50) -> PosteriorParams:
    rng = np.random.default_rng(0)
    channels = ["a", "b"]
    # Channel "b" is deliberately given a much higher beta (return) so the
    # optimiser should shift budget toward it.
    alpha = {"a": rng.normal(0.3, 0.02, n_draws), "b": rng.normal(0.3, 0.02, n_draws)}
    K = {"a": rng.normal(5000, 50, n_draws), "b": rng.normal(5000, 50, n_draws)}
    S = {"a": rng.normal(1.5, 0.02, n_draws), "b": rng.normal(1.5, 0.02, n_draws)}
    beta = {"a": rng.normal(1000, 20, n_draws), "b": rng.normal(5000, 20, n_draws)}
    return PosteriorParams(channels=channels, alpha=alpha, K=K, S=S, beta=beta)


def test_steady_state_adstock_matches_geometric_series():
    out = steady_state_adstock(spend=100.0, alpha=0.5, l_max=8)
    expected = 100.0 * sum(0.5**i for i in range(8))
    assert np.isclose(out, expected)


def test_optimizer_favours_higher_return_channel():
    params = _toy_params()
    allocation = optimize_allocation(params, total_budget=10000.0, l_max=8)
    assert np.isclose(sum(allocation.values()), 10000.0, atol=1e-3)
    assert allocation["b"] > allocation["a"]


def test_allocation_risk_profile_is_sane():
    params = _toy_params()
    allocation = optimize_allocation(params, total_budget=10000.0, l_max=8)
    risk = allocation_risk_profile(allocation, params, l_max=8, n_draws=40)
    assert risk["p10"] <= risk["p50"] <= risk["p90"]
