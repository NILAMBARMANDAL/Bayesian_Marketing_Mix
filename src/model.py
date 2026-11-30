"""The Bayesian Marketing-Mix Model itself: adstock + Hill saturation per
channel, a trend + yearly-seasonality baseline, fit with PyMC/NUTS.
"""
from __future__ import annotations

from pathlib import Path

import arviz as az
import numpy as np
import pandas as pd
import pymc as pm

from .config import channel_names, load_config
from .transforms import geometric_adstock_pt, hill_saturation_pt


def _patch_pymc_jax_stats_dtype_bug() -> None:
    """Work around a known pymc/jax/numpyro-on-Windows interaction bug.

    ``pymc.sampling.jax._numpyro_stats_to_dict`` calls plain ``np.log2(value)
    .astype(int)`` on a still-device-resident JAX array. Outside of CPU/Linux,
    that numpy-on-a-JAX-array dispatch can compile an XLA callback whose
    declared output dtype (int64, because jax_enable_x64=True) disagrees with
    what it actually produces (int32), raising
    ``RuntimeError: Incorrect output dtype for return value #0``.
    Pulling the array fully onto the host with ``np.asarray`` first avoids the
    buggy lazy dispatch path; everything else about the function is unchanged.
    """
    import numpy as np
    import pymc.sampling.jax as pm_jax

    def _fixed_numpyro_stats_to_dict(posterior):
        rename_key = {
            "potential_energy": "lp",
            "adapt_state.step_size": "step_size",
            "num_steps": "n_steps",
            "accept_prob": "acceptance_rate",
        }
        data = {}
        for stat, value in posterior.get_extra_fields(group_by_chain=True).items():
            if isinstance(value, (dict, tuple)):
                continue
            name = rename_key.get(stat, stat)
            value = np.asarray(value).copy()
            data[name] = value
            if stat == "num_steps":
                data["tree_depth"] = np.log2(value).astype(int) + 1
        return data

    pm_jax._numpyro_stats_to_dict = _fixed_numpyro_stats_to_dict


# Weakly-informative, channel-*type*-level priors for the adstock decay rate.
# This is standard MMM practice (see Google's "Bayesian Methods for Media Mix
# Modeling"): you don't need to know a channel's exact decay, but you do
# generally know its *category* - e.g. TV/brand media carries over for
# several weeks, performance/search channels decay fast, and owned channels
# like email are close to immediate. Using one shared Beta(2, 2) prior for
# every channel, regardless of type, makes similarly-sized channels harder
# to tell apart from a few years of weekly data (they become only weakly
# identified against each other); category-level priors break that symmetry,
# the same way an analyst's domain knowledge would in a real MMM.
_ADSTOCK_PRIOR_BY_ARCHETYPE = {
    "brand": (4.0, 3.0),  # mean ~0.57, mass over slow decay (e.g. TV, display/upper-funnel)
    "performance": (2.0, 5.0),  # mean ~0.29, mass over faster decay (e.g. search, social)
    "owned": (1.0, 6.0),  # mean ~0.14, mass near-immediate (e.g. email, SMS)
}
_CHANNEL_ARCHETYPE = {
    "tv": "brand",
    "display": "brand",
    "search": "performance",
    "social": "performance",
    "email": "owned",
}


def build_model(df: pd.DataFrame, cfg: dict) -> pm.Model:
    channels = channel_names(cfg)
    l_max = cfg["simulation"]["adstock_l_max"]
    weeks = len(df)
    t = np.arange(weeks)

    spend = {c: df[f"spend_{c}"].to_numpy(dtype=float) for c in channels}
    # Scale spend to O(1) for saturated priors to be weakly-informative regardless
    # of a channel's raw spend magnitude.
    spend_scale = {c: max(spend[c].mean(), 1.0) for c in channels}

    revenue = df["revenue"].to_numpy(dtype=float)
    revenue_scale = revenue.std()

    with pm.Model(coords={"channel": channels, "week": df["date"].astype(str)}) as model:
        # --- baseline: intercept + linear trend + one yearly Fourier pair ---
        intercept = pm.Normal("intercept", mu=revenue.mean(), sigma=revenue_scale)
        trend_coef = pm.Normal("trend_coef", mu=0, sigma=50)
        # Tighter than a blanket revenue_scale prior: keeps the baseline from
        # being flexible enough to soak up slow-moving channel contributions
        # (the main failure mode this model historically had - see README).
        season_scale = 0.25 * revenue_scale
        season_sin_coef = pm.Normal("season_sin_coef", mu=0, sigma=season_scale)
        season_cos_coef = pm.Normal("season_cos_coef", mu=0, sigma=season_scale)

        t_pt = pm.Data("t", t)
        sin_term = pm.math.sin(2 * np.pi * t_pt / 52.0)
        cos_term = pm.math.cos(2 * np.pi * t_pt / 52.0)
        baseline = intercept + trend_coef * t_pt + season_sin_coef * sin_term + season_cos_coef * cos_term

        # --- per-channel adstock -> saturation -> coefficient ---
        contributions = []
        for c in channels:
            x = pm.Data(f"spend_{c}", spend[c])
            archetype = _CHANNEL_ARCHETYPE.get(c, "performance")
            a_prior, b_prior = _ADSTOCK_PRIOR_BY_ARCHETYPE[archetype]
            alpha = pm.Beta(f"adstock_alpha_{c}", alpha=a_prior, beta=b_prior)
            # K operates on the ADSTOCKED spend, which at steady state is
            # roughly spend / (1 - alpha) - noticeably larger than raw spend
            # for high carry-over channels. Centering the prior's scale on
            # that (rather than on raw spend) keeps it weakly-informative in
            # the right units for every channel, not just low-decay ones.
            expected_alpha = a_prior / (a_prior + b_prior)
            adstock_inflation = 1.0 / (1.0 - expected_alpha)
            K = pm.HalfNormal(f"sat_K_{c}", sigma=1.5 * spend_scale[c] * adstock_inflation)
            S = pm.Gamma(f"sat_S_{c}", alpha=3, beta=2)  # Hill slope, mean 1.5
            # A per-channel-scaled beta prior - but with a fat (Half-Cauchy)
            # tail rather than HalfNormal's thin one. A HalfNormal centred on
            # "order of spend" over-shrinks exactly the highest-ROI channels
            # (where the true contribution genuinely is several multiples of
            # spend); Half-Cauchy keeps the same central scale as a default
            # but doesn't fight the data nearly as hard when it points well
            # above that scale - the standard recommendation (Gelman, 2006)
            # for weakly-informative scale/coefficient priors.
            beta = pm.HalfCauchy(f"beta_{c}", beta=spend_scale[c])

            adstocked = geometric_adstock_pt(x, alpha, l_max=l_max)
            saturated = hill_saturation_pt(adstocked, K, S)
            contributions.append(beta * saturated)

        mu = baseline + sum(contributions)
        sigma = pm.HalfNormal("sigma", sigma=revenue_scale)
        pm.Normal("revenue_obs", mu=mu, sigma=sigma, observed=revenue, dims=None)

    return model


def fit(df: pd.DataFrame, cfg: dict | None = None) -> tuple[pm.Model, az.InferenceData]:
    cfg = cfg or load_config()
    mcfg = cfg["model"]

    nuts_sampler_kwargs = {}
    if mcfg.get("nuts_sampler", "pymc") in ("numpyro", "blackjax"):
        # JAX disables 64-bit floats/ints by default. On Windows this causes a
        # dtype mismatch (int32 vs the int64 PyMC/numpy expect) when PyMC reads
        # back numpyro's sampler stats. Must be set before any JAX computation.
        import jax

        jax.config.update("jax_enable_x64", True)
        _patch_pymc_jax_stats_dtype_bug()
        # "parallel" chain_method pmaps across emulated XLA host devices, which
        # triggers a separate JAX/XLA CPU-backend bug when transferring the
        # sharded result back to host on Windows. "sequential" runs chains one
        # at a time in-process instead - slower, but avoids that code path.
        nuts_sampler_kwargs = {"chain_method": "sequential"}

    model = build_model(df, cfg)
    with model:
        idata = pm.sample(
            draws=mcfg["draws"],
            tune=mcfg["tune"],
            chains=mcfg["chains"],
            target_accept=mcfg["target_accept"],
            random_seed=mcfg["random_seed"],
            progressbar=True,
            nuts_sampler=mcfg.get("nuts_sampler", "pymc"),
            nuts_sampler_kwargs=nuts_sampler_kwargs,
        )
        idata.extend(pm.sample_posterior_predictive(idata, random_seed=mcfg["random_seed"]))
    return model, idata


def save_trace(idata: az.InferenceData, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "trace.nc"
    idata.to_netcdf(path)
    return path


def load_trace(path: str | Path) -> az.InferenceData:
    return az.from_netcdf(path)


if __name__ == "__main__":
    from .simulate import simulate

    cfg = load_config()
    df, _ = simulate(cfg, out_dir=cfg["paths"]["data_dir"])
    model, idata = fit(df, cfg)
    save_trace(idata, cfg["paths"]["outputs_dir"])
    print(az.summary(idata, var_names=["intercept", "trend_coef", "sigma"]))
