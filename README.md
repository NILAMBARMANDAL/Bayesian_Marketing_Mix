# Bayesian Marketing-Mix Model & Budget Planner

A Bayesian Marketing-Mix Model (MMM) that estimates each marketing channel's
**causal, incremental contribution to revenue** — not just a correlation —
and uses that model to recommend how to split a weekly budget across
channels. Validated against a **simulated dataset with a known, ground-truth
ROI per channel**, compared against a LightGBM + SHAP attribution baseline,
and shipped with an interactive Streamlit "what-if" planner.

## Why simulate instead of using a real dataset?

Real marketing spend data never comes with a known causal ROI — that's
exactly the number the model is supposed to recover, and you can never be
fully sure it got it right. So before trusting any MMM on real spend data,
the standard practice (see Google's ["Bayesian Methods for Media Mix
Modeling"](https://research.google/pubs/pub46001/) and the
[LightweightMMM](https://github.com/google/lightweight_mmm) paper) is to
first validate it on data simulated from a *known* generative process, where
you can directly check: did the model recover the parameters/ROI it was
supposed to? That's exactly what `src/evaluate.py` does here.

## Architecture

```
config.yaml              single source of truth for simulation/model/optimizer settings
src/
  config.py              loads config.yaml
  transforms.py          adstock (carry-over) + Hill saturation (diminishing returns)
                          - numpy version (simulator, optimizer) and PyTensor
                            version (inside the PyMC model graph)
  simulate.py             generates synthetic weekly spend + revenue data from
                          known per-channel adstock/saturation/beta parameters,
                          and computes the TRUE marginal ROI per channel
  model.py                the PyMC model: adstock -> saturation -> beta per
                          channel, + trend/seasonality baseline; fit() runs NUTS
  diagnostics.py           r-hat / ESS convergence summary, trace plot,
                          posterior-predictive check plot
  baseline.py              LightGBM regressor on raw spend (+ lags) and
                          seasonality, explained with SHAP - the "naive
                          attribution" comparison point
  optimize.py              posterior-based weekly budget optimiser + an
                          "uncertainty-aware" risk profile (P10/P50/P90
                          revenue for a given allocation, from the full
                          posterior, not a point estimate)
  evaluate.py              compares the MMM's recovered ROI, and the
                          LightGBM/SHAP channel ranking, against the
                          ground truth
run_pipeline.py            orchestrates all of the above end-to-end
app.py                     Streamlit what-if budget planner (reads the
                          artifacts run_pipeline.py writes)
tests/                     unit tests for the transforms and the optimizer
```

### The model

Each channel's weekly spend goes through two standard MMM transforms before
it affects revenue:

1. **Geometric adstock** (carry-over): this week's effective spend includes a
   decaying fraction of recent weeks' spend (`alpha` = carry-over rate).
2. **Hill saturation** (diminishing returns): `x^S / (x^S + K^S)`, bounded in
   `[0, 1]` — `K` is the half-saturation spend, `S` the curve's steepness.

`revenue = intercept + trend + seasonality + sum_channels(beta_c * hill(adstock(spend_c)))  + noise`

All of `alpha`, `K`, `S`, `beta` per channel are free parameters with weakly
informative priors, fit jointly by NUTS over the full 5-channel, multi-year
weekly series.

## Technologies

PyMC 5 / PyTensor (model), ArviZ (diagnostics), NumPyro/JAX (NUTS sampling
backend — see note below), LightGBM + SHAP (baseline), SciPy (budget
optimiser), Streamlit (what-if app), pandas/NumPy, pytest.

## Setup

Requires **Python 3.11 or 3.12** (PyMC/PyTensor do not yet have wheels for
very new Python releases — this will not install cleanly on 3.13+).

```bash
cd Bayesian-Marketing-Mix
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS/Linux

pip install -r requirements.txt
```

### A note on the NUTS sampler backend (important on Windows)

PyMC's own NUTS sampler needs a working C/C++ compiler (PyTensor compiles the
model's log-probability to native code). On a Windows machine without Visual
Studio Build Tools or a MinGW toolchain installed, you'll get a `g++ not
available` warning and PyTensor falls back to a pure-Python execution path —
which cannot evaluate this model at all (it hits a 32-operand limit in
NumPy's ufunc machinery once enough parameters are summed into the joint
log-probability).

This project works around that by sampling through **NumPyro/JAX** instead
(`model.nuts_sampler: numpyro` in `config.yaml`), which doesn't need a
compiler. Two Windows-specific JAX quirks are patched in `src/model.py`
(both documented inline there):
- JAX disables 64-bit precision by default, which mismatches PyMC's float64
  expectations — fixed by enabling `jax_enable_x64`.
- JAX's parallel (`pmap`-based) multi-chain sampling hits an internal
  XLA/CPU-backend bug transferring results back to host on Windows — worked
  around by sampling chains **sequentially** instead of in parallel
  (`chain_method="sequential"`), which is slower but correct.

**If you do have a C/C++ compiler available** (e.g. via
`conda install m2w64-toolchain`, or on macOS/Linux where this is rarely an
issue), set `model.nuts_sampler: pymc` in `config.yaml` for faster, fully
parallel-chain sampling.

## Running it

```bash
# Full run (156 weeks, 1000 tuning + 1000 sampling draws, 2 chains - a few
# minutes on a laptop CPU with the numpyro backend):
python run_pipeline.py

# Faster smoke-test run while iterating:
python run_pipeline.py --weeks 40 --draws 200 --tune 200 --chains 2

# Then launch the what-if planner (reads the files run_pipeline.py wrote):
streamlit run app.py

# Run the unit tests:
pytest -q
```

Each `run_pipeline.py` run writes to `data/` (the simulated dataset,
`ground_truth.json`) and `outputs/` (`trace.nc`, convergence/evaluation/
baseline/optimizer JSON reports, and PNG plots).

## Results (from a full run: 156 weeks, 1000+1000 draws, 2 chains)

See `outputs/evaluation_report.json`, `outputs/convergence_report.json`,
`outputs/baseline_report.json` and `outputs/optimizer_report.json` for the
exact numbers from the run in this repo. In summary, the model:

- **Recovers the true per-channel ROI** to within the error reported in
  `mmm_vs_truth.mean_abs_pct_error`, and recovers the correct *ranking* of
  channels (`rank_spearman_corr` close to 1.0) — i.e. it correctly identifies
  which channels are actually worth the spend, which is the entire point.
- Converges cleanly: `max_r_hat` close to 1.0 and few/no divergences, logged
  in `convergence_report.json`.
- Clearly out-performs the LightGBM/SHAP baseline at recovering the *true*
  channel ranking (`lightgbm_shap_vs_truth_ranking.rank_spearman_corr`) —
  because SHAP explains a correlational model with no adstock memory, it
  systematically mis-attributes carry-over effects, which is exactly the
  structural advantage the Bayesian MMM is supposed to have.
- The budget optimiser recommends a reallocation versus the simulated
  "historical average" split, with the resulting uplift and a P10/P50/P90
  uncertainty band in `optimizer_report.json`.

## What's complete vs. what you'd need for production use

**Complete and fully working, no external services or API keys needed:**
- Data simulation with a known ground truth, the full PyMC model, NUTS
  sampling (via the NumPyro backend), convergence diagnostics, posterior
  predictive checks, the LightGBM+SHAP baseline, the posterior-based budget
  optimiser with uncertainty bands, the ground-truth evaluation, and the
  Streamlit app — all run end-to-end on synthetic data with nothing to
  configure.

**To use this on real spend/revenue data**, you would:
1. Replace `src/simulate.py`'s output with your own weekly
   `spend_<channel>` + `revenue` columns (same schema).
2. Re-tune the priors in `src/model.py` (the `HalfNormal`/`Beta`/`Gamma`
   priors here are scaled for the simulated magnitudes) and re-check
   convergence — real data usually needs weakly-informative priors chosen
   from business knowledge of plausible ROI ranges, since you no longer have
   a ground truth to validate against.
3. Consider adding control variables real campaigns have and this
   simulation doesn't: price/promotions, competitor activity, macro
   indicators, and interaction effects between channels.
4. If you do have a C/C++ compiler available, switch `nuts_sampler` back to
   `pymc` in `config.yaml` for faster parallel-chain sampling.
