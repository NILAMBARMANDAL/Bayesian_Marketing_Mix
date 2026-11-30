"""Adstock (carry-over) and saturation (diminishing-returns) transforms.

These are the two standard non-linear building blocks of a Bayesian Marketing
Mix Model (see Jin et al. 2017, "Bayesian Methods for Media Mix Modeling").
The same functions are used both to *generate* the synthetic dataset (with
known "true" parameters) and inside the PyMC model (with priors over those
same parameters) - that symmetry is what lets us check, at the end, whether
the model recovered the ground truth.

Two implementations are provided for each transform:
  * a NumPy version, used by the data simulator and by anything that just
    needs a fast, plain-Python evaluation (optimizer, diagnostics, baseline).
  * a PyTensor version, used inside the PyMC model graph, so that `alpha`,
    `K` and `S` can be free random variables that PyMC samples over.
"""
from __future__ import annotations

import numpy as np

try:  # pytensor is a PyMC dependency; keep the numpy path importable without it
    import pytensor.tensor as pt

    _HAS_PYTENSOR = True
except ImportError:  # pragma: no cover
    _HAS_PYTENSOR = False


def geometric_adstock_numpy(x: np.ndarray, alpha: float, l_max: int = 8) -> np.ndarray:
    """Apply geometric carry-over: weight lag l by alpha**l, truncated at l_max."""
    x = np.asarray(x, dtype=float)
    weights = alpha ** np.arange(l_max)
    out = np.zeros_like(x)
    for t in range(len(x)):
        lo = max(0, t - l_max + 1)
        window = x[lo : t + 1][::-1]
        out[t] = np.dot(window, weights[: len(window)])
    return out


def hill_saturation_numpy(x: np.ndarray, K: float, S: float) -> np.ndarray:
    """Hill / Michaelis-Menten style saturation: x^S / (x^S + K^S)."""
    x = np.clip(np.asarray(x, dtype=float), 0, None)
    xs = np.power(x, S)
    return xs / (xs + K**S + 1e-12)


def geometric_adstock_pt(x, alpha, l_max: int = 8):
    """PyTensor version for use inside a PyMC model (alpha is a random variable).

    l_max is a small, fixed Python int (not a traced variable), so the lag
    window is simply unrolled at graph-construction time: no pytensor.scan
    needed, which keeps NUTS gradients cheap and avoids scan's rough edges.
    """
    if not _HAS_PYTENSOR:  # pragma: no cover
        raise ImportError("pytensor is required for the symbolic adstock transform")

    n = x.shape[0]
    total = x  # lag 0, weight alpha**0 = 1
    for lag in range(1, l_max):
        shifted = pt.concatenate([pt.zeros(lag), x[: n - lag]])
        total = total + shifted * (alpha**lag)
    return total


def hill_saturation_pt(x, K, S):
    if not _HAS_PYTENSOR:  # pragma: no cover
        raise ImportError("pytensor is required for the symbolic saturation transform")
    xs = x**S
    return xs / (xs + K**S + 1e-12)
