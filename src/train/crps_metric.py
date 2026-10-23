# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 12:40:32 2026

@author: Ali Mehrabifard

Continuous Ranked Probability Score (CRPS) for the daily-max-magnitude
distributional forecast.

Two entry points so the same metric serves both forecaster families used in the
paper:

  crps_ensemble(y_true, samples)
      Energy-form estimator from a finite set of predictive samples / quantiles.
      Use for ML distributional output (e.g. CatBoost quantile ensemble, or
      Monte-Carlo draws from an ordinal-bin predictive distribution).
      CRPS = E|X - y|  -  0.5 * E|X - X'|
      (X, X' i.i.d. draws from the predictive distribution.)

  crps_from_cdf(y_true, thresholds, cdf_probs)
      Threshold / CDF form.  Use for the ETAS analytic forecast where the
      predictive distribution is given as an exceedance / cumulative curve
      P(M <= t) evaluated on a magnitude grid (rate x GR exceedance CDF).
      CRPS = integral_x ( F(x) - 1{x >= y} )^2 dx      (trapezoid over the grid).

A closed-form crps_normal() is provided for validation.

Design notes
------------
* Depends only on numpy (+ scipy.stats for the Normal closed form).  Imports
  nothing from the training stack, so it never breaks other modules.
* CRPS is a proper scoring rule in magnitude units; for a point ("deterministic")
  forecast it reduces exactly to the absolute error, so the mean CRPS of a point
  forecast equals the MAE.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Ensemble / sample form
# ---------------------------------------------------------------------------

def crps_ensemble(y_true, samples) -> np.ndarray | float:
    """CRPS from predictive samples (energy form).

    Parameters
    ----------
    y_true : scalar or array (n_obs,)
    samples : array of predictive draws.
        - shape (n_samples,)            -> single observation (y_true scalar), or
                                           the SAME ensemble reused for every obs
        - shape (n_obs, n_samples)      -> per-observation ensembles

    Returns
    -------
    float if a single observation, else ndarray (n_obs,) of per-obs CRPS.

    Estimator
    ---------
        CRPS = mean_i |x_i - y|  -  0.5 * mean_{i,j} |x_i - x_j|
    (the fair/biased energy estimator; the 1/m^2 double-sum form).
    """
    samples = np.asarray(samples, dtype=float)
    y_true = np.asarray(y_true, dtype=float)

    def _one(x: np.ndarray, y: float) -> float:
        x = x[np.isfinite(x)]
        m = x.size
        if m == 0:
            return float("nan")
        term1 = np.mean(np.abs(x - y))
        # E|X - X'| via the sorted-array closed form (O(m log m), no m^2 matrix):
        #   sum_{i<j}|x_i-x_j| = sum_k (2k - m + 1) * x_(k)   (k 0-indexed, sorted)
        #   E|X-X'| = 2 * that / m^2
        xs = np.sort(x)
        k = np.arange(m)
        pair_sum = np.sum((2 * k - m + 1) * xs)
        term2 = 2.0 * pair_sum / (m * m)
        return float(term1 - 0.5 * term2)

    if samples.ndim == 1 and y_true.ndim == 0:
        return _one(samples, float(y_true))

    if samples.ndim == 1:
        # one shared ensemble for many observations
        return np.array([_one(samples, float(y)) for y in np.atleast_1d(y_true)])

    if samples.ndim == 2:
        y_arr = np.atleast_1d(y_true)
        if y_arr.size == 1:
            y_arr = np.full(samples.shape[0], float(y_arr))
        if y_arr.size != samples.shape[0]:
            raise ValueError("y_true length must match samples' first dimension")
        return np.array([_one(samples[i], float(y_arr[i])) for i in range(samples.shape[0])])

    raise ValueError("samples must be 1-D or 2-D")


# ---------------------------------------------------------------------------
# Threshold / CDF form
# ---------------------------------------------------------------------------

def crps_from_cdf(y_true, thresholds, cdf_probs) -> np.ndarray | float:
    """CRPS from a predictive CDF evaluated on a threshold grid.

    Parameters
    ----------
    y_true : scalar or array (n_obs,)
    thresholds : 1-D increasing grid x_1 < ... < x_K (magnitude units).
    cdf_probs : predictive F(x) = P(X <= x) on the grid.
        - shape (K,)          -> one shared CDF for all observations
        - shape (n_obs, K)    -> per-observation CDFs

    Returns
    -------
    float or ndarray (n_obs,)

        CRPS = integral ( F(x) - 1{x >= y} )^2 dx
    approximated by the trapezoidal rule over `thresholds`.

    Notes
    -----
    The grid should span low enough (F ~ 0) and high enough (F ~ 1) that the
    tails contribute negligibly; otherwise CRPS is truncated to [x_1, x_K].
    """
    thresholds = np.asarray(thresholds, dtype=float)
    if np.any(np.diff(thresholds) <= 0):
        raise ValueError("thresholds must be strictly increasing")
    cdf_probs = np.asarray(cdf_probs, dtype=float)
    y_arr = np.atleast_1d(np.asarray(y_true, dtype=float))

    if cdf_probs.ndim == 1:
        cdf_probs = np.broadcast_to(cdf_probs, (y_arr.size, thresholds.size))
    if cdf_probs.shape != (y_arr.size, thresholds.size):
        raise ValueError("cdf_probs shape must be (K,) or (n_obs, K) matching y_true/thresholds")

    # Heaviside step 1{x >= y} on the grid, per observation
    step = (thresholds[None, :] >= y_arr[:, None]).astype(float)
    integrand = (cdf_probs - step) ** 2
    crps = np.trapezoid(integrand, thresholds, axis=1)

    if np.isscalar(y_true) or (np.ndim(y_true) == 0):
        return float(crps[0])
    return crps


# ---------------------------------------------------------------------------
# Closed form for validation
# ---------------------------------------------------------------------------

def crps_normal(y_true, mu, sigma) -> np.ndarray | float:
    """Closed-form CRPS for a Gaussian predictive N(mu, sigma).

        CRPS = sigma * [ z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi) ],  z=(y-mu)/sigma
    """
    from scipy.stats import norm
    y = np.asarray(y_true, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    z = (y - mu) / sigma
    crps = sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    if crps.ndim == 0:
        return float(crps)
    return crps
