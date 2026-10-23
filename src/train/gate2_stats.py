# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 12:56:25 2026

@author: Ali Mehrabifard

Statistics for the evaluation: twCRPS (Gneiting and Ranjan 2011), CRPS, Diebold-Mariano
tests with Newey-West and weekly-block bootstrap p-values, bootstrap intervals for PR-AUC,
Brier skill score, crossover-trend slope and Holm-Bonferroni correction. Bootstraps
resample calendar weeks.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss


# ---------------------------------------------------------------------------
# (tw)CRPS from a predictive CDF
# ---------------------------------------------------------------------------

def twcrps_from_cdf(y_true, grid, cdf_probs, weight=None) -> np.ndarray:
    """Threshold-weighted CRPS from a predictive CDF on a magnitude grid.

        twCRPS(F, y) = integral  w(z) * (F(z) - 1{z >= y})^2 dz

    Parameters
    ----------
    y_true    : (n,) observed daily-max magnitudes.
    grid      : (K,) strictly increasing magnitude grid.
    cdf_probs : (n, K) predictive F(z)=P(M<=z), or (K,) shared for all obs.
    weight    : None (=> plain CRPS, w==1), a float threshold z0 (=> w=1{z>=z0}),
                or a callable w(grid)->(K,) array of nonnegative weights.

    Returns
    -------
    (n,) per-observation twCRPS (trapezoidal integral over the grid).
    """
    grid = np.asarray(grid, float)
    if np.any(np.diff(grid) <= 0):
        raise ValueError("grid must be strictly increasing")
    y = np.atleast_1d(np.asarray(y_true, float))
    cdf = np.asarray(cdf_probs, float)
    if cdf.ndim == 1:
        cdf = np.broadcast_to(cdf, (y.size, grid.size))
    if cdf.shape != (y.size, grid.size):
        raise ValueError("cdf_probs must be (K,) or (n,K) matching y_true/grid")

    if weight is None:
        w = np.ones_like(grid)
    elif callable(weight):
        w = np.asarray(weight(grid), float)
    else:
        w = (grid >= float(weight)).astype(float)

    step = (grid[None, :] >= y[:, None]).astype(float)
    integrand = w[None, :] * (cdf - step) ** 2
    return np.trapezoid(integrand, grid, axis=1)


def crps_from_cdf(y_true, grid, cdf_probs) -> np.ndarray:
    """Plain CRPS (w == 1)."""
    return twcrps_from_cdf(y_true, grid, cdf_probs, weight=None)


# ---------------------------------------------------------------------------
# Weekly blocks
# ---------------------------------------------------------------------------

def week_ids(dates) -> np.ndarray:
    """Integer week index (ISO-ordinal // 7) for a datetime-like array."""
    d = np.asarray(pd_to_ordinal(dates))
    return d // 7


def pd_to_ordinal(dates) -> np.ndarray:
    import pandas as pd
    ts = pd.to_datetime(pd.Series(dates)).dt.tz_localize(None)
    # resolution-independent: floor to whole days since the epoch
    return ts.to_numpy().astype("datetime64[D]").astype("int64")


def _block_resample_index(weeks: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample whole weeks with replacement; return concatenated row indices."""
    uniq = np.unique(weeks)
    # group row indices by week
    groups = {w: np.where(weeks == w)[0] for w in uniq}
    picks = rng.choice(uniq, size=uniq.size, replace=True)
    return np.concatenate([groups[w] for w in picks])


# ---------------------------------------------------------------------------
# Weekly-block bootstrap CI for a scalar metric
# ---------------------------------------------------------------------------

def block_bootstrap_metric(
    y_true, y_score, dates, metric="pr_auc", n_boot=2000, seed=0, alpha=0.05
) -> dict:
    """Weekly-block bootstrap CI for PR-AUC (or brier) of one score vector."""
    y_true = np.asarray(y_true, int)
    y_score = np.asarray(y_score, float)
    weeks = week_ids(dates)
    rng = np.random.default_rng(seed)

    def _m(yt, ys):
        if metric == "pr_auc":
            if yt.sum() == 0 or yt.sum() == yt.size:
                return np.nan
            return average_precision_score(yt, ys)
        if metric == "brier":
            return brier_score_loss(yt, np.clip(ys, 1e-6, 1 - 1e-6))
        raise ValueError(metric)

    point = _m(y_true, y_score)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = _block_resample_index(weeks, rng)
        boot[i] = _m(y_true[idx], y_score[idx])
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "point": float(point),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "boot_mean": float(np.mean(boot)),
        "n_boot": int(boot.size),
    }


# ---------------------------------------------------------------------------
# Diebold-Mariano on daily loss differentials
# ---------------------------------------------------------------------------

def diebold_mariano(loss_a, loss_b, dates=None, hac_lag=None, n_boot=2000, seed=0, alpha=0.05) -> dict:
    """DM test on daily loss differentials d = loss_a - loss_b.

    Negative mean(d) => model A has *lower* loss (A better).
    Returns Newey-West (HAC) DM stat + two-sided p, plus a weekly-block
    bootstrap p-value and CI on mean(d).
    """
    a = np.asarray(loss_a, float)
    b = np.asarray(loss_b, float)
    d = a - b
    d = d[np.isfinite(d)]
    n = d.size
    dbar = float(np.mean(d))

    # --- Newey-West HAC variance of the mean ---
    if hac_lag is None:
        hac_lag = max(1, int(round(n ** (1.0 / 3.0))))
    dc = d - dbar
    gamma0 = float(np.mean(dc * dc))
    var = gamma0
    for k in range(1, hac_lag + 1):
        wk = 1.0 - k / (hac_lag + 1.0)
        gk = float(np.mean(dc[k:] * dc[:-k]))
        var += 2.0 * wk * gk
    se = math_sqrt(var / n)
    dm_stat = dbar / se if se > 0 else np.nan
    p_hac = float(2 * (1 - stats.norm.cdf(abs(dm_stat)))) if np.isfinite(dm_stat) else np.nan

    out = {
        "mean_diff": dbar,
        "n": int(n),
        "hac_lag": int(hac_lag),
        "dm_stat": float(dm_stat) if np.isfinite(dm_stat) else None,
        "p_hac": p_hac,
        "a_better": bool(dbar < 0),
    }

    # --- weekly-block bootstrap ---
    if dates is not None:
        weeks = week_ids(dates)
        weeks = weeks[: len(a)]  # align
        rng = np.random.default_rng(seed)
        dd = a - b
        boot = np.empty(n_boot)
        for i in range(n_boot):
            idx = _block_resample_index(weeks, rng)
            boot[i] = np.mean(dd[idx])
        lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        # two-sided bootstrap p: proportion of resamples on the opposite side of 0
        p_boot = 2.0 * min(np.mean(boot >= 0), np.mean(boot <= 0))
        out.update({
            "boot_mean_diff": float(np.mean(boot)),
            "boot_ci_lo": float(lo),
            "boot_ci_hi": float(hi),
            "p_boot": float(min(p_boot, 1.0)),
        })
    return out


def math_sqrt(x):
    return float(np.sqrt(x)) if x > 0 else 0.0


# ---------------------------------------------------------------------------
# Brier skill score
# ---------------------------------------------------------------------------

def brier_skill_score(y_true, y_prob, y_prob_ref) -> float:
    y_true = np.asarray(y_true, float)
    bs = brier_score_loss(y_true, np.clip(np.asarray(y_prob, float), 1e-6, 1 - 1e-6))
    bs_ref = brier_score_loss(y_true, np.clip(np.asarray(y_prob_ref, float), 1e-6, 1 - 1e-6))
    if bs_ref <= 0:
        return np.nan
    return float(1.0 - bs / bs_ref)


# ---------------------------------------------------------------------------
# Crossover-trend slope across thresholds
# ---------------------------------------------------------------------------

def _prauc(yt, ys):
    if yt.sum() == 0 or yt.sum() == yt.size:
        return np.nan
    return average_precision_score(yt, ys)


def crossover_trend_slope(
    thresholds, y_true_by_thr, ml_score_by_thr, etas_score_by_thr,
    dates, metric="pr_auc", n_boot=2000, seed=0, alpha=0.05,
) -> dict:
    """Slope of Delta-skill(ML - ETAS) vs threshold, with weekly-block CI.

    For each threshold t: delta_t = metric(ML) - metric(ETAS) on the test days.
    Fit delta_t ~ slope * t.  Positive slope => ML gains relative to ETAS toward
    rarer events.  Bootstrap resamples weeks jointly across all thresholds and
    recomputes every threshold's delta and the slope.
    """
    thr = np.asarray(thresholds, float)

    def _metric(yt, ys):
        if metric == "pr_auc":
            return _prauc(yt, ys)
        if metric == "brier_skill":
            # skill relative to that threshold's base rate (climatology)
            base = np.full_like(ys, yt.mean(), dtype=float)
            return brier_skill_score(yt, ys, base)
        raise ValueError(metric)

    def _slope(idx):
        deltas = []
        for t in thresholds:
            yt = y_true_by_thr[t][idx]
            d = _metric(yt, ml_score_by_thr[t][idx]) - _metric(yt, etas_score_by_thr[t][idx])
            deltas.append(d)
        deltas = np.asarray(deltas, float)
        if np.any(~np.isfinite(deltas)):
            return np.nan, deltas
        s = np.polyfit(thr, deltas, 1)[0]
        return float(s), deltas

    full_idx = np.arange(len(dates))
    point_slope, point_deltas = _slope(full_idx)

    weeks = week_ids(dates)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        idx = _block_resample_index(weeks, rng)
        boot[i], _ = _slope(idx)
    boot = boot[np.isfinite(boot)]
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    p_boot = 2.0 * min(np.mean(boot >= 0), np.mean(boot <= 0))
    return {
        "thresholds": [float(t) for t in thresholds],
        "deltas": [float(d) for d in point_deltas],
        "slope": float(point_slope),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "p_boot": float(min(p_boot, 1.0)),
        "slope_positive_sig": bool(lo > 0),
        "metric": metric,
        "n_boot": int(boot.size),
    }


# ---------------------------------------------------------------------------
# Holm-Bonferroni
# ---------------------------------------------------------------------------

def holm_bonferroni(pvals: dict, alpha=0.05) -> dict:
    """Holm step-down. Input {name: p}. Returns {name: {p, p_holm, reject}}."""
    items = [(k, v) for k, v in pvals.items() if v is not None and np.isfinite(v)]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    out = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        adj = max(adj, prev)   # enforce monotonicity
        prev = adj
        out[k] = {"p": float(p), "p_holm": float(adj), "reject": bool(adj < alpha)}
    return out
