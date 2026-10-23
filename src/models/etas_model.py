# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 16:42:23 2026

@author: Ali Mehrabifard

Temporal ETAS (Epidemic-Type Aftershock Sequence) implementation.

Model:
  λ(t | H_t) = μ + Σ_{i: t_i<t} K · 10^{α(m_i − m0)} · (t − t_i + c)^{−p}
  P(M ≥ m) = 10^{−b(m − m0)}  (Gutenberg-Richter magnitude distribution)

Forecast:
  P(at least one M≥m in [t, t+Δ]) = 1 − exp(−Λ(t, t+Δ) · 10^{−b(m − m0)})
  where Λ(t, t+Δ) = ∫_t^{t+Δ} λ(s) ds  (analytic form)

Fitting:
  MLE via L-BFGS-B in log-space (ensures positivity for μ, K, c; p > 1 via
  p = 1 + exp(log_p_minus1); b and α unconstrained but initialised positive).
  Fitting is capped at n_fit_max events for numerical tractability.

References:
  Ogata (1988) J. Am. Stat. Assoc. 83, 9-27.
  Helmstetter & Sornette (2002) Phys. Rev. E 66, 061104.
"""
from __future__ import annotations

import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _to_days(series: pd.Series, t_ref: pd.Timestamp) -> np.ndarray:
    return (pd.to_datetime(series) - t_ref).dt.total_seconds().values / 86400.0


class ETASModel:
    """Temporal ETAS model fit by MLE, with vectorised 24-h hazard forecasting."""

    def __init__(
        self,
        mu: float = 1e-3,
        K: float = 0.01,
        alpha: float = 2.0,
        c: float = 0.01,
        p: float = 1.1,
        b: float = 1.0,
        m0: float = 0.5,
    ):
        self.mu = mu
        self.K = K
        self.alpha = alpha
        self.c = c
        self.p = p
        self.b = b
        self.m0 = m0
        self._is_fitted = False
        self._t_ref: pd.Timestamp | None = None

    # ------------------------------------------------------------------
    # Parameter packing / unpacking (log-space for positivity)
    # ------------------------------------------------------------------

    def _pack(self) -> np.ndarray:
        return np.array([
            np.log(max(self.mu,          1e-12)),
            np.log(max(self.K,           1e-12)),
            float(self.alpha),
            np.log(max(self.c,           1e-12)),
            np.log(max(self.p - 1.0,     1e-8)),   # p = 1 + exp(x) > 1
            float(self.b),
        ], dtype=np.float64)

    @staticmethod
    def _unpack(theta: np.ndarray) -> tuple:
        log_mu, log_K, alpha, log_c, log_pm1, b = theta
        return (
            np.exp(log_mu),
            np.exp(log_K),
            float(alpha),
            np.exp(log_c),
            1.0 + np.exp(log_pm1),
            float(b),
        )

    # ------------------------------------------------------------------
    # Core intensity computation (with lookback window)
    # ------------------------------------------------------------------

    @staticmethod
    def _intensities(
        t: np.ndarray,
        m: np.ndarray,
        m0: float,
        mu: float,
        K: float,
        alpha: float,
        c: float,
        p: float,
        lookback_days: float,
    ) -> np.ndarray:
        """
        λ(t_i) for each event i, summing triggers from events in [t_i-lookback, t_i).
        Operates in a Python loop so N_fit must be ≤ ~10k for acceptable speed.
        """
        N = len(t)
        starts = np.searchsorted(t, t - lookback_days)  # first event in lookback window
        intensities = np.full(N, mu, dtype=np.float64)

        for i in range(N):
            j0 = int(starts[i])
            if j0 >= i:
                continue
            dt = t[i] - t[j0:i]
            prod = K * np.power(10.0, alpha * (m[j0:i] - m0))
            decay = np.power(dt + c, -p)
            intensities[i] += float((prod * decay).sum())

        return intensities

    @staticmethod
    def _integrated_omori(
        t_hist: np.ndarray,
        m_hist: np.ndarray,
        m0: float,
        K: float,
        alpha: float,
        c: float,
        p: float,
        t_start: float,
        t_end: float,
    ) -> float:
        """
        Σ_i K·10^{α(m_i-m0)} · ∫_{t_start}^{t_end} (t-t_i+c)^{-p} dt
        = Σ_i K·10^{α(m_i-m0)} · [(t_end-t_i+c)^{1-p} − (t_start-t_i+c)^{1-p}] / (1-p)
        Only uses history events where t_hist < t_start.
        """
        mask = t_hist < t_start
        if not mask.any():
            return 0.0
        t_h = t_hist[mask]
        m_h = m_hist[mask]
        prod = K * np.power(10.0, alpha * (m_h - m0))
        p1 = 1.0 - p  # negative since p > 1
        upper = np.power(t_end   - t_h + c, p1)
        lower = np.power(t_start - t_h + c, p1)
        return float(np.sum(prod * (upper - lower) / p1))

    # ------------------------------------------------------------------
    # Log-likelihood
    # ------------------------------------------------------------------

    @staticmethod
    def _etas_bounds() -> list[tuple]:
        return [
            (-15.0, 5.0),    # log_mu:   mu in [3e-7, 150]
            (-10.0, 1.0),    # log_K:    K  in [4.5e-5, 2.7]
            (0.5,   4.0),    # alpha
            (-10.0, 0.0),    # log_c:    c  in [4.5e-5, 1.0] day
            (-6.0,  2.0),    # log_pm1:  p  in [1.002, 8.4]
            (0.5,   3.0),    # b
        ]

    @staticmethod
    def _compensator_integral(
        t: np.ndarray,
        m: np.ndarray,
        m0: float,
        K: float,
        alpha: float,
        c: float,
        p: float,
        T: float,
    ) -> float:
        """
        Σ_i K·10^{α(m_i-m0)} · ∫_0^{T-t_i} (τ+c)^{-p} dτ
        Uses log approximation when p is near 1 to avoid 0/0.
        """
        prod = K * np.power(10.0, alpha * (m - m0))
        if abs(p - 1.0) < 1e-6:
            # ∫_c^{T-t+c} u^{-1} du = log((T-t+c)/c)
            vals = prod * np.log((T - t + c) / c)
        else:
            p1 = 1.0 - p
            tail_T = np.power(np.maximum(T - t + c, 1e-30), p1)
            tail_c = np.power(c, p1)
            vals = prod * (tail_T - tail_c) / p1
        return float(np.sum(vals))

    def _neg_log_likelihood(
        self,
        theta: np.ndarray,
        t: np.ndarray,
        m: np.ndarray,
        T: float,
        t0: float,
        lookback_days: float,
    ) -> float:
        mu, K, alpha, c, p, b = self._unpack(theta)

        if any(v <= 0 for v in (mu, K, alpha, c, p - 1.0, b)):
            return 1e12

        lam = self._intensities(t, m, self.m0, mu, K, alpha, c, p, lookback_days)
        if not np.all(np.isfinite(lam)) or np.any(lam <= 0):
            return 1e12
        log_sum = float(np.sum(np.log(lam)))
        if not np.isfinite(log_sum):
            return 1e12

        # Compensator: μ·(T-t0) + Σ integral
        Lambda = (mu * (T - t0)
                  + self._compensator_integral(t, m, self.m0, K, alpha, c, p, T))
        if not np.isfinite(Lambda) or Lambda < 0:
            return 1e12

        result = -(log_sum - Lambda)
        return result if np.isfinite(result) else 1e12

    def _poisson_nll(self, t: np.ndarray, T: float, t0: float) -> float:
        """NLL of a homogeneous Poisson process (for comparison)."""
        N = len(t)
        if N < 2:
            return np.inf
        mu_hat = N / max(T - t0, 1e-6)
        return -(N * np.log(mu_hat + 1e-12) - mu_hat * (T - t0))

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        catalog_df: pd.DataFrame,
        m0: float | None = None,
        t_start: pd.Timestamp | None = None,
        t_end: pd.Timestamp | None = None,
        lookback_days: float = 60.0,
        n_fit_max: int = 8000,
        maxiter: int = 400,
        fix_alpha: float | None = None,
    ) -> 'ETASModel':
        """
        Fit ETAS parameters by MLE on catalog_df events.

        Parameters
        ----------
        m0            : completeness magnitude (kept from __init__ if None)
        t_start / end : restrict catalog to this window
        lookback_days : lookback for trigger sum (reduces O(N²) to O(N·W))
        n_fit_max     : cap on number of events used for fitting
        maxiter       : scipy L-BFGS-B max iterations
        fix_alpha     : if not None, hold the productivity exponent alpha FIXED at
                        this value and fit only (mu, K, c, p).  The temporal-only
                        MLE cannot identify alpha (it collapses to the lower bound,
                        driving lambda by tiny-event count instead of large-event
                        productivity); pinning alpha to a theory value (e.g. b*ln10)
                        is the standard remedy.  Gate-2.5 audit fix (2026-07-18).
        """
        if m0 is not None:
            self.m0 = m0
        if fix_alpha is not None:
            self.alpha = float(fix_alpha)

        df = catalog_df[['datetime', 'mag']].copy()
        df['datetime'] = pd.to_datetime(df['datetime'])
        df = df[df['mag'] >= self.m0].sort_values('datetime').reset_index(drop=True)
        if t_start is not None:
            df = df[df['datetime'] >= pd.Timestamp(t_start)]
        if t_end is not None:
            df = df[df['datetime'] <= pd.Timestamp(t_end)]

        if len(df) < 20:
            warnings.warn(f"ETAS fit: only {len(df)} events with m≥{self.m0}; skipping fit.")
            return self

        # Cap for tractability: use most recent n_fit_max events
        if len(df) > n_fit_max:
            df = df.tail(n_fit_max).reset_index(drop=True)

        self._t_ref = df['datetime'].iloc[0]
        t_arr = _to_days(df['datetime'], self._t_ref)
        m_arr = df['mag'].values.astype(np.float64)
        T = float(t_arr[-1]) + 1e-6

        self._poisson_nll_val = self._poisson_nll(t_arr, T, 0.0)

        theta0 = self._pack()
        bounds = self._etas_bounds()
        if fix_alpha is not None:
            # lock alpha (theta index 2) at the fixed value: equal bounds pin it
            theta0[2] = float(fix_alpha)
            bounds[2] = (float(fix_alpha), float(fix_alpha))
        result = minimize(
            self._neg_log_likelihood,
            theta0,
            args=(t_arr, m_arr, T, 0.0, lookback_days),
            method='L-BFGS-B',
            bounds=bounds,
            options={'maxiter': maxiter, 'ftol': 1e-10, 'gtol': 1e-6},
        )

        if not result.success:
            warnings.warn(f"ETAS MLE did not fully converge: {result.message}")

        self.mu, self.K, self.alpha, self.c, self.p, self.b = self._unpack(result.x)
        self._fit_nll = float(result.fun)
        self._fit_n_events = len(df)
        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Forecast
    # ------------------------------------------------------------------

    def forecast_batch(
        self,
        window_end_times: pd.Series,
        m_targets: tuple,
        catalog_df: pd.DataFrame,
        horizon_hours: float = 24.0,
        lookback_days: float = 60.0,
    ) -> pd.DataFrame:
        """
        Compute P(M≥m) for each window_end_time in a vectorised batch.

        Returns DataFrame with columns:
          window_end_time, etas_rate_24h, etas_p_ge_{mXpY}, ...
        """
        if not self._is_fitted:
            raise RuntimeError("Call fit() before forecast_batch().")

        cat = catalog_df[['datetime', 'mag']].copy()
        cat['datetime'] = pd.to_datetime(cat['datetime'])
        cat = cat[cat['mag'] >= self.m0].sort_values('datetime')

        t_ref = self._t_ref
        cat_t = _to_days(cat['datetime'], t_ref)
        cat_m = cat['mag'].values.astype(np.float64)

        mu, K, alpha, c, p, b = self.mu, self.K, self.alpha, self.c, self.p, self.b
        h_days = horizon_hours / 24.0
        p1 = 1.0 - p  # negative

        rows = []
        times_pd = pd.to_datetime(window_end_times).reset_index(drop=True)

        for t_end_pd in times_pd:
            t_start_d = (t_end_pd - t_ref).total_seconds() / 86400.0
            t_end_d   = t_start_d + h_days

            # History: events within lookback window before t_start
            t_lb = t_start_d - lookback_days
            mask = (cat_t < t_start_d) & (cat_t >= t_lb)
            hist_t = cat_t[mask]
            hist_m = cat_m[mask]

            # Background contribution
            Lambda_m0 = mu * h_days

            # Triggered contribution from history events
            if len(hist_t) > 0:
                prod = K * np.power(10.0, alpha * (hist_m - self.m0))
                if abs(p - 1.0) < 1e-6:
                    contrib = prod * (np.log(np.maximum(t_end_d - hist_t + c, 1e-30))
                                      - np.log(np.maximum(t_start_d - hist_t + c, 1e-30)))
                else:
                    upper = np.power(np.maximum(t_end_d   - hist_t + c, 1e-30), p1)
                    lower = np.power(np.maximum(t_start_d - hist_t + c, 1e-30), p1)
                    contrib = prod * (upper - lower) / p1
                Lambda_m0 += float(np.sum(contrib))

            Lambda_m0 = max(Lambda_m0, 0.0)

            row: dict = {
                'window_end_time': t_end_pd,
                'etas_rate_24h': Lambda_m0,
            }
            for m in m_targets:
                col = f"etas_p_ge_{str(m).replace('.', 'p')}"
                Lambda_m = Lambda_m0 * np.power(10.0, -b * (m - self.m0))
                row[col] = float(1.0 - np.exp(-max(Lambda_m, 0.0)))

            rows.append(row)

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Diagnostics helpers
    # ------------------------------------------------------------------

    def params_dict(self) -> dict:
        return {
            'mu': round(float(self.mu), 8),
            'K': round(float(self.K), 8),
            'alpha': round(float(self.alpha), 6),
            'c': round(float(self.c), 8),
            'p': round(float(self.p), 6),
            'b': round(float(self.b), 6),
            'm0': float(self.m0),
        }

    def log_likelihood_improvement(self) -> float:
        """ETAS NLL improvement over homogeneous Poisson (positive = better)."""
        if not self._is_fitted:
            return float('nan')
        return float(self._poisson_nll_val - self._fit_nll)

    def save_diagnostics(self, path: str) -> None:
        d = self.params_dict()
        d['fit_nll'] = round(float(self._fit_nll), 4)
        d['poisson_nll'] = round(float(self._poisson_nll_val), 4)
        d['ll_improvement'] = round(self.log_likelihood_improvement(), 4)
        d['n_events_fit'] = int(getattr(self, '_fit_n_events', 0))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(d, f, indent=2)
        print(f"  ETAS diagnostics -> {path}")
