# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 16:42:46 2026

@author: Ali Mehrabifard

Rolling temporal ETAS for daily exceedance forecasts. Parameters are refitted on an
expanding window at a fixed cadence (monthly or quarterly); the b-value is estimated by
Aki-Utsu maximum likelihood on the same window. Daily-maximum CDF used for CRPS:
    F(m) = exp(-Lambda_m0 * 10**(-b*(m - m0)))
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

from src.models.etas_model import ETASModel


def aki_utsu_b(mags: np.ndarray, mc: float, dmag: float = 0.1) -> float:
    """Aki (1965) / Utsu MLE b-value with magnitude-binning correction.

        b = log10(e) / (mean(m | m>=mc) - (mc - dmag/2))
    """
    m = np.asarray(mags, dtype=float)
    m = m[m >= mc]
    if m.size < 30:
        return float("nan")
    mean_m = float(m.mean())
    denom = mean_m - (mc - dmag / 2.0)
    if denom <= 0:
        return float("nan")
    return float(math.log10(math.e) / denom)


class RollingETAS:
    """Expanding-window, periodic-refit ETAS daily exceedance forecaster."""

    def __init__(
        self,
        m0: float = 0.5,
        cadence: str = "monthly",       # 'monthly' | 'quarterly'
        lookback_days: float = 30.0,
        n_fit_max: int = 3000,
        maxiter: int = 400,
        estimate_b: bool = True,
        dmag: float = 0.1,
        alpha_mode: str | float | None = None,
    ):
        self.m0 = m0
        self.cadence = cadence
        self.lookback_days = lookback_days
        self.n_fit_max = n_fit_max
        self.maxiter = maxiter
        self.estimate_b = estimate_b
        self.dmag = dmag
        # alpha_mode: None => free MLE (legacy, unidentified; collapses to bound);
        #   "b_ln10" => pin alpha = b*ln(10) per refit (theory alpha=b relation);
        #   float => pin alpha to that constant. Gate-2.5 audit fix (2026-07-18).
        self.alpha_mode = alpha_mode
        self.refits_: dict = {}          # refit_date -> params dict
        self._t_ref: pd.Timestamp | None = None

    # ------------------------------------------------------------------
    def _refit_dates(self, first_instant: pd.Timestamp, last_instant: pd.Timestamp) -> list[pd.Timestamp]:
        """Month/quarter-start boundaries covering [first_instant, last_instant].

        Includes the boundary at/just before ``first_instant`` so day 1 has a fit.
        """
        step = 1 if self.cadence == "monthly" else 3
        # start at the month-start on/before the first instant
        start = pd.Timestamp(year=first_instant.year, month=first_instant.month, day=1)
        if self.cadence == "quarterly":
            q_month = 3 * ((first_instant.month - 1) // 3) + 1
            start = pd.Timestamp(year=first_instant.year, month=q_month, day=1)
        dates = []
        d = start
        while d <= last_instant:
            dates.append(d)
            d = d + pd.DateOffset(months=step)
        return dates

    # ------------------------------------------------------------------
    def fit_rolling(self, catalog_df: pd.DataFrame, forecast_instants: pd.Series) -> "RollingETAS":
        """Fit one ETAS per refit boundary on events strictly before it."""
        cat = catalog_df[["datetime", "mag"]].copy()
        cat["datetime"] = pd.to_datetime(cat["datetime"]).dt.tz_localize(None)
        cat = cat[cat["mag"] >= self.m0].sort_values("datetime").reset_index(drop=True)
        self._t_ref = cat["datetime"].iloc[0]

        instants = pd.to_datetime(pd.Series(forecast_instants)).dt.tz_localize(None)
        refit_dates = self._refit_dates(instants.min(), instants.max())

        cat_t = cat["datetime"].values
        for rd in refit_dates:
            hist = cat[cat_t < np.datetime64(rd)]
            if len(hist) < 200:
                warnings.warn(f"RollingETAS: only {len(hist)} events before {rd.date()}; skipping refit.")
                continue
            fit_hist = hist.tail(self.n_fit_max)
            # b first (needed if alpha is pinned to b*ln10)
            b_hat = aki_utsu_b(hist["mag"].values, self.m0, self.dmag)
            # resolve fixed alpha for this refit
            fix_alpha = None
            if self.alpha_mode == "b_ln10":
                b_for_alpha = b_hat if np.isfinite(b_hat) else 1.0
                fix_alpha = float(b_for_alpha * math.log(10.0))
            elif isinstance(self.alpha_mode, (int, float)):
                fix_alpha = float(self.alpha_mode)
            model = ETASModel(m0=self.m0)
            model.fit(
                fit_hist, m0=self.m0,
                lookback_days=self.lookback_days,
                n_fit_max=self.n_fit_max,
                maxiter=self.maxiter,
                fix_alpha=fix_alpha,
            )
            b = model.b
            if self.estimate_b and np.isfinite(b_hat):
                b = b_hat
            self.refits_[rd] = dict(
                mu=model.mu, K=model.K, alpha=model.alpha, c=model.c, p=model.p,
                b=float(b), b_temporal=float(model.b), n_fit=int(model._fit_n_events),
                ll_gain=float(model.log_likelihood_improvement()),
            )
        if not self.refits_:
            raise RuntimeError("RollingETAS: no successful refits.")
        return self

    # ------------------------------------------------------------------
    def _params_for(self, instant: pd.Timestamp) -> dict:
        """Most recent refit whose boundary is <= the forecast instant."""
        avail = [d for d in self.refits_ if d <= instant]
        if not avail:
            avail = [min(self.refits_)]   # fall back to earliest
        return self.refits_[max(avail)]

    # ------------------------------------------------------------------
    def forecast_days(
        self,
        forecast_instants: pd.Series,
        catalog_df: pd.DataFrame,
        thresholds: tuple,
        horizon_hours: float = 24.0,
    ) -> pd.DataFrame:
        """Per-day exceedance probs + rate + b, using the rolling params."""
        if not self.refits_:
            raise RuntimeError("Call fit_rolling() first.")
        cat = catalog_df[["datetime", "mag"]].copy()
        cat["datetime"] = pd.to_datetime(cat["datetime"]).dt.tz_localize(None)
        cat = cat[cat["mag"] >= self.m0].sort_values("datetime").reset_index(drop=True)
        t_ref = self._t_ref
        cat_t = (cat["datetime"] - t_ref).dt.total_seconds().values / 86400.0
        cat_m = cat["mag"].values.astype(float)

        instants = pd.to_datetime(pd.Series(forecast_instants)).dt.tz_localize(None).reset_index(drop=True)
        h_days = horizon_hours / 24.0

        rows = []
        for inst in instants:
            par = self._params_for(inst)
            mu, K, alpha, c, p, b = par["mu"], par["K"], par["alpha"], par["c"], par["p"], par["b"]
            t_start = (inst - t_ref).total_seconds() / 86400.0
            t_end = t_start + h_days
            t_lb = t_start - self.lookback_days
            mask = (cat_t < t_start) & (cat_t >= t_lb)
            hist_t = cat_t[mask]
            hist_m = cat_m[mask]

            lam = mu * h_days
            if hist_t.size:
                prod = K * np.power(10.0, alpha * (hist_m - self.m0))
                p1 = 1.0 - p
                if abs(p - 1.0) < 1e-6:
                    contrib = prod * (np.log(np.maximum(t_end - hist_t + c, 1e-30))
                                      - np.log(np.maximum(t_start - hist_t + c, 1e-30)))
                else:
                    upper = np.power(np.maximum(t_end - hist_t + c, 1e-30), p1)
                    lower = np.power(np.maximum(t_start - hist_t + c, 1e-30), p1)
                    contrib = prod * (upper - lower) / p1
                lam += float(contrib.sum())
            lam = max(lam, 0.0)

            row = {
                "forecast_instant": inst,
                "etas_lambda_m0": lam,
                "etas_b": b, "etas_mu": mu, "etas_K": K, "etas_alpha": alpha,
                "etas_c": c, "etas_p": p,
            }
            for m in thresholds:
                lam_m = lam * np.power(10.0, -b * (m - self.m0))
                row[f"etas_p_ge_{str(m).replace('.', 'p')}"] = float(1.0 - np.exp(-max(lam_m, 0.0)))
            rows.append(row)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    @staticmethod
    def daily_cdf(lambda_m0: np.ndarray, b: np.ndarray, m0: float, grid: np.ndarray) -> np.ndarray:
        """Analytic daily-max exceedance CDF on a magnitude grid.

        F(m) = P(M_max < m) = exp(-Lambda(m)),  Lambda(m)=Lambda_m0*10^(-b(m-m0)).
        Returns array (n_days, n_grid).  For m < m0 the exceedance model is
        undefined; F is clamped to F(m0) there (irrelevant to the z>=3 tail).
        """
        lam = np.asarray(lambda_m0, float)[:, None]
        bb = np.asarray(b, float)[:, None]
        g = np.asarray(grid, float)[None, :]
        gg = np.maximum(g, m0)
        lam_m = lam * np.power(10.0, -bb * (gg - m0))
        return np.exp(-np.maximum(lam_m, 0.0))
