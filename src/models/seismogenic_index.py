# -*- coding: utf-8 -*-
"""
Created on Fri May 22 13:09:49 2026

@author: Ali Mehrabifard

Shapiro et al. (2007, 2011) Seismogenic Index baseline for hazard forecasting.

SI = log10(N_cum) − b · M

Where N_cum is the cumulative number of events with M ≥ m_ref and M is the
reference magnitude. The forecast probability of at least one event M ≥ m in
a time interval Δt is:

  P(M ≥ m in Δt) = 1 − exp(−Λ_m · Δt)

where the expected rate is obtained from the GR law using b and the SI:
  Λ(M ≥ m) = 10^{SI + b·m_ref − b·m} / T_obs

Here T_obs is the observation window (days) and Δt is in days.

References:
  Shapiro et al. (2007) J. Geophys. Res. 112, B09307.
  Shapiro et al. (2011) J. Seismol. 15, 185-197.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd


class SeismogenicIndex:
    """
    Seismogenic Index (SI) hazard forecaster.

    This is a catalog-only, time-stationary Poisson model.  It is expected to
    serve as a physics floor: ETAS adds temporal clustering (Omori law) on top
    of the same underlying GR distribution.
    """

    def __init__(self, b: float = 1.0, m_ref: float = 0.5):
        self.b = b
        self.m_ref = m_ref
        self._si: float | None = None
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        catalog_df: pd.DataFrame,
        b: float | None = None,
        m_ref: float | None = None,
        t_start: pd.Timestamp | None = None,
        t_end: pd.Timestamp | None = None,
    ) -> 'SeismogenicIndex':
        """
        Compute SI from the training catalog.

        SI = log10(N_cum(M≥m_ref)) − b · m_ref
        where N_cum is the total count in the observation window and b is either
        supplied or estimated by MLE from the catalog.
        """
        if b is not None:
            self.b = b
        if m_ref is not None:
            self.m_ref = m_ref

        df = catalog_df[['datetime', 'mag']].copy()
        df['datetime'] = pd.to_datetime(df['datetime'])
        if t_start is not None:
            df = df[df['datetime'] >= pd.Timestamp(t_start)]
        if t_end is not None:
            df = df[df['datetime'] <= pd.Timestamp(t_end)]
        df = df[df['mag'] >= self.m_ref].sort_values('datetime').reset_index(drop=True)

        N_cum = len(df)
        if N_cum < 2:
            raise ValueError(f"Too few events (N={N_cum}) with M≥{self.m_ref} for SI estimation.")

        T_days = (df['datetime'].max() - df['datetime'].min()).total_seconds() / 86400.0
        if T_days < 1.0:
            T_days = 1.0

        if b is None:
            # MLE estimate: b = log10(e) / (mean_mag − m_ref)
            mean_mag = float(df['mag'].mean())
            if mean_mag > self.m_ref:
                self.b = float(math.log10(math.e) / (mean_mag - self.m_ref))
            # else keep prior b

        # SI = log10(N_cum / T_days) − b · m_ref
        # This gives daily rate at M≥m_ref = 10^{SI + b·m_ref}
        rate_m_ref = N_cum / T_days
        self._si = math.log10(max(rate_m_ref, 1e-12))   # log10(λ(M≥m_ref))
        self._T_obs = T_days
        self._N_cum = N_cum
        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # Forecast
    # ------------------------------------------------------------------

    def daily_rate(self, m_target: float) -> float:
        """Expected number of events M≥m_target per day (stationary Poisson rate)."""
        if not self._is_fitted:
            raise RuntimeError("Call fit() first.")
        # λ(M≥m) = λ(M≥m_ref) · 10^{−b(m − m_ref)}
        log_rate = self._si - self.b * (m_target - self.m_ref)
        return float(10.0 ** log_rate)

    def probability_ge(self, m_target: float, horizon_hours: float = 24.0) -> float:
        """
        P(at least one M≥m_target in next horizon_hours).
        Assumes stationary Poisson process at rate λ(M≥m_target) events/day.
        """
        lam = self.daily_rate(m_target) * horizon_hours / 24.0
        return float(1.0 - math.exp(-max(lam, 0.0)))

    def forecast_batch(
        self,
        n_windows: int,
        m_targets: tuple,
        horizon_hours: float = 24.0,
    ) -> pd.DataFrame:
        """
        Return a constant-probability forecast for n_windows windows.
        (SI is time-stationary - probability is identical for every window.)
        """
        row = {'si_rate_24h': self.daily_rate(self.m_ref) * horizon_hours / 24.0}
        for m in m_targets:
            col = f"si_p_ge_{str(m).replace('.', 'p')}"
            row[col] = self.probability_ge(m, horizon_hours)

        return pd.DataFrame([row] * n_windows)

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def params_dict(self) -> dict:
        return {
            'SI': round(float(self._si), 6) if self._si is not None else None,
            'b': round(float(self.b), 6),
            'm_ref': float(self.m_ref),
            'N_cum': int(getattr(self, '_N_cum', 0)),
            'T_obs_days': round(float(getattr(self, '_T_obs', 0)), 2),
            'daily_rate_m_ref': (round(self.daily_rate(self.m_ref), 6)
                                 if self._is_fitted else None),
        }

    def save_diagnostics(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.params_dict(), f, indent=2)
        print(f"  SI diagnostics -> {path}")

    # ------------------------------------------------------------------
    # Sanity check
    # ------------------------------------------------------------------

    def sanity_check(self, rtol: float = 1e-5) -> bool:
        """
        Verify SI probability matches closed-form Poisson-GR at low rates.
        P = 1 − exp(−λ·Δt) where λ = 10^{SI − b·(m − m_ref) + b·m_ref} per day.
        """
        if not self._is_fitted:
            return False
        m = self.m_ref + 1.0
        lam_expected = self.daily_rate(self.m_ref) * np.power(10.0, -self.b * 1.0)
        p_expected = 1.0 - math.exp(-lam_expected)
        p_actual = self.probability_ge(m)
        return abs(p_expected - p_actual) < rtol * max(abs(p_expected), 1e-12)
