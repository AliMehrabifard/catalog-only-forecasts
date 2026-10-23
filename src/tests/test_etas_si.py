# -*- coding: utf-8 -*-
"""
Created on Fri May 22 13:14:19 2026

@author: Ali Mehrabifard

Quick unit tests for ETASModel and SeismogenicIndex.
"""
import os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import warnings; warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

from src.models.etas_model import ETASModel
from src.models.seismogenic_index import SeismogenicIndex


def make_synthetic_catalog(seed=42, n=500, rate=5.0, b=1.0, m0=0.5):
    """Generate a homogeneous Poisson catalog with GR magnitudes."""
    rng = np.random.default_rng(seed)
    times = np.sort(np.cumsum(rng.exponential(1.0 / rate, n)))
    mags  = rng.exponential(1.0 / np.log(10.0) * (1.0 / b), n) + m0
    return pd.DataFrame({
        'datetime': pd.Timestamp('2010-01-01') + pd.to_timedelta(times, unit='D'),
        'mag': mags, 'x_km': 0.0, 'y_km': 0.0, 'z_km': 0.0,
    })


def test_etas_model():
    df = make_synthetic_catalog()
    print(f"Catalog: {len(df)} events  "
          f"[{df['datetime'].min().date()} -> {df['datetime'].max().date()}]")

    model = ETASModel(m0=0.5)
    model.fit(df, m0=0.5, lookback_days=30, n_fit_max=500, maxiter=300)

    p = model.params_dict()
    ll = model.log_likelihood_improvement()
    print(f"mu={p['mu']:.4e}  K={p['K']:.4f}  alpha={p['alpha']:.3f}  "
          f"c={p['c']:.4f}  p={p['p']:.3f}  b={p['b']:.3f}")
    print(f"LL improvement vs Poisson: {ll:.2f}")

    assert model._is_fitted, "model not fitted"
    assert 0 < p['K'] <= 2.8, f"K out of range: {p['K']}"
    assert 1.0 < p['p'] <= 8.5, f"p out of range: {p['p']}"

    # Forecast test
    t_start = df['datetime'].max() + pd.Timedelta(days=1)
    fdf = model.forecast_batch(
        pd.Series([t_start, t_start + pd.Timedelta(days=1)]),
        (2.0, 3.0), df, horizon_hours=24.0, lookback_days=30.0,
    )
    print(fdf.to_string(index=False))

    assert fdf['etas_rate_24h'].notna().all(), "NaN in etas_rate_24h"
    assert np.all(fdf['etas_p_ge_2p0'].between(0, 1)), "P(M>=2) out of [0,1]"
    assert np.all(fdf['etas_p_ge_3p0'].between(0, 1)), "P(M>=3) out of [0,1]"
    assert np.all(fdf['etas_p_ge_2p0'] >= fdf['etas_p_ge_3p0']), "P(M>=2) < P(M>=3)"
    print("ETASModel unit test PASSED")


def test_seismogenic_index():
    df = make_synthetic_catalog()

    si = SeismogenicIndex(m_ref=0.5)
    si.fit(df)
    print(f"SI params: {si.params_dict()}")

    assert si.sanity_check(), "SI sanity check failed"
    p20 = si.probability_ge(2.0)
    p30 = si.probability_ge(3.0)
    p40 = si.probability_ge(4.0)
    assert 0 <= p40 <= p30 <= p20 <= 1, f"SI probs not monotone: {p20:.4f} {p30:.4f} {p40:.4f}"
    print(f"P(M>=2.0)={p20:.4f}  P(M>=3.0)={p30:.4f}  P(M>=4.0)={p40:.4f}")

    # Batch forecast should be constant (time-stationary)
    fdf = si.forecast_batch(n_windows=5, m_targets=(2.0, 3.0))
    assert fdf['si_p_ge_2p0'].nunique() == 1, "SI not time-stationary"
    print("SeismogenicIndex unit test PASSED")


if __name__ == '__main__':
    test_etas_model()
    test_seismogenic_index()
