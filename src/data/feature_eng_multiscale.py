# -*- coding: utf-8 -*-
"""
Created on Sat May 23 11:58:34 2026

@author: Ali Mehrabifard

Time-indexed rolling feature computation for multi-scale streams M and L.

Stream M (medium): 24-h rolling window, 1-h step  -> ~87 k rows
Stream L (long):   30-d rolling window, 1-d step  -> ~3.6 k rows

Both are computed from the raw catalog (not the event-indexed 41-feature cache).
Features are a simplified subset of the 41-col pipeline that avoids O(n²) primitives
(no dc_value, no full NND eta) for stream L where windows contain ~1100 events.
"""
from __future__ import annotations

import math
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ── per-stream feature columns ────────────────────────────────────────────────

STREAM_M_FEATURE_COLS = [
    "b_value", "mc", "event_rate", "moment_rate",
    "std_z", "std_dt", "cov_dt", "shannon_h", "am_value",
]

STREAM_L_FEATURE_COLS = [
    "b_value", "mc", "event_rate", "moment_rate",
    "std_z", "max_mag", "mean_mag", "shannon_h",
]

# Convertito-compatible 11-column subset (constant used by run_convertito_baseline.py)
CONVERTITO_FEATURE_COLS = [
    "b_value", "b_value_err", "mc", "max_mag", "moment_rate",
    "total_duration_days", "std_dt", "mean_dt", "dc_value", "eta", "shannon_h",
]


# ── seismic primitives ────────────────────────────────────────────────────────

def _gr_params_simple(mags: np.ndarray, mbin: float = 0.1):
    """Gutenberg-Richter (Aki-Utsu MLE). Returns (b, b_err, mc, a) or Nones."""
    mags = np.asarray(mags, dtype=float)
    if len(mags) < 5:
        return np.nan, np.nan, np.nan, np.nan
    mn = mags.min()
    # Mc = max-curvature
    bins = np.arange(mn, mags.max() + mbin, mbin)
    hist, _ = np.histogram(mags, bins=bins)
    if len(hist) == 0 or hist.max() == 0:
        return np.nan, np.nan, np.nan, np.nan
    mc = bins[np.argmax(hist)] + mbin / 2.0
    above = mags[mags >= mc]
    if len(above) < 2:
        return np.nan, np.nan, np.nan, np.nan
    m_mean = above.mean()
    n = len(above)
    b = math.log10(math.e) / (m_mean - (mc - mbin / 2.0))
    if b <= 0:
        return np.nan, np.nan, np.nan, np.nan
    term = np.sum((above - m_mean) ** 2) / max(n * (n - 1), 1)
    b_err = 2.30 * b ** 2 * math.sqrt(max(term, 0.0))
    a = math.log10(n) + b * mc
    return float(b), float(b_err), float(mc), float(a)


def _shannon_h_simple(z_vals: np.ndarray, cells: int = 10) -> float:
    """Normalized 1-D Shannon entropy of z distribution."""
    if len(z_vals) < 2:
        return np.nan
    hist, _ = np.histogram(z_vals, bins=cells)
    total = hist.sum()
    if total == 0:
        return np.nan
    pk = hist / total
    pk_pos = pk[pk > 0]
    H = -np.sum(pk_pos * np.log(pk_pos))
    H_max = math.log(cells)
    return float(H / H_max) if H_max > 0 else np.nan


def _am_value_simple(mags: np.ndarray, b: float, a: float, mc: float,
                     mbin: float = 0.1) -> float:
    """AM-slope (branch distance metric) - simplified for multiscale use."""
    if not np.isfinite(b) or b <= 0 or not np.isfinite(a):
        return np.nan
    mags_above = mags[mags >= mc]
    if len(mags_above) < 3:
        return np.nan
    bins = np.arange(mc, mags_above.max() + mbin, mbin)
    hist, _ = np.histogram(mags_above, bins=bins)
    cum = np.cumsum(hist[::-1])[::-1]
    valid = cum > 0
    if valid.sum() < 2:
        return np.nan
    mag_c = (bins[:-1] + mbin / 2.0)[valid]
    cum_v = cum[valid].astype(float)
    predicted = 10.0 ** (a - b * mag_c)
    dev = np.log10(np.maximum(cum_v, 1e-9)) - np.log10(np.maximum(predicted, 1e-9))
    return float(np.mean(np.abs(dev)))


# ── per-window feature row ────────────────────────────────────────────────────

def _compute_window_M(w: pd.DataFrame) -> dict | None:
    """Compute stream-M features from a 24-h event window."""
    if len(w) < 5:
        return None
    mags = w["mag"].values
    z = w["z_km"].values
    dt_s = np.diff(np.sort(w["datetime"].values).astype(np.int64)) / 1e9 / 86400

    b, b_err, mc, a = _gr_params_simple(mags)
    moment_rate = float(np.sum(np.power(10.0, 1.5 * mags + 4.8)))
    event_rate = float(len(w))
    std_z = float(np.std(z)) if len(z) > 1 else np.nan
    std_dt = float(np.std(dt_s)) if len(dt_s) > 0 else np.nan
    mean_dt = float(np.mean(dt_s)) if len(dt_s) > 0 else np.nan
    cov_dt = std_dt / max(mean_dt, 1e-9) if np.isfinite(std_dt) and np.isfinite(mean_dt) else np.nan
    shannon_h = _shannon_h_simple(z)
    am_value = _am_value_simple(mags, b, a, mc) if np.isfinite(b) else np.nan

    return {
        "b_value": b, "mc": mc, "event_rate": event_rate,
        "moment_rate": moment_rate, "std_z": std_z, "std_dt": std_dt,
        "cov_dt": cov_dt, "shannon_h": shannon_h, "am_value": am_value,
    }


def _compute_window_L(w: pd.DataFrame) -> dict | None:
    """Compute stream-L features from a 30-d event window (skips heavy O(n²) ops)."""
    if len(w) < 10:
        return None
    mags = w["mag"].values
    z = w["z_km"].values

    b, _, mc, a = _gr_params_simple(mags)
    moment_rate = float(np.sum(np.power(10.0, 1.5 * mags + 4.8)))
    event_rate = float(len(w))
    std_z = float(np.std(z)) if len(z) > 1 else np.nan
    max_mag = float(mags.max())
    mean_mag = float(mags.mean())
    shannon_h = _shannon_h_simple(z)

    return {
        "b_value": b, "mc": mc, "event_rate": event_rate,
        "moment_rate": moment_rate, "std_z": std_z,
        "max_mag": max_mag, "mean_mag": mean_mag, "shannon_h": shannon_h,
    }


# ── main computation ──────────────────────────────────────────────────────────

def compute_time_features(
    catalog_df: pd.DataFrame,
    *,
    window: str,
    step: str,
    feature_kind: str,  # 'M' or 'L'
    t_start: pd.Timestamp | None = None,
    t_end: pd.Timestamp | None = None,
    n_jobs: int = 1,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Compute time-indexed rolling features from the catalog.

    Parameters
    ----------
    catalog_df   : raw catalog with columns [datetime, x_km, y_km, z_km, mag].
    window       : rolling window width  e.g. '24h', '30D'
    step         : step between windows  e.g. '1h', '1D'
    feature_kind : 'M' (9 features) or 'L' (8 features)
    t_start      : first window end-time (default: catalog start + window)
    t_end        : last  window end-time (default: catalog end)
    n_jobs       : parallel workers (1 = single-threaded; safe for limited CPU)
    verbose      : print progress

    Returns
    -------
    pd.DataFrame indexed by window_end_time (sorted ascending).
    """
    df = catalog_df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.tz_localize(None)
    df = df.sort_values("datetime").reset_index(drop=True)

    window_td = pd.Timedelta(window)
    step_td   = pd.Timedelta(step)

    t_min = df["datetime"].min()
    t_max = df["datetime"].max()
    if t_start is None:
        t_start = t_min + window_td
    if t_end is None:
        t_end = t_max

    timestamps = pd.date_range(start=t_start, end=t_end, freq=step_td)
    n = len(timestamps)
    if verbose:
        print(f"  compute_time_features [{feature_kind}]: {n:,} windows  "
              f"(window={window}, step={step})")

    compute_fn = _compute_window_M if feature_kind == "M" else _compute_window_L
    times_np = df["datetime"].values  # numpy datetime64 for fast searchsorted

    t0 = time.time()

    def _one(t_end_ts: pd.Timestamp) -> dict | None:
        t_s = t_end_ts - window_td
        # Efficient slice via searchsorted
        lo = np.searchsorted(times_np, np.datetime64(t_s, "ns"), side="left")
        hi = np.searchsorted(times_np, np.datetime64(t_end_ts, "ns"), side="right")
        if hi <= lo:
            return None
        w = df.iloc[lo:hi]
        row = compute_fn(w)
        if row is not None:
            row["window_end_time"] = t_end_ts
        return row

    if n_jobs == 1:
        results = []
        for i, ts in enumerate(timestamps):
            r = _one(ts)
            if r is not None:
                results.append(r)
            if verbose and (i + 1) % 5000 == 0:
                elapsed = time.time() - t0
                print(f"    {i+1:,}/{n:,}  {elapsed:.0f}s elapsed")
    else:
        from joblib import Parallel, delayed
        all_rows = Parallel(n_jobs=n_jobs, verbose=0, prefer="threads")(
            delayed(_one)(ts) for ts in timestamps
        )
        results = [r for r in all_rows if r is not None]

    if verbose:
        print(f"    Done in {time.time()-t0:.1f}s. Valid windows: {len(results):,}/{n:,}")

    if not results:
        cols = STREAM_M_FEATURE_COLS if feature_kind == "M" else STREAM_L_FEATURE_COLS
        return pd.DataFrame(columns=["window_end_time"] + cols).set_index("window_end_time")

    out = pd.DataFrame(results).set_index("window_end_time").sort_index()
    feat_cols = STREAM_M_FEATURE_COLS if feature_kind == "M" else STREAM_L_FEATURE_COLS
    for col in feat_cols:
        if col not in out.columns:
            out[col] = np.nan
    return out[feat_cols]


def load_or_compute_stream(
    catalog_df: pd.DataFrame,
    cache_path: str,
    *,
    window: str,
    step: str,
    feature_kind: str,
    n_jobs: int = 1,
    force_recompute: bool = False,
    verbose: bool = True,
) -> pd.DataFrame:
    """Load cached stream features or compute and save them."""
    if not force_recompute and os.path.exists(cache_path):
        if verbose:
            print(f"  Loading cached {feature_kind}-stream: {cache_path}")
        df = pd.read_parquet(cache_path)
        df.index = pd.to_datetime(df.index)
        return df

    df = compute_time_features(
        catalog_df,
        window=window,
        step=step,
        feature_kind=feature_kind,
        n_jobs=n_jobs,
        verbose=verbose,
    )
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    df.to_parquet(cache_path)
    if verbose:
        print(f"  Saved {feature_kind}-stream -> {cache_path}  ({len(df):,} rows)")
    return df
