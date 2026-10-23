# -*- coding: utf-8 -*-
"""
Created on Thu May 21 11:30:15 2026

@author: Ali Mehrabifard

Windowed seismic feature engineering (window_size = 200 events).
Produces 31 features per event. Caches to parquet.

Feature list (snake_case):
  Core (16): b_value, b_value_err, am_value, mc, a_value, mag_range, max_mag,
             delta_t_days, total_duration_days, dc_value, shannon_h, moment_rate,
             eta, gr_area, fdm_area, diff_area
  Extended (15): mean_mag, median_mag, std_mag, mean_dt, std_dt, event_rate,
                 centroid_x, centroid_y, centroid_z, std_x, std_y, std_z,
                 total_energy, mean_energy, unscaled_duration
"""
import os
import math
import time
import warnings
from collections import deque
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from joblib import Parallel, delayed

warnings.filterwarnings('ignore')

# --- Constants ---------------------------------------------------------------
MBIN       = 0.1
P_NND, Q_NND = 0.5, 0.5      # Zaliapin & Ben-Zion exponents
ENTROPY_CELLS = 21             # 21×21 spatial grid for Shannon entropy
WINDOW_SIZE   = 200
N_R_VALS      = 20             # number of r-values for fractal dimension

FEATURE_COLS = [
    'b_value', 'b_value_err', 'am_value', 'mc', 'a_value', 'mag_range', 'max_mag',
    'delta_t_days', 'total_duration_days', 'dc_value', 'shannon_h', 'moment_rate',
    'eta', 'gr_area', 'fdm_area', 'diff_area',
    'mean_mag', 'median_mag', 'std_mag', 'mean_dt', 'std_dt', 'event_rate',
    'centroid_x', 'centroid_y', 'centroid_z', 'std_x', 'std_y', 'std_z',
    'total_energy', 'mean_energy', 'unscaled_duration',
]

TARGET_COLS = ['mag_next', 'x_km_next', 'y_km_next', 'z_km_next', 'log_dt_next']

# FMD orthogonal-distance / branch-line features derived from
# planning_memo/new_AM_slope_physics.md. b_eff = b - sqrt(b**2+1)/slope is a
# time-varying effective b-value; a systematic decrease signals stress
# accumulation (high-M tail of the FMD fattening relative to GR expectation).
AM_NEW_FEATURE_COLS = [
    'branch_sep', 'mean_above', 'mean_below', 'snr',
    'slope_above', 'r2_above', 'b_eff_above',
    'slope_below', 'r2_below', 'b_eff_below',
]

# Union: emitted by compute_features() when include_fmd_branch=True (default).
ALL_FEATURE_COLS = FEATURE_COLS + AM_NEW_FEATURE_COLS

HAZARD_TARGET_COLS = [
    'hazard_ge_3_24h',
    'max_mag_24h',
    'max_mag_bin_24h',
    'future_event_count_24h',
    'window_end_time',
    'target_end_time',
]


# --- Seismic utility functions ------------------------------------------------

def _energy(mw: np.ndarray) -> np.ndarray:
    """Seismic energy in Joules: E = 10^(1.5·Mw + 4.8)"""
    return np.power(10.0, 1.5 * mw + 4.8)


def _fmd(mags: np.ndarray, mbin: float = MBIN):
    """Frequency-Magnitude Distribution. Returns (bin_edges, hist, cumulative)."""
    mags = np.asarray(mags)
    if len(mags) == 0:
        return np.array([]), np.array([]), np.array([])
    mn, mx = mags.min(), mags.max()
    start = np.floor((mn - mbin) / mbin) * mbin
    end   = np.ceil ((mx + mbin) / mbin) * mbin + 1e-9
    if end <= start:
        end = start + mbin
    bins = max(1, int(np.round((end - start) / mbin)))
    hist, edges = np.histogram(mags, bins=bins, range=(start, end))
    cum = np.cumsum(hist[::-1])[::-1]
    return edges[:-1], hist, cum


def _gr_params(mags: np.ndarray, mbin: float = MBIN):
    """Gutenberg-Richter parameters (Aki-Utsu MLE). Returns dict or None."""
    mags = np.asarray(mags, dtype=float)
    if len(mags) < 2:
        return None
    bins, hist, cum = _fmd(mags, mbin)
    if len(hist) == 0 or hist.sum() == 0:
        return None
    # Mc: maximum curvature
    mc = bins[np.argmax(hist)] + mbin / 2.0
    above = mags[mags >= mc]
    if len(above) < 2:
        return None
    m_mean = above.mean()
    n      = len(above)
    b      = math.log10(math.e) / (m_mean - (mc - mbin / 2.0))
    if b <= 0:
        return None
    # b std dev (Shi & Bolt 1982)
    term = np.sum((above - m_mean) ** 2) / (n * (n - 1))
    b_err = 2.30 * b ** 2 * math.sqrt(max(term, 0.0))
    a = math.log10(n) + b * mc
    mmax  = mags.max()
    mrange = mmax - mags.min()
    return dict(b=b, b_err=b_err, mc=mc, a=a, mmax=mmax, mrange=mrange)


def _fractal_dim(xy: np.ndarray, r_values: np.ndarray) -> float:
    """Fractal dimension Dc via correlation integral (log-log slope)."""
    N = len(xy)
    if N < 2:
        return np.nan
    dist = squareform(pdist(xy))
    c_r  = np.array([(np.sum(dist < r) - N) / (N * (N - 1)) for r in r_values])
    valid = c_r > 0
    if valid.sum() < 2:
        return np.nan
    try:
        slope, _ = np.polyfit(np.log10(r_values[valid]), np.log10(c_r[valid]), 1)
        return slope
    except Exception:
        return np.nan


def _nnd(times_days: np.ndarray, mags: np.ndarray,
         xy: np.ndarray, b: float, dc: float) -> float:
    """Nearest-Neighbor Distance - for last event in window (Zaliapin & Ben-Zion 2013)."""
    N = len(mags)
    if N < 2 or not np.isfinite(b) or not np.isfinite(dc):
        return np.inf
    j = N - 1
    tj, mj, xj = times_days[j], mags[j], xy[j]
    etas = []
    for i in range(N - 1):
        t_ij = tj - times_days[i]
        if t_ij <= 0:
            continue
        r_ij = np.linalg.norm(xj - xy[i])
        if r_ij == 0:
            r_ij = 1e-9
        T_ij = t_ij * 10 ** (-b * Q_NND * mags[i])
        R_ij = (r_ij ** dc) * 10 ** (-b * P_NND * mags[i])
        if T_ij > 0 and R_ij > 0:
            etas.append(T_ij * R_ij)
    return min(etas) if etas else np.inf


def _shannon_entropy(xy: np.ndarray, energies: np.ndarray,
                     cells: int = ENTROPY_CELLS) -> float:
    """Normalized Shannon entropy of spatial energy distribution."""
    if len(xy) == 0 or energies.sum() == 0:
        return np.nan
    mn = xy.min() - 1e-6
    mx = xy.max() + 1e-6
    if mx <= mn:
        return np.nan
    hist2d, _, _ = np.histogram2d(xy[:, 0], xy[:, 1],
                                   bins=cells,
                                   range=[[mn, mx], [mn, mx]],
                                   weights=energies)
    total = hist2d.sum()
    if total <= 0:
        return np.nan
    pk = hist2d / total
    pk_pos = pk[pk > 0]
    H_ent = -np.sum(pk_pos * np.log(pk_pos))
    H_e   = math.log(cells * cells)
    return H_ent / H_e if H_e > 0 else np.nan


# --- FMD orthogonal-distance / branch-line helpers ---------------------------
# Derived in planning_memo/new_AM_slope_physics.md; reference implementation in
# src/analysis/fmd_features.py. Inlined here to avoid cross-package imports.

def _fmd_orthogonal_distances(mags: np.ndarray, b: float, a: float, mc: float,
                              mbin: float = MBIN):
    """Signed perpendicular distance of each FMD bin from the GR line.

    Returns (mag_bin_centres, signed_distances). Sign: negative if observed
    cumulative count exceeds GR prediction (bin above line), positive otherwise.
    """
    mags_above = mags[mags >= mc]
    if len(mags_above) == 0 or b <= 0:
        return np.array([]), np.array([])
    bins, _hist, cum = _fmd(mags_above, mbin)
    valid = cum > 0
    if not np.any(valid):
        return np.array([]), np.array([])
    mag_bins = bins[valid] + mbin / 2.0
    cum_v = cum[valid].astype(float)
    predicted = 10.0 ** (a - b * mag_bins)
    log_cum = np.log10(cum_v)
    denom = math.sqrt(b ** 2 + 1.0)
    dist = np.abs(b * mag_bins + log_cum - a) / denom
    # Sign: negative when observed > predicted (bin sits above the GR line)
    dist = np.where(cum_v > predicted, -dist, dist)
    return mag_bins, dist


def _fit_branch_line(mag_bins: np.ndarray, distances: np.ndarray,
                     mask: np.ndarray, b: float,
                     min_points: int = 3):
    """Fit M = slope*d + intercept to one branch; return (slope, r2, b_eff).

    b_eff = b - sqrt(b**2+1)/slope. NaN triple if mask covers fewer than
    min_points bins or slope is degenerate.
    """
    d_b = distances[mask]
    m_b = mag_bins[mask]
    if len(d_b) < min_points:
        return np.nan, np.nan, np.nan
    coeffs = np.polyfit(d_b, m_b, 1)
    slope, intercept = float(coeffs[0]), float(coeffs[1])
    m_pred = slope * d_b + intercept
    ss_res = float(np.sum((m_b - m_pred) ** 2))
    ss_tot = float(np.sum((m_b - m_b.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    if abs(slope) < 1e-10:
        b_eff = np.nan
    else:
        b_eff = b - math.sqrt(b ** 2 + 1.0) / slope
    return slope, r2, b_eff


def _branch_metrics(distances: np.ndarray):
    """Return (branch_separation, mean_above, mean_below, snr).

    branch_separation = mean(|d|) over above-GR bins + mean(d) over below-GR bins.
    Increases when the FMD diverges from the GR power-law in both directions
    simultaneously - a candidate precursor signal.
    """
    if len(distances) == 0:
        return np.nan, np.nan, np.nan, np.nan
    above = -distances[distances < 0]   # abs values of negative entries
    below = distances[distances > 0]
    mean_above = float(above.mean()) if len(above) > 0 else np.nan
    mean_below = float(below.mean()) if len(below) > 0 else np.nan
    if np.isfinite(mean_above) and np.isfinite(mean_below):
        sep = mean_above + mean_below
    else:
        sep = np.nan
    std_all = float(distances.std()) if len(distances) > 1 else np.nan
    snr = sep / std_all if (np.isfinite(sep) and std_all and std_all > 0) else np.nan
    return sep, mean_above, mean_below, snr


# --- Per-window feature computation ------------------------------------------

def _compute_window(df_w: pd.DataFrame, r_values: np.ndarray) -> dict:
    """
    Compute all 31 features for a single window DataFrame.
    df_w must contain: datetime, x_km, y_km, z_km, mag
    Returns dict of features or None if window is invalid.
    """
    mags   = df_w['mag'].values.astype(float)
    x_km   = df_w['x_km'].values.astype(float)
    y_km   = df_w['y_km'].values.astype(float)
    z_km   = df_w['z_km'].values.astype(float)
    times  = (pd.to_datetime(df_w['datetime']).dt.tz_localize(None) - pd.Timestamp('1970-01-01')
             ).dt.total_seconds().values / 86400.0   # days since epoch
    N = len(mags)
    xy_km  = np.column_stack([x_km, y_km])

    grp = _gr_params(mags)
    if grp is None:
        return None
    b, b_err, mc, a, mmax, mrange = (grp[k] for k in ('b','b_err','mc','a','mmax','mrange'))

    dc    = _fractal_dim(xy_km, r_values)
    eta   = _nnd(times, mags, xy_km, b, dc)
    energies = _energy(mags)

    # Durations
    t_total = (times[-1] - times[0])          # unscaled days
    t_scaled = t_total * eta if np.isfinite(eta) else np.nan

    # Moment rate
    moments  = np.power(10.0, 1.5 * (mags + 6.07))
    mo_rate  = moments.sum() / t_total if t_total > 0 else np.nan

    # AM-value
    am_val = math.log10(b / 10 ** mmax) if mmax is not None else np.nan

    # GR area
    gr_area = ((b / 2) * ((a / b) - mc) ** 2) if b > 0 else np.nan

    # FDM area
    bins, _, cum = _fmd(mags)
    if mc is not None and not np.isnan(mc) and len(bins) > 0:
        idx = max(0, np.searchsorted(bins, mc, side='right') - 1)
        valid_cum = cum[idx:]
        pos_cum   = valid_cum[valid_cum > 0]
        fdm_area  = float(np.sum(np.log10(pos_cum)) * MBIN) if len(pos_cum) > 0 else np.nan
    else:
        fdm_area = np.nan
    diff_area = gr_area - fdm_area if (np.isfinite(gr_area) and np.isfinite(fdm_area)) else np.nan

    # Delta-t between last two events
    if N >= 2:
        delta_t_consec = times[-1] - times[-2]
    else:
        delta_t_consec = np.nan

    # Shannon entropy (use joint xy range for 2D grid)
    all_coords = np.column_stack([x_km, y_km])
    mn_coord   = all_coords.min()
    mx_coord   = all_coords.max()
    xy_for_entropy = all_coords
    sh = _shannon_entropy(xy_for_entropy, energies)

    # -- Extended features ----------------------------------------------------
    # Inter-event times
    dt_vec = np.diff(times)

    feat = {
        # Core
        'b_value':           b,
        'b_value_err':       b_err,
        'am_value':          am_val,
        'mc':                mc,
        'a_value':           a,
        'mag_range':         mrange,
        'max_mag':           mmax,
        'delta_t_days':      delta_t_consec,
        'total_duration_days': t_scaled,
        'dc_value':          dc,
        'shannon_h':         sh,
        'moment_rate':       mo_rate,
        'eta':               float(eta) if np.isfinite(eta) else np.nan,
        'gr_area':           gr_area,
        'fdm_area':          fdm_area,
        'diff_area':         diff_area,
        # Extended
        'mean_mag':          float(mags.mean()),
        'median_mag':        float(np.median(mags)),
        'std_mag':           float(mags.std(ddof=0)),
        'mean_dt':           float(dt_vec.mean()) if len(dt_vec) > 0 else np.nan,
        'std_dt':            float(dt_vec.std())  if len(dt_vec) > 1 else np.nan,
        'event_rate':        float(N / t_total)   if t_total > 0 else np.nan,
        'centroid_x':        float(x_km.mean()),
        'centroid_y':        float(y_km.mean()),
        'centroid_z':        float(z_km.mean()),
        'std_x':             float(x_km.std(ddof=0)),
        'std_y':             float(y_km.std(ddof=0)),
        'std_z':             float(z_km.std(ddof=0)),
        'total_energy':      float(energies.sum()),
        'mean_energy':       float(energies.mean()),
        'unscaled_duration': t_total,
    }

    # FMD orthogonal-distance branch features (see new_AM_slope_physics.md)
    if mc is not None and not np.isnan(mc):
        mag_bins, distances = _fmd_orthogonal_distances(mags, b, a, mc)
    else:
        mag_bins, distances = np.array([]), np.array([])
    sep, m_above, m_below, snr = _branch_metrics(distances)
    slope_a, r2_a, beff_a = _fit_branch_line(mag_bins, distances,
                                             distances < 0, b)
    slope_b, r2_b, beff_b = _fit_branch_line(mag_bins, distances,
                                             distances > 0, b)
    feat.update({
        'branch_sep':  sep,
        'mean_above':  m_above,
        'mean_below':  m_below,
        'snr':         snr,
        'slope_above': slope_a,
        'r2_above':    r2_a,
        'b_eff_above': beff_a,
        'slope_below': slope_b,
        'r2_below':    r2_b,
        'b_eff_below': beff_b,
    })
    return feat


# --- Main pipeline ------------------------------------------------------------

def compute_features(df: pd.DataFrame,
                     window_size: int = WINDOW_SIZE,
                     n_jobs: int = -1,
                     include_fmd_branch: bool = True
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute windowed features and targets for all events in df.

    Parameters
    ----------
    df                  : DataFrame with schema: datetime, x_km, y_km, z_km, mag
    window_size         : number of past events in each window
    n_jobs              : parallel jobs (-1 = all cores)
    include_fmd_branch  : if True (default), append the 10 FMD orthogonal-distance
                          branch features (b_eff, slope_above, etc.) to the
                          returned frame for a total of 41 columns. Set to False
                          to reproduce the legacy 31-column behaviour.

    Returns
    -------
    features_df : (N, 31 or 41) DataFrame indexed by original event index
    targets_df  : (N, 5)  DataFrame: mag_next, x_km_next, y_km_next, z_km_next, log_dt_next
    """
    df = df.sort_values('datetime').reset_index(drop=True)
    N  = len(df)

    # Determine r_values for fractal dimension once globally
    x_range = max(df['x_km'].max() - df['x_km'].min(), 0.01)
    y_range = max(df['y_km'].max() - df['y_km'].min(), 0.01)
    r_max   = max(x_range, y_range) / 2.0
    r_values = np.geomspace(0.01, r_max, N_R_VALS)

    # Build target vectors (shift by 1)
    # Strip timezone info if present (Geysers USGS timestamps are UTC-aware)
    dt_col = pd.to_datetime(df['datetime']).dt.tz_localize(None)
    times_days = ((dt_col - pd.Timestamp('1970-01-01'))
                  .dt.total_seconds() / 86400.0).values
    dt_next = np.diff(times_days, append=np.nan)   # NaN for last event

    targets_df = pd.DataFrame({
        'mag_next':    df['mag'].shift(-1).values,
        'x_km_next':   df['x_km'].shift(-1).values,
        'y_km_next':   df['y_km'].shift(-1).values,
        'z_km_next':   df['z_km'].shift(-1).values,
        'log_dt_next': np.log1p(np.clip(dt_next, 0, None)),
    }, index=df.index)

    # Define indices where we have a full window + a known next event
    valid_indices = list(range(window_size - 1, N - 1))

    print(f"Computing features for {len(valid_indices):,} windows "
          f"(window={window_size}, n_jobs={n_jobs}) ...")
    t0 = time.time()

    def _job(i):
        w = df.iloc[i - window_size + 1: i + 1]
        feat = _compute_window(w, r_values)
        if feat is None:
            return None
        feat['_idx'] = i
        return feat

    results = Parallel(n_jobs=n_jobs, verbose=0, prefer='threads')(
        delayed(_job)(i) for i in valid_indices
    )

    valid = [r for r in results if r is not None]
    print(f"  Done in {time.time()-t0:.1f}s. Valid windows: {len(valid):,} / {len(valid_indices):,}")

    features_df = pd.DataFrame(valid).set_index('_idx')
    cols = ALL_FEATURE_COLS if include_fmd_branch else FEATURE_COLS
    features_df = features_df[cols]                # enforce column order

    # Align targets to same index
    targets_df  = targets_df.loc[features_df.index]

    return features_df, targets_df


def load_or_compute(df: pd.DataFrame,
                    cache_path: str,
                    window_size: int = WINDOW_SIZE,
                    n_jobs: int = -1,
                    force_recompute: bool = False
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load cached features from parquet, or compute and cache them.

    Returns
    -------
    (features_df, targets_df)
    """
    feat_path   = cache_path.replace('.parquet', '_features.parquet')
    target_path = cache_path.replace('.parquet', '_targets.parquet')

    if not force_recompute and os.path.exists(feat_path) and os.path.exists(target_path):
        print(f"  Loading cached features from {feat_path}")
        features_df = pd.read_parquet(feat_path)
        targets_df  = pd.read_parquet(target_path)
        print(f"  Cached: {len(features_df):,} samples × {features_df.shape[1]} features")
        return features_df, targets_df

    features_df, targets_df = compute_features(df, window_size=window_size, n_jobs=n_jobs)

    os.makedirs(os.path.dirname(feat_path), exist_ok=True)
    features_df.to_parquet(feat_path)
    targets_df.to_parquet(target_path)
    print(f"  Saved features -> {feat_path}")
    print(f"  Saved targets  -> {target_path}")
    return features_df, targets_df


def _as_naive_seconds(datetime_col: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(datetime_col).dt.tz_localize(None)
    return dt.values.astype('datetime64[s]').astype(np.int64)


def _format_cache_float(value: float) -> str:
    token = f"{value:.2f}".rstrip('0').rstrip('.')
    return token.replace('-', 'm').replace('.', 'p')


def filter_catalog_by_magnitude(df: pd.DataFrame, mag_min: float) -> pd.DataFrame:
    """Filter a catalog to magnitudes >= mag_min and preserve chronological order."""
    out = (
        df[df['mag'] >= mag_min]
        .copy()
        .sort_values('datetime')
        .reset_index(drop=True)
    )
    return out


def build_hazard_targets(
    df: pd.DataFrame,
    sample_end_idx: np.ndarray,
    *,
    horizon_hours: float = 24.0,
    binary_threshold: float = 3.0,
    mag_bins: tuple = (2.5, 3.0, 3.5),
    thresholds: tuple | None = None,
) -> pd.DataFrame:
    """
    Build prospective hazard targets for samples indexed by the rolling window
    endpoint in the original catalog.

    Targets (always emitted):
      - hazard_ge_3_24h: any event with Mw >= binary_threshold in (t_i, t_i + H]
      - max_mag_24h: maximum magnitude in the horizon (NaN when no future event)
      - max_mag_bin_24h: ordinal class for max_mag_24h using mag_bins
      - future_event_count_24h: number of future events in the horizon

    Additional multi-threshold columns (when thresholds is not None):
      - hazard_ge_{t}_24h for each t in thresholds (e.g. hazard_ge_1p0_24h)
    """
    if len(df) == 0:
        return pd.DataFrame(columns=HAZARD_TARGET_COLS)

    work_df = df.sort_values('datetime').reset_index(drop=True)
    sample_end_idx = np.asarray(sample_end_idx, dtype=int)
    if sample_end_idx.ndim != 1:
        raise ValueError("sample_end_idx must be a 1D array")
    if len(sample_end_idx) == 0:
        return pd.DataFrame(columns=HAZARD_TARGET_COLS)

    sec = _as_naive_seconds(work_df['datetime'])
    mags = work_df['mag'].values.astype(float)
    horizon_sec = int(round(horizon_hours * 3600.0))

    sample_times = sec[sample_end_idx]
    upper_idx = np.searchsorted(sec, sample_times + horizon_sec, side='right')
    first_future_idx = sample_end_idx + 1
    future_counts = np.maximum(upper_idx - first_future_idx, 0)

    max_mag = np.full(len(sample_end_idx), np.nan, dtype=float)
    max_bin = np.zeros(len(sample_end_idx), dtype=int)
    complete = (sample_times + horizon_sec) <= sec[-1]

    dq = deque()
    right_edge = 0
    for pos, end_i in enumerate(sample_end_idx):
        future_start = int(end_i) + 1
        future_end = int(upper_idx[pos])
        while right_edge < future_end:
            while dq and mags[dq[-1]] <= mags[right_edge]:
                dq.pop()
            dq.append(right_edge)
            right_edge += 1
        while dq and dq[0] < future_start:
            dq.popleft()

        if future_counts[pos] > 0 and dq:
            max_mag[pos] = mags[dq[0]]
            max_bin[pos] = int(np.digitize(max_mag[pos], mag_bins, right=False))
        else:
            max_bin[pos] = 0

    target_end_time = pd.to_datetime(sample_times + horizon_sec, unit='s')
    max_mag_for_mask = np.nan_to_num(max_mag, nan=-np.inf)
    out = pd.DataFrame({
        'hazard_ge_3_24h': ((future_counts > 0) & (max_mag_for_mask >= binary_threshold)).astype(int),
        'max_mag_24h': max_mag,
        'max_mag_bin_24h': max_bin.astype(int),
        'future_event_count_24h': future_counts.astype(int),
        'window_end_time': pd.to_datetime(work_df.loc[sample_end_idx, 'datetime']).dt.tz_localize(None).values,
        'target_end_time': target_end_time.values,
    }, index=sample_end_idx)
    if thresholds is not None:
        for t in thresholds:
            col = f"hazard_ge_{str(t).replace('.', 'p')}_24h"
            out[col] = ((future_counts > 0) & (max_mag_for_mask >= t)).astype(int)
    out.index.name = '_idx'
    out = out[complete]
    return out


def merge_am_features(
    legacy_features_df: pd.DataFrame,
    am_features_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge only the genuinely new AM/new-AM scalar features into the legacy
    31-feature table and validate row alignment by index and window end time.
    """
    if legacy_features_df.empty:
        return legacy_features_df.copy()
    if am_features_df.empty:
        raise ValueError("AM/new-AM feature table is empty")

    legacy = legacy_features_df.copy().sort_index()
    am = am_features_df.copy().sort_index()

    missing = legacy.index.difference(am.index)
    if len(missing) > 0:
        raise ValueError(f"AM feature rows missing for {len(missing)} legacy samples")

    # Filter to columns not already present in legacy (handles case where
    # compute_features() already included branch features in the legacy table)
    already_in_legacy = set(legacy.columns)
    keep_cols = [c for c in AM_NEW_FEATURE_COLS if c in am.columns and c not in already_in_legacy]
    missing_from_am = sorted(set(AM_NEW_FEATURE_COLS) - set(am.columns))
    if missing_from_am:
        raise ValueError(f"AM feature table missing expected columns: {missing_from_am}")
    if not keep_cols:
        # All AM columns are already in the legacy table - no merge needed
        return legacy

    if 'window_end_time' in am.columns and 'window_end_time' in legacy.columns:
        left = pd.to_datetime(legacy['window_end_time']).dt.tz_localize(None)
        right = pd.to_datetime(am.loc[legacy.index, 'window_end_time']).dt.tz_localize(None)
        if not left.equals(right):
            raise ValueError("Legacy and AM feature tables disagree on window_end_time")

    merged = legacy.join(am.loc[legacy.index, keep_cols], how='left')
    # Some AM/new-AM branch-fit features are scientifically undefined in windows
    # with too few points on one branch; downstream hazard pipelines already
    # impute feature NaNs, so we only fail if an entire added column is empty.
    all_nan_cols = [col for col in keep_cols if merged[col].isna().all()]
    if all_nan_cols:
        raise ValueError(
            f"AM/new-AM merge produced all-NaN columns: {all_nan_cols}"
        )
    return merged


def load_or_compute_hazard_tables(
    df: pd.DataFrame,
    cache_prefix: str,
    *,
    window_size: int = WINDOW_SIZE,
    mag_min: float = 0.5,
    horizon_hours: float = 24.0,
    binary_threshold: float = 3.0,
    mag_bins: tuple = (2.5, 3.0, 3.5),
    thresholds: tuple | None = None,
    n_jobs: int = -1,
    force_recompute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a hazard-ready feature table:
      31 legacy rolling features
      + 10 AM/new-AM features from src/analysis/fmd_features.py
      + prospective hazard targets

    When thresholds is provided, multi-threshold binary columns are added to the
    targets table and cached separately as {cache_prefix}_multi_targets.parquet,
    leaving the single-threshold cache intact.
    """
    feat_path = f"{cache_prefix}_features.parquet"
    target_path = (
        f"{cache_prefix}_multi_targets.parquet"
        if thresholds is not None
        else f"{cache_prefix}_targets.parquet"
    )

    if not force_recompute and os.path.exists(feat_path) and os.path.exists(target_path):
        return pd.read_parquet(feat_path), pd.read_parquet(target_path)

    from src.analysis.fmd_features import compute_am_feature_table

    os.makedirs(os.path.dirname(feat_path), exist_ok=True)
    catalog = filter_catalog_by_magnitude(df, mag_min=mag_min)

    legacy_cache = f"{cache_prefix}_legacy.parquet"
    legacy_features, _ = load_or_compute(
        catalog,
        cache_path=legacy_cache,
        window_size=window_size,
        n_jobs=n_jobs,
        force_recompute=force_recompute,
    )
    legacy_features = legacy_features.copy().sort_index()
    legacy_features['window_end_time'] = pd.to_datetime(
        catalog.loc[legacy_features.index, 'datetime']
    ).dt.tz_localize(None).values

    am_features = compute_am_feature_table(
        catalog,
        window_size=window_size,
        step=1,
        mbin=MBIN,
        verbose=True,
    )
    merged_features = merge_am_features(legacy_features, am_features)

    hazard_targets = build_hazard_targets(
        catalog,
        sample_end_idx=merged_features.index.values,
        horizon_hours=horizon_hours,
        binary_threshold=binary_threshold,
        mag_bins=mag_bins,
        thresholds=thresholds,
    )
    merged_features = merged_features.loc[hazard_targets.index].copy()

    merged_features.to_parquet(feat_path)
    hazard_targets.to_parquet(target_path)
    return merged_features, hazard_targets
