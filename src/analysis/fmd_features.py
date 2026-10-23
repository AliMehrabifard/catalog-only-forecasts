# -*- coding: utf-8 -*-
"""
Created on Fri Apr 03 22:20:24 2026

@author: Ali Mehrabifard

Frequency-Magnitude Distribution (FMD) feature computation.

Provides:
  - Classic AM-value  : log10(b / 10^Mmax)  - scalar per window
  - New AM-value      : signed orthogonal distance of each FMD bin from the
                        GR-fit line in (magnitude, log10 cumulative count) space
  - Two windowing modes:
      event-count  - last N events  (e.g. N=200)
      time-interval - all events in the last T days  (e.g. T=14)
  - Branch-separation metric for dual-line detection
    (systematic divergence from GR is a potential precursor signal)

Terminology
-----------
Classic AM-value (am_value):
    Introduced by Wyss & Wiemer (2000).
    am_value = log10(b / 10^Mmax)
    Measures the ratio of b-value to maximum magnitude.
    More negative -> higher maximum magnitude relative to the activity rate.

New AM-value (FMD orthogonal distances):
    Per-bin signed perpendicular distance from each (M_i, log10 N_cum_i) point
    to the GR line  log10(N) = a - b*M  (equivalently b*M + log10(N) - a = 0).

    distance_i = sign_i × |b·M_i + log10(N_cum_i) - a| / sqrt(b² + 1)

    sign convention:
        negative  -> actual cumulative count > GR prediction  (above the line)
        positive  -> actual cumulative count < GR prediction  (below the line)

    When plotted as scatter(distance_i, M_i) colored by bin-index, two
    semi-parallel branches appear.  A systematic increase in branch separation
    over successive windows is a potential precursor to a large event.
"""
import math
import warnings
from dataclasses import dataclass
from typing import Generator, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MBIN = 0.1


# ---------------------------------------------------------------------------
# GR parameter computation
# ---------------------------------------------------------------------------

def fmd(mags: np.ndarray, mbin: float = MBIN) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Frequency-Magnitude Distribution.

    Parameters
    ----------
    mags : 1-D magnitude array
    mbin : bin width

    Returns
    -------
    mag_bins : left edges of bins
    hist     : non-cumulative event count per bin
    cum      : cumulative count (N ≥ M)
    """
    mags = np.asarray(mags, dtype=float)
    if len(mags) == 0:
        return np.array([]), np.array([]), np.array([])
    mn, mx = mags.min(), mags.max()
    start = np.floor((mn - mbin) / mbin) * mbin
    end   = np.ceil ((mx + mbin) / mbin) * mbin + 1e-9
    if end <= start:
        end = start + mbin
    n_bins = max(1, int(np.round((end - start) / mbin)))
    hist, edges = np.histogram(mags, bins=n_bins, range=(start, end))
    cum = np.cumsum(hist[::-1])[::-1]
    return edges[:-1], hist, cum


def gr_params(mags: np.ndarray, mbin: float = MBIN) -> Optional[dict]:
    """
    Gutenberg-Richter parameters via Aki-Utsu MLE.

    Parameters
    ----------
    mags : 1-D array of magnitudes
    mbin : magnitude bin width

    Returns
    -------
    dict with keys: b, b_err, mc, a, mmax, mrange, n_above_mc
    or None if insufficient data.
    """
    mags = np.asarray(mags, dtype=float)
    if len(mags) < 5:
        return None

    bins, hist, cum = fmd(mags, mbin)
    if len(hist) == 0 or hist.sum() == 0:
        return None

    # Mc: maximum curvature (bin centre of peak non-cumulative frequency)
    mc = bins[np.argmax(hist)] + mbin / 2.0

    above = mags[mags >= mc]
    if len(above) < 2:
        return None

    m_mean = above.mean()
    n = len(above)
    # Aki-Utsu MLE
    b = math.log10(math.e) / (m_mean - (mc - mbin / 2.0))
    if b <= 0:
        return None

    # Shi & Bolt (1982) b-value uncertainty
    b_err = 2.30 * b**2 * math.sqrt(
        max(np.sum((above - m_mean)**2) / (n * (n - 1)), 0.0)
    )
    a = math.log10(n) + b * mc
    mmax = mags.max()
    mrange = mmax - mags.min()

    return dict(b=b, b_err=b_err, mc=mc, a=a, mmax=mmax, mrange=mrange, n_above_mc=n)


# ---------------------------------------------------------------------------
# Classic AM-value
# ---------------------------------------------------------------------------

def am_value(b: float, mmax: float) -> float:
    """
    Classic AM-value (Wyss & Wiemer 2000).

    am_value = log10(b / 10^Mmax)
             = log10(b) - Mmax

    A more negative value indicates a higher maximum magnitude relative to
    the b-value (higher stress, potential for larger events).
    """
    if b <= 0 or not math.isfinite(mmax):
        return float('nan')
    return math.log10(b / (10.0 ** mmax))


# ---------------------------------------------------------------------------
# New AM-value: orthogonal distances from the GR line
# ---------------------------------------------------------------------------

def fmd_orthogonal_distances(
    mags: np.ndarray,
    mbin: float = MBIN,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[dict]]:
    """
    Compute signed orthogonal distances of each FMD bin from the GR fit line.

    For each magnitude bin i with cumulative count N_cum_i:
        dist_i = sign_i × |b·M_i + log10(N_cum_i) - a| / sqrt(b² + 1)

    Sign convention:
        negative -> actual count > predicted  (bin is ABOVE the GR line)
        positive -> actual count < predicted  (bin is BELOW the GR line)

    Parameters
    ----------
    mags : 1-D array of magnitudes (full window, unfiltered)
    mbin : magnitude bin width

    Returns
    -------
    mag_bins      : magnitude bin centres ≥ Mc  (shape: K,)
    distances     : signed orthogonal distances  (shape: K,)
    predicted     : GR-predicted cumulative counts at each bin  (shape: K,)
    gr            : dict from gr_params(), or None if fit failed
    """
    grp = gr_params(mags, mbin)
    if grp is None:
        return np.array([]), np.array([]), np.array([]), None

    b, a, mc = grp['b'], grp['a'], grp['mc']

    # FMD filtered to ≥ Mc
    mags_above = mags[mags >= mc]
    if len(mags_above) == 0:
        return np.array([]), np.array([]), np.array([]), grp

    bins, hist, cum = fmd(mags_above, mbin)

    # Keep only bins with non-zero cumulative count
    valid = cum > 0
    mag_bins = bins[valid] + mbin / 2.0   # bin centres
    cum_valid = cum[valid].astype(float)

    # GR-predicted cumulative counts
    predicted = 10.0 ** (a - b * mag_bins)

    # Perpendicular distance: GR line is  b·M + log10(N) - a = 0
    log_cum = np.log10(cum_valid)
    numerator = np.abs(b * mag_bins + log_cum - a)
    denom = math.sqrt(b**2 + 1.0)
    distances = numerator / denom

    # Assign sign: negative if actual > predicted (above line)
    above_line = cum_valid > predicted
    distances[above_line] = -distances[above_line]

    return mag_bins, distances, predicted, grp


# ---------------------------------------------------------------------------
# Linear branch fitting (slope = physical b_eff indicator)
# ---------------------------------------------------------------------------

@dataclass
class LineMetrics:
    """
    Result of fitting a line M = slope * d + intercept to one branch of the
    FMD orthogonal-distance plot.

    Physical meaning of slope
    -------------------------
    If the bins in one branch satisfy  M = slope * d + intercept, substituting
    the definition  d_i = (b*M_i + log10(N_cum_i) - a) / sqrt(b²+1)  yields:

        log10(N_cum_i) = a_eff - b_eff * M_i
        where  b_eff = b - sqrt(b²+1) / slope

    Interpretations
    ~~~~~~~~~~~~~~~
    slope -> ±∞  (vertical):  b_eff -> b.  The GR fit is good; deviations are scatter.
    slope -> 0   (horizontal): b_eff diverges.  FMD is dominated by a non-GR process.
    slope decreasing over time: b_eff drops below b -> stress accumulation (more
        large events than GR predicts).
    Negative slope (tilting left): high-magnitude bins have increasingly negative
        distances (more events than predicted at high M) - classic precursor pattern.
    """
    slope:     float   # dM/dd;  large |slope| ≈ vertical ≈ random scatter
    intercept: float   # intercept of M = slope*d + intercept
    r_squared: float   # coefficient of determination (how linear the branch is)
    b_eff:     float   # effective b-value implied by this slope
    n_points:  int     # number of bins in this branch


def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    if ss_tot == 0:
        return float('nan')
    return float(1.0 - ss_res / ss_tot)


def fit_branch_lines(
    mag_bins: np.ndarray,
    distances: np.ndarray,
    b: float,
    min_points: int = 3,
) -> Tuple[Optional[LineMetrics], Optional[LineMetrics]]:
    """
    Fit a line  M = slope * d + intercept  to each branch of the orthogonal-
    distance scatter plot and derive the implied effective b-value.

    The 'above' branch contains bins with negative distances (actual count >
    predicted); the 'below' branch contains bins with positive distances.

    Parameters
    ----------
    mag_bins   : magnitude bin centres (from fmd_orthogonal_distances)
    distances  : signed orthogonal distances
    b          : GR b-value for the window (needed to compute b_eff)
    min_points : minimum number of points required to fit a line

    Returns
    -------
    (above_metrics, below_metrics)
        Each is a LineMetrics dataclass, or None if insufficient points.

    Notes
    -----
    b_eff = b - sqrt(b²+1) / slope
    """
    if len(distances) == 0 or len(mag_bins) == 0:
        return None, None

    sqrt_b2p1 = math.sqrt(b ** 2 + 1.0)

    def _fit_one(mask: np.ndarray) -> Optional[LineMetrics]:
        d_branch = distances[mask]
        m_branch = mag_bins[mask]
        n = len(d_branch)
        if n < min_points:
            return None
        # polyfit: M = slope*d + intercept  ->  coefficients = [slope, intercept]
        coeffs = np.polyfit(d_branch, m_branch, 1)
        slope, intercept = float(coeffs[0]), float(coeffs[1])
        m_pred = slope * d_branch + intercept
        r2 = _r_squared(m_branch, m_pred)
        # b_eff = b - sqrt(b²+1)/slope  (undefined / large if slope ≈ 0)
        if abs(slope) < 1e-10:
            b_eff = float('nan')
        else:
            b_eff = b - sqrt_b2p1 / slope
        return LineMetrics(slope=slope, intercept=intercept,
                           r_squared=r2, b_eff=b_eff, n_points=n)

    above_metrics = _fit_one(distances < 0)   # above GR line
    below_metrics = _fit_one(distances > 0)   # below GR line
    return above_metrics, below_metrics


def compute_slope_evolution(
    features_list: list,
    min_points: int = 3,
    linearity_threshold: float = 0.7,
) -> pd.DataFrame:
    """
    Fit branch lines to every window and track slope / b_eff over time.

    Parameters
    ----------
    features_list        : output of compute_all_windows()[0]
    min_points           : minimum points to fit a line to each branch
    linearity_threshold  : R² cutoff to flag "linear formation detected"

    Returns
    -------
    DataFrame with columns:
        window_end_time,
        slope_above, intercept_above, r2_above, b_eff_above,
        slope_below, intercept_below, r2_below, b_eff_below,
        linear_above (bool), linear_below (bool)
    """
    rows = []
    for feat in features_list:
        mag_bins  = feat.get('mag_bins',       np.array([]))
        distances = feat.get('orth_distances', np.array([]))
        b         = feat.get('b', float('nan'))
        t         = feat.get('window_end_time', None)

        if len(distances) == 0 or not math.isfinite(b):
            rows.append(dict(window_end_time=t,
                             slope_above=float('nan'), intercept_above=float('nan'),
                             r2_above=float('nan'),    b_eff_above=float('nan'),
                             slope_below=float('nan'), intercept_below=float('nan'),
                             r2_below=float('nan'),    b_eff_below=float('nan'),
                             linear_above=False,       linear_below=False))
            continue

        am, bm = fit_branch_lines(mag_bins, distances, b, min_points=min_points)

        def _unpack(lm: Optional[LineMetrics]):
            if lm is None:
                return float('nan'), float('nan'), float('nan'), float('nan'), False
            lin = math.isfinite(lm.r_squared) and lm.r_squared >= linearity_threshold
            return lm.slope, lm.intercept, lm.r_squared, lm.b_eff, lin

        sa, ia, r2a, bea, la = _unpack(am)
        sb, ib, r2b, beb, lb = _unpack(bm)

        rows.append(dict(
            window_end_time=t,
            slope_above=sa, intercept_above=ia, r2_above=r2a, b_eff_above=bea,
            slope_below=sb, intercept_below=ib, r2_below=r2b, b_eff_below=beb,
            linear_above=la, linear_below=lb,
        ))

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Branch separation metric (dual-line detection)
# ---------------------------------------------------------------------------

@dataclass
class BranchMetrics:
    """
    Summary of the two-branch structure of the FMD orthogonal distance plot.

    The 'above' branch (negative distances) captures bins where actual
    cumulative count exceeds the GR prediction (typically low magnitudes).
    The 'below' branch (positive distances) captures bins where actual count
    falls short (typically high magnitudes).

    branch_separation: mean(|above|) + mean(below)
        Increases when the FMD shape diverges from the GR power-law in
        opposing directions simultaneously - a potential precursor signal.

    snr: branch_separation / std(all distances)
        Signal-to-noise ratio of the two-branch divergence.
    """
    branch_separation: float   # mean(|above|) + mean(below); NaN if one branch empty
    mean_above: float          # mean of |distances| for above-GR bins
    mean_below: float          # mean of distances for below-GR bins
    n_above: int               # number of bins above GR line
    n_below: int               # number of bins below GR line
    snr: float                 # branch_separation / std(all distances)


def branch_metrics(distances: np.ndarray) -> BranchMetrics:
    """
    Compute dual-branch divergence metrics from a distance vector.

    Parameters
    ----------
    distances : signed orthogonal distances (output of fmd_orthogonal_distances)

    Returns
    -------
    BranchMetrics dataclass
    """
    if len(distances) == 0:
        nan = float('nan')
        return BranchMetrics(nan, nan, nan, 0, 0, nan)

    above = distances[distances < 0]   # negative = above GR line
    below = distances[distances > 0]   # positive = below GR line

    mean_above = float(np.mean(np.abs(above))) if len(above) > 0 else float('nan')
    mean_below = float(np.mean(below))          if len(below) > 0 else float('nan')

    if math.isfinite(mean_above) and math.isfinite(mean_below):
        sep = mean_below + mean_above   # total spread (both are positive quantities)
    else:
        sep = float('nan')

    std_all = float(np.std(distances)) if len(distances) > 1 else float('nan')
    snr = sep / std_all if (math.isfinite(sep) and std_all > 0) else float('nan')

    return BranchMetrics(
        branch_separation=sep,
        mean_above=mean_above,
        mean_below=mean_below,
        n_above=int(len(above)),
        n_below=int(len(below)),
        snr=snr,
    )


# ---------------------------------------------------------------------------
# Windowing - event-count mode
# ---------------------------------------------------------------------------

def event_count_windows(
    df: pd.DataFrame,
    window_size: int = 200,
    step: int = 1,
) -> Generator[Tuple[pd.DataFrame, pd.Series], None, None]:
    """
    Sliding event-count window generator.

    Yields (window_df, next_event_row) pairs where:
        window_df   : the last `window_size` events up to and including event i
        next_event  : event at index i+1 (the event to predict)

    Parameters
    ----------
    df          : preprocessed catalog DataFrame (sorted by datetime)
    window_size : number of events per window
    step        : advance step in events (1 = fully overlapping)

    Yields
    ------
    (window_df, next_event)
    """
    df = df.sort_values('datetime').reset_index(drop=True)
    n = len(df)
    for i in range(window_size - 1, n - 1, step):
        window = df.iloc[i - window_size + 1: i + 1]
        next_event = df.iloc[i + 1]
        yield window, next_event


# ---------------------------------------------------------------------------
# Windowing - time-interval mode
# ---------------------------------------------------------------------------

def time_interval_windows(
    df: pd.DataFrame,
    duration_minutes: float = 20160.0,
    step: int = 1,
    min_events: int = 10,
) -> Generator[Tuple[pd.DataFrame, pd.Series], None, None]:
    """
    Sliding time-interval window generator.

    For each event i (the 'current' event), the window contains all events
    in the interval [t_i - duration_minutes, t_i].  Yields only if the window
    has at least `min_events` events.

    Parameters
    ----------
    df               : preprocessed catalog DataFrame (must have 'minutes_since_start')
    duration_minutes : look-back period in minutes (default 20160 = 14 days)
    step             : advance step in events
    min_events       : minimum events required to yield a window

    Yields
    ------
    (window_df, next_event)
    """
    if 'minutes_since_start' not in df.columns:
        raise ValueError(
            "DataFrame must have 'minutes_since_start' column. "
            "Run the catalog preprocessing step first to add it."
        )
    df = df.sort_values('datetime').reset_index(drop=True)
    n = len(df)
    times = df['minutes_since_start'].values

    for i in range(0, n - 1, step):
        t_now = times[i]
        t_start = t_now - duration_minutes
        mask = (times >= t_start) & (times <= t_now)
        window = df[mask]
        if len(window) < min_events:
            continue
        next_event = df.iloc[i + 1]
        yield window, next_event


# ---------------------------------------------------------------------------
# Full feature dict for one window
# ---------------------------------------------------------------------------

def compute_window_features(
    window: pd.DataFrame,
    mbin: float = MBIN,
) -> Optional[dict]:
    """
    Compute all FMD-derived features for a single window.

    Parameters
    ----------
    window : DataFrame with columns: datetime, x_km, y_km, z_km, mag
    mbin   : magnitude bin width

    Returns
    -------
    dict with keys:
        b, b_err, mc, a, mmax, mrange, n_above_mc  - GR parameters
        am_value                                    - classic AM-value
        gr_area                                     - area under GR line
        fdm_area                                    - area under actual FMD
        diff_area                                   - gr_area - fdm_area
        mag_bins                                    - ndarray of bin centres
        orth_distances                              - ndarray of signed distances
        predicted_counts                            - ndarray of GR predictions
        branch_sep, mean_above, mean_below, snr     - dual-line metrics
        window_n_events                             - total events in window
        window_duration_days                        - time span of window
    or None if GR fit failed.
    """
    mags = window['mag'].values.astype(float)
    grp = gr_params(mags, mbin)
    if grp is None:
        return None

    b, b_err, mc, a, mmax, mrange = (
        grp['b'], grp['b_err'], grp['mc'], grp['a'], grp['mmax'], grp['mrange']
    )

    # Classic AM-value
    am = am_value(b, mmax)

    # GR area  (analytical integral of GR line above Mc)
    gr_area = (b / 2.0) * ((a / b) - mc) ** 2 if b > 0 else float('nan')

    # FMD area  (Σ log10(N_cum_i) × Δm for bins above Mc with N_cum > 0)
    mags_above = mags[mags >= mc]
    _, _, cum_above = fmd(mags_above, mbin)
    pos_cum = cum_above[cum_above > 0]
    fdm_area = float(np.sum(np.log10(pos_cum)) * mbin) if len(pos_cum) > 0 else float('nan')

    diff_area = (gr_area - fdm_area
                 if math.isfinite(gr_area) and math.isfinite(fdm_area)
                 else float('nan'))

    # Orthogonal distances (new AM-value per bin)
    mag_bins, distances, predicted, _ = fmd_orthogonal_distances(mags, mbin)

    bm = branch_metrics(distances)

    # Linear branch fitting (slope / b_eff)
    am_above, am_below = fit_branch_lines(mag_bins, distances, b)

    def _lm_val(lm: Optional[LineMetrics], attr: str):
        return getattr(lm, attr) if lm is not None else float('nan')

    # Window metadata
    times = pd.to_datetime(window['datetime'])
    duration = (times.max() - times.min()).total_seconds() / 86400.0

    return dict(
        # GR parameters
        b=b, b_err=b_err, mc=mc, a=a, mmax=mmax, mrange=mrange,
        n_above_mc=grp['n_above_mc'],
        # Classic AM-value
        am_value=am,
        # Area features
        gr_area=gr_area,
        fdm_area=fdm_area,
        diff_area=diff_area,
        # New AM-value: per-bin orthogonal distances
        mag_bins=mag_bins,
        orth_distances=distances,
        predicted_counts=predicted,
        # Dual-line branch metrics
        branch_sep=bm.branch_separation,
        mean_above=bm.mean_above,
        mean_below=bm.mean_below,
        snr=bm.snr,
        # Linear branch fit metrics
        slope_above=_lm_val(am_above, 'slope'),
        intercept_above=_lm_val(am_above, 'intercept'),
        r2_above=_lm_val(am_above, 'r_squared'),
        b_eff_above=_lm_val(am_above, 'b_eff'),
        slope_below=_lm_val(am_below, 'slope'),
        intercept_below=_lm_val(am_below, 'intercept'),
        r2_below=_lm_val(am_below, 'r_squared'),
        b_eff_below=_lm_val(am_below, 'b_eff'),
        # Window metadata
        window_n_events=len(mags),
        window_duration_days=duration,
    )


# ---------------------------------------------------------------------------
# Batch computation over all windows
# ---------------------------------------------------------------------------

def compute_all_windows(
    df: pd.DataFrame,
    mode: str = 'event',
    window_size: int = 200,
    duration_minutes: float = 20160.0,
    step: int = 1,
    mbin: float = MBIN,
    min_events: int = 10,
    verbose: bool = True,
) -> Tuple[list, list, list]:
    """
    Compute FMD features for every window in the catalog.

    Parameters
    ----------
    df             : preprocessed catalog DataFrame
    mode           : 'event' for event-count windows, 'time' for time-interval
    window_size      : (event mode) number of events per window
    duration_minutes : (time mode) look-back period in minutes
    step           : advance step in events
    mbin           : magnitude bin width
    min_events     : (time mode) minimum events required to yield a window
    verbose        : print progress summary

    Returns
    -------
    features_list  : list of feature dicts (one per valid window)
    next_events    : list of next-event Series
    timestamps     : list of window end timestamps (datetime of last event in window)
    """
    if mode == 'event':
        gen = event_count_windows(df, window_size=window_size, step=step)
    elif mode == 'time':
        gen = time_interval_windows(
            df, duration_minutes=duration_minutes, step=step, min_events=min_events
        )
    else:
        raise ValueError(f"mode must be 'event' or 'time', got '{mode}'")

    features_list, next_events, timestamps = [], [], []
    n_total = 0

    for window, next_event in gen:
        n_total += 1
        feat = compute_window_features(window, mbin=mbin)
        if feat is None:
            continue
        feat['window_end_idx'] = int(window.index.max())
        feat['window_end_time'] = window['datetime'].max()
        features_list.append(feat)
        next_events.append(next_event)
        timestamps.append(window['datetime'].max())

    if verbose:
        print(
            f"[compute_all_windows] mode={mode}  "
            f"total={n_total}  valid={len(features_list)}  "
            f"failed={n_total - len(features_list)}"
        )

    return features_list, next_events, timestamps


AM_SCALAR_FEATURE_KEYS = [
    'b', 'b_err', 'mc', 'a', 'mmax', 'mrange', 'n_above_mc',
    'am_value', 'gr_area', 'fdm_area', 'diff_area',
    'branch_sep', 'mean_above', 'mean_below', 'snr',
    'slope_above', 'intercept_above', 'r2_above', 'b_eff_above',
    'slope_below', 'intercept_below', 'r2_below', 'b_eff_below',
    'window_n_events', 'window_duration_days', 'window_end_idx', 'window_end_time',
]


def features_to_scalar_df(features_list: list) -> pd.DataFrame:
    """
    Collapse the list of feature dicts to a scalar DataFrame,
    dropping the per-bin array columns (mag_bins, orth_distances, predicted_counts).

    Useful for feeding scalar features into ML models.
    """
    rows = [{k: f.get(k, float('nan')) for k in AM_SCALAR_FEATURE_KEYS} for f in features_list]
    return pd.DataFrame(rows)


def compute_am_feature_table(
    df: pd.DataFrame,
    *,
    window_size: int = 200,
    step: int = 1,
    mbin: float = MBIN,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Compute scalar AM/new-AM features indexed by the original catalog row used as
    the rolling-window endpoint.

    This is the safest way to join these AM features back to the main
    tabular feature pipeline because it preserves both the original row index and
    the end-of-window timestamp.
    """
    work_df = df.copy().sort_values('datetime')
    if 'datetime' not in work_df:
        raise ValueError("df must contain a 'datetime' column")

    features_list, _, _ = compute_all_windows(
        work_df,
        mode='event',
        window_size=window_size,
        step=step,
        mbin=mbin,
        verbose=verbose,
    )
    scalar_df = features_to_scalar_df(features_list)
    if scalar_df.empty:
        return scalar_df
    scalar_df['window_end_time'] = pd.to_datetime(scalar_df['window_end_time'])
    scalar_df = scalar_df.set_index('window_end_idx').sort_index()
    scalar_df.index.name = 'window_end_idx'
    return scalar_df
