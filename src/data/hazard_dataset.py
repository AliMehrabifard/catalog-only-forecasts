# -*- coding: utf-8 -*-
"""
Created on Sat May 23 11:51:00 2026

@author: Ali Mehrabifard

Utilities for 24-hour hazard forecasting:
  - leakage-safe temporal splits
  - feature scaling for tabular and sequence models
  - sequence datasets for binary / ordinal classification
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer

try:
    import torch
    from torch.utils.data import DataLoader, Dataset, Sampler
except ImportError:
    torch = None
    DataLoader = None
    Sampler = object

    class Dataset:  # type: ignore[no-redef]
        pass


class BlockBatchSampler(Sampler):
    """Temporal block sampling for time-series sequence datasets.

    Divides the training set into contiguous blocks of `block_size` consecutive
    sequences, then shuffles the *block order* each epoch while preserving
    within-block temporal ordering.  A mini-batch = one block.

    Reduces autocorrelation bias vs. sequential mini-batches (which always see
    the same adjacent windows in the same order) by randomising which temporal
    regimes appear early vs. late in each epoch.  Within-block order is
    preserved to avoid leakage between consecutive sequence windows.

    Reference: Koehler et al. arXiv 2509.14661 (2025) - Step 3 of architecture plan.
    """

    def __init__(self, n: int, block_size: int = 100, *, shuffle: bool = True, seed: int = 42):
        self.n = n
        self.block_size = block_size
        self.shuffle = shuffle
        self._rng = np.random.default_rng(seed)
        # Precompute block boundaries: [(start, end), ...]
        starts = list(range(0, n, block_size))
        self._blocks = [(s, min(s + block_size, n)) for s in starts]

    def __len__(self) -> int:
        return len(self._blocks)

    def __iter__(self):
        block_order = list(range(len(self._blocks)))
        if self.shuffle:
            self._rng.shuffle(block_order)
        for bi in block_order:
            start, end = self._blocks[bi]
            yield list(range(start, end))


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Clip each feature to [q_lo, q_hi] percentile of the training distribution.

    Fit on train only; applied identically to val/test. Prevents extreme AM-branch
    outliers (b_eff_below min≈−3981) from exploding LSTM gradients.
    """
    def __init__(self, q_lo: float = 1.0, q_hi: float = 99.0):
        self.q_lo = q_lo
        self.q_hi = q_hi

    def fit(self, X, y=None):
        self.lo_ = np.nanpercentile(X, self.q_lo, axis=0)
        self.hi_ = np.nanpercentile(X, self.q_hi, axis=0)
        return self

    def transform(self, X, y=None):
        return np.clip(X, self.lo_, self.hi_)


def build_feature_scaler() -> Pipeline:
    return Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('clipper', PercentileClipper(q_lo=1.0, q_hi=99.0)),
        ('scaler', RobustScaler()),
    ])


@dataclass
class TemporalSplitMasks:
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    dropped_train_boundary: np.ndarray
    dropped_val_boundary: np.ndarray
    val_start_time: pd.Timestamp
    test_start_time: pd.Timestamp


def build_temporal_split_masks(
    sample_times: pd.Series,
    target_end_times: pd.Series,
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> TemporalSplitMasks:
    """
    Split chronologically into train/val/test and drop samples whose forecast
    horizon crosses into the next split.
    """
    sample_times = pd.to_datetime(sample_times).dt.tz_localize(None)
    target_end_times = pd.to_datetime(target_end_times).dt.tz_localize(None)

    n = len(sample_times)
    if n == 0:
        raise ValueError("Cannot split an empty sample table")

    # True 70/15/15 chronological split (no shuffling):
    #   train  = [0,       val_start)   ← train_ratio  (default 70%)
    #   val    = [val_start, test_start) ← val_ratio    (default 15%)
    #   test   = [test_start, n)         ← remainder    (default 15%)
    val_start = int(n * train_ratio)
    test_start = int(n * (train_ratio + val_ratio))
    if val_start <= 0 or val_start >= n:
        raise ValueError("train_ratio leaves no room for val/test")
    if test_start <= val_start or test_start >= n:
        raise ValueError("val_ratio leaves no room for test")

    idx = np.arange(n)
    raw_train = idx < val_start
    raw_val = (idx >= val_start) & (idx < test_start)
    raw_test = idx >= test_start

    val_start_time = sample_times.iloc[val_start]
    test_start_time = sample_times.iloc[test_start]

    train_mask = raw_train & (target_end_times < val_start_time).values
    val_mask = raw_val & (target_end_times < test_start_time).values
    test_mask = raw_test & target_end_times.notna().values

    dropped_train_boundary = raw_train & ~train_mask
    dropped_val_boundary = raw_val & ~val_mask

    return TemporalSplitMasks(
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        dropped_train_boundary=dropped_train_boundary,
        dropped_val_boundary=dropped_val_boundary,
        val_start_time=val_start_time,
        test_start_time=test_start_time,
    )


def get_feature_subsets(feature_columns: list[str], am_feature_columns: list[str]) -> dict[str, list[str]]:
    from src.data.feature_eng_multiscale import CONVERTITO_FEATURE_COLS
    am_set = [c for c in am_feature_columns if c in feature_columns]
    legacy = [c for c in feature_columns if c not in am_set and c != 'window_end_time']
    convertito = [c for c in CONVERTITO_FEATURE_COLS if c in feature_columns]
    return {
        'legacy31': legacy,
        'legacy31_plus_am': legacy + am_set,
        'am_only': am_set,
        'convertito16': convertito,
        'multiscale_S': legacy + am_set,  # stream S uses full 41-feature set
        'multiscale_M': [],               # stream M/L feature cols defined in feature_eng_multiscale.py
        'multiscale_L': [],
    }


def compute_logit_gr_multi(
    features_df: pd.DataFrame,
    valid_mask: np.ndarray,
    *,
    thresholds: tuple,
    horizon_hours: float = 24.0,
) -> np.ndarray:
    """Vectorize compute_logit_gr over K thresholds. Returns float32 (N, K).

    Each column k is the GR-law implied logit P(M≥thresholds[k] in horizon_hours).
    Shared a/b/dur extraction avoids repeated DataFrame access.
    """
    a_raw = features_df['a_value'].values[valid_mask].astype(np.float64)
    b_raw = features_df['b_value'].values[valid_mask].astype(np.float64)
    dur   = features_df['total_duration_days'].values[valid_mask].astype(np.float64)
    dur   = np.where(dur > 0.0, dur, np.nanmedian(dur[dur > 0]))

    cols = []
    for m in thresholds:
        count_above = np.power(10.0, np.clip(a_raw - b_raw * m, -10.0, 10.0))
        rate_per_day = count_above / dur
        p_gr = 1.0 - np.exp(-rate_per_day * horizon_hours / 24.0)
        p_gr = np.clip(p_gr, 1e-7, 1.0 - 1e-7)
        logit_gr = np.log(p_gr / (1.0 - p_gr))
        logit_gr = np.clip(logit_gr, -8.0, 8.0)
        cols.append(logit_gr)
    return np.stack(cols, axis=1).astype(np.float32)  # (N, K)


def compute_logit_gr(
    features_df: pd.DataFrame,
    valid_mask: np.ndarray,
    *,
    m_threshold: float = 3.0,
    horizon_hours: float = 24.0,
) -> np.ndarray:
    """Compute the GR-law implied logit P(M≥m_threshold in horizon_hours) for each window.

    a_value is log10(n_above_mc) + b*mc, so 10^(a-b*M) = expected count of M≥M events
    in the current window spanning total_duration_days days. Dividing by the window
    duration gives the daily rate, from which we compute the Poisson exceedance
    probability over horizon_hours.

    Uses raw (pre-scaling) values so the physics reference is unaffected by the scaler.
    Returns float32 array of shape (n_valid_windows,).
    """
    a_raw = features_df['a_value'].values[valid_mask].astype(np.float64)
    b_raw = features_df['b_value'].values[valid_mask].astype(np.float64)
    dur   = features_df['total_duration_days'].values[valid_mask].astype(np.float64)
    dur   = np.where(dur > 0.0, dur, np.nanmedian(dur[dur > 0]))  # guard zero-duration windows

    # Expected count of M≥m_threshold in the window; divide by duration to get daily rate.
    count_above = np.power(10.0, np.clip(a_raw - b_raw * m_threshold, -10.0, 10.0))
    rate_per_day = count_above / dur
    p_gr = 1.0 - np.exp(-rate_per_day * horizon_hours / 24.0)
    p_gr = np.clip(p_gr, 1e-7, 1.0 - 1e-7)
    logit_gr = np.log(p_gr / (1.0 - p_gr))
    # Clip to ±8 (P range 0.03%-99.97%) - prevents swarm windows with tiny duration
    # (minutes) from producing logit_GR -> +∞ and dominating the MSE penalty.
    logit_gr = np.clip(logit_gr, -8.0, 8.0)
    return logit_gr.astype(np.float32)


def prepare_hazard_arrays(
    features_df: pd.DataFrame,
    targets_df: pd.DataFrame,
    *,
    feature_cols: list[str],
    target_col: str | list[str],
    masks: TemporalSplitMasks,
    m_threshold: float = 3.0,
    horizon_hours: float = 24.0,
    thresholds: tuple | None = None,
) -> dict:
    """
    Fit feature scaling on train only and return split arrays for hazard tasks.
    Also returns logit_gr arrays (pre-scaling GR-law implied logits) for POSEIDON
    physics regularization.

    target_col may be a single column name (single-head) or a list of column names
    (multi-head), in which case y arrays have shape (N, K) with K=len(target_col).

    When target_col is a list, pass thresholds=(t1, t2, ...) to compute a
    (N, K) POSEIDON anchor via compute_logit_gr_multi(); otherwise only
    the single m_threshold anchor is computed.
    """
    X = features_df[feature_cols].replace([np.inf, -np.inf], np.nan).values.astype(np.float32)
    if isinstance(target_col, list):
        y = targets_df[target_col].values.astype(np.float32)  # (N, K)
        valid = ~np.isnan(y).any(axis=1)
    else:
        y = targets_df[target_col].values
        valid = ~pd.isna(y)
    X = X[valid]
    y = y[valid]
    train_mask = masks.train_mask[valid]
    val_mask = masks.val_mask[valid]
    test_mask = masks.test_mask[valid]

    scaler = build_feature_scaler()
    scaler.fit(X[train_mask])

    if thresholds is not None:
        logit_gr = compute_logit_gr_multi(features_df, valid, thresholds=thresholds, horizon_hours=horizon_hours)
    else:
        logit_gr = compute_logit_gr(features_df, valid, m_threshold=m_threshold, horizon_hours=horizon_hours)

    return dict(
        X_train=scaler.transform(X[train_mask]).astype(np.float32),
        y_train=np.asarray(y[train_mask]),
        logit_gr_train=logit_gr[train_mask],
        X_val=scaler.transform(X[val_mask]).astype(np.float32),
        y_val=np.asarray(y[val_mask]),
        logit_gr_val=logit_gr[val_mask],
        X_test=scaler.transform(X[test_mask]).astype(np.float32),
        y_test=np.asarray(y[test_mask]),
        logit_gr_test=logit_gr[test_mask],
        feature_scaler=scaler,
        feature_cols=feature_cols,
        valid_mask=valid,
    )


class HazardSequenceDataset(Dataset):
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        seq_len: int = 30,
        target_kind: str = 'binary',
        logit_gr: np.ndarray | None = None,
        mag_proxy: np.ndarray | None = None,
    ):
        if torch is None:
            raise ImportError("PyTorch is required for hazard sequence datasets.")
        if len(X) <= seq_len:
            raise ValueError("Not enough samples to build hazard sequences")
        self.X_seq = np.stack([X[i - seq_len:i] for i in range(seq_len, len(X))]).astype(np.float32)
        if target_kind == 'binary':
            y_sliced = y[seq_len:].astype(np.float32)
            # 2D y means multi-head (N, K); 1D means single-head -> reshape to (N, 1)
            self.y_seq = y_sliced if y_sliced.ndim == 2 else y_sliced.reshape(-1, 1)
        elif target_kind == 'ordinal':
            self.y_seq = y[seq_len:].astype(np.int64)
        else:
            raise ValueError(f"Unknown target_kind '{target_kind}'")
        self.target_kind = target_kind
        # logit_gr: GR-law logit for the current (last) window in each sequence.
        # Single-head: shape (N, 1); multi-head: shape (N, K). Both are 2D after
        # batching so the dim>=2 check in HazardTrainer._step disambiguates correctly.
        if logit_gr is not None:
            lgr = logit_gr[seq_len:].astype(np.float32)
            self.logit_gr = lgr if lgr.ndim == 2 else lgr.reshape(-1, 1)
        else:
            self.logit_gr = None
        # mag_proxy: max magnitude in the next horizon window (for EVT tail-risk loss)
        self.mag_proxy_seq = mag_proxy[seq_len:].astype(np.float32) if mag_proxy is not None else None

    def __len__(self):
        return len(self.y_seq)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X_seq[idx])
        y = torch.from_numpy(np.asarray(self.y_seq[idx]))
        if self.target_kind == 'ordinal':
            y = y.long()
        else:
            y = y.float()
        lgr = torch.from_numpy(self.logit_gr[idx]) if self.logit_gr is not None else None
        mp = torch.tensor(float(self.mag_proxy_seq[idx])) if self.mag_proxy_seq is not None else None
        if lgr is not None and mp is not None:
            return x, y, lgr, mp
        if lgr is not None:
            return x, y, lgr
        if mp is not None:
            return x, y, mp
        return x, y


def make_hazard_loaders(
    *,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seq_len: int = 30,
    batch_size: int = 64,
    target_kind: str = 'binary',
    num_workers: int = 0,
    logit_gr_train: np.ndarray | None = None,
    logit_gr_val: np.ndarray | None = None,
    logit_gr_test: np.ndarray | None = None,
    mag_proxy_train: np.ndarray | None = None,
    mag_proxy_val: np.ndarray | None = None,
    mag_proxy_test: np.ndarray | None = None,
    block_sampling: bool = False,
    block_size: int = 100,
) -> dict:
    """Return DataLoaders for train/val/test.

    When block_sampling=True the training loader uses BlockBatchSampler:
    contiguous temporal blocks (block_size sequences each) are shuffled in order
    each epoch so gradient estimates see varied temporal regimes.  Val and test
    loaders always use sequential order (no shuffling).
    """
    if DataLoader is None:
        raise ImportError("PyTorch is required for hazard DataLoaders.")

    ds_train = HazardSequenceDataset(X_train, y_train, seq_len=seq_len, target_kind=target_kind, logit_gr=logit_gr_train, mag_proxy=mag_proxy_train)
    ds_val = HazardSequenceDataset(X_val, y_val, seq_len=seq_len, target_kind=target_kind, logit_gr=logit_gr_val, mag_proxy=mag_proxy_val)
    ds_test = HazardSequenceDataset(X_test, y_test, seq_len=seq_len, target_kind=target_kind, logit_gr=logit_gr_test, mag_proxy=mag_proxy_test)

    kw_eval = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True, shuffle=False)

    if block_sampling:
        sampler = BlockBatchSampler(len(ds_train), block_size=block_size, shuffle=True)
        train_loader = DataLoader(ds_train, batch_sampler=sampler, num_workers=num_workers, pin_memory=True)
    else:
        train_loader = DataLoader(ds_train, **kw_eval)

    return dict(
        train=train_loader,
        val=DataLoader(ds_val, **kw_eval),
        test=DataLoader(ds_test, **kw_eval),
        n_train=len(ds_train),
        n_val=len(ds_val),
        n_test=len(ds_test),
    )

