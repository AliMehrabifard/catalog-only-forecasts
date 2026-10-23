# -*- coding: utf-8 -*-
"""
Created on Sun Jul 19 07:28:03 2026

@author: Ali Mehrabifard

Checks the earlier Geysers b_eff_below precursor result (Mann-Whitney, p~1.4e-6) against
a circular-shift null and a self-baseline null.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "results" / "cache"
OUT_DIR = ROOT / "results" / "precursor"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED = 20260719
N_SHIFT = 2000
MIN_SHIFT_DAYS = 30
BASELINE_LAGS_DAYS = (-30, -21)   # inclusive, trailing daily baseline window
MIN_BASELINE_NONNAN = 5            # of 10 possible daily baseline points
MAG_THRESHOLD = 3.5

GEY_FEAT_PATH = CACHE_DIR / "hazard_Geysers_mmin0p5_h24_thr3p0_features.parquet"
GEY_TGT_PATH = CACHE_DIR / "hazard_Geysers_mmin0p5_h24_thr3p0_targets.parquet"
GEY_DAILY_PATH = CACHE_DIR / "daily_features_Geysers.parquet"

rng = np.random.default_rng(RNG_SEED)


def load_window_data():
    feats = pd.read_parquet(GEY_FEAT_PATH)
    tgts = pd.read_parquet(GEY_TGT_PATH)
    assert len(feats) == len(tgts), "features/targets row-count mismatch"
    b_below = feats["b_eff_below"].to_numpy(dtype=float)
    max_mag = tgts["max_mag_24h"].to_numpy(dtype=float)
    t = pd.to_datetime(tgts["window_end_time"].to_numpy())
    assert pd.Series(t).is_monotonic_increasing, \
        "window_end_time is not sorted ascending -- required for the circular shift"
    pre_mask = max_mag >= MAG_THRESHOLD
    return b_below, pre_mask, t


def load_daily_baseline():
    """Daily b_eff_below series -> trailing [-30,-21]-day mean per calendar day."""
    daily = pd.read_parquet(GEY_DAILY_PATH)
    daily = daily.sort_values("forecast_instant").reset_index(drop=True)
    dates = daily["forecast_instant"].dt.normalize()
    b_daily = daily["b_eff_below"].to_numpy(dtype=float)
    n = len(daily)
    date_index = pd.Index(dates)

    baseline_mean = np.full(n, np.nan)
    baseline_n = np.zeros(n, dtype=int)
    lag_days = np.arange(BASELINE_LAGS_DAYS[0], BASELINE_LAGS_DAYS[1] + 1)  # -30..-21, 10 lags
    for i in range(n):
        wanted = dates.iloc[i] + pd.to_timedelta(lag_days, unit="D")
        idx = date_index.get_indexer(wanted)
        valid = idx >= 0
        vals = b_daily[idx[valid]]
        vals = vals[np.isfinite(vals)]
        baseline_n[i] = len(vals)
        if len(vals) >= MIN_BASELINE_NONNAN:
            baseline_mean[i] = np.mean(vals)
    return pd.Series(baseline_mean, index=date_index), pd.Series(baseline_n, index=date_index)


# --------------------------------------------------------------------------
# Test 1: legacy replication
# --------------------------------------------------------------------------
def test1_legacy_replication(b_below, pre_mask):
    finite = np.isfinite(b_below)
    pre = b_below[pre_mask & finite]
    rest = b_below[~pre_mask & finite]
    stat, p = mannwhitneyu(pre, rest, alternative="less")
    return {
        "test": "1_legacy_replication",
        "method": "Mann-Whitney U, one-sided 'less', raw b_eff_below, "
                  "pre = windows with max_mag_24h >= 3.5, rest = all other windows",
        "U": float(stat),
        "p": float(p),
        "n_pre": int(len(pre)),
        "n_rest": int(len(rest)),
        "median_pre": float(np.median(pre)),
        "median_rest": float(np.median(rest)),
        "significant_at_0p05": bool(p < 0.05),
    }


# --------------------------------------------------------------------------
# Test 2: circular time-shift decorrelation control
# --------------------------------------------------------------------------
def test2_circular_shift(b_below, pre_mask, t, n_shift, min_shift_days, rng):
    finite = np.isfinite(b_below)
    b = b_below.copy()
    b[~finite] = np.nan  # nan-aware median below

    elapsed_sec = (t.values - t.values[0]) / np.timedelta64(1, "s")
    n = len(elapsed_sec)
    span_sec = elapsed_sec[-1]
    span_days = span_sec / 86400.0
    assert span_days > 2 * min_shift_days, "catalog too short for the requested min shift"

    observed_pre = np.nanmedian(np.where(pre_mask, b, np.nan))
    observed_rest = np.nanmedian(np.where(~pre_mask, b, np.nan))
    observed_stat = observed_pre - observed_rest

    null_stats = np.empty(n_shift)
    for k in range(n_shift):
        offset_days = rng.uniform(min_shift_days, span_days - min_shift_days)
        offset_sec = offset_days * 86400.0
        # shift the mask pattern forward by offset_sec (circularly, wrapping
        # at the ends of the observed time span), then re-pair it against the
        # SAME fixed b_eff_below values -- this preserves each run of
        # consecutive "pre" windows intact (run-structure) while decorrelating
        # the mask's alignment with the feature's own autocorrelation.
        shifted_elapsed = (elapsed_sec - offset_sec) % span_sec
        idx_right = np.clip(np.searchsorted(elapsed_sec, shifted_elapsed), 0, n - 1)
        idx_left = np.clip(idx_right - 1, 0, n - 1)
        dist_right = np.abs(elapsed_sec[idx_right] - shifted_elapsed)
        dist_left = np.abs(elapsed_sec[idx_left] - shifted_elapsed)
        nearest = np.where(dist_right <= dist_left, idx_right, idx_left)
        shifted_mask = pre_mask[nearest]

        stat_pre = np.nanmedian(np.where(shifted_mask, b, np.nan))
        stat_rest = np.nanmedian(np.where(~shifted_mask, b, np.nan))
        null_stats[k] = stat_pre - stat_rest

    # one-sided: fraction of null replicates at least as extreme in the
    # "pre is lower" direction as observed
    p = float((1 + np.sum(null_stats <= observed_stat)) / (n_shift + 1))
    return {
        "test": "2_circular_time_shift_control",
        "method": f"observed = median(b_eff_below[pre]) - median(b_eff_below[rest]); "
                  f"null = {n_shift} circular time-shifts of the pre-mask, offsets "
                  f"drawn Uniform({min_shift_days}, {span_days - min_shift_days:.1f}) days, "
                  f"wrapped; one-sided p = P(null_stat <= observed_stat)",
        "observed_stat_median_diff": float(observed_stat),
        "n_shift": int(n_shift),
        "null_mean": float(np.mean(null_stats)),
        "null_std": float(np.std(null_stats)),
        "p": p,
        "significant_at_0p05": bool(p < 0.05),
        "rng_seed": RNG_SEED,
    }


# --------------------------------------------------------------------------
# Test 3: daily self-baseline anomaly control
# --------------------------------------------------------------------------
def test3_baseline_anomaly(b_below, pre_mask, t, baseline_mean_by_date, baseline_n_by_date):
    window_date = pd.Series(t).dt.normalize()
    baseline_lookup = baseline_mean_by_date.reindex(window_date.values).to_numpy()
    baseline_n_lookup = baseline_n_by_date.reindex(window_date.values).to_numpy()

    anomaly = b_below - baseline_lookup
    finite = np.isfinite(anomaly)
    n_dropped_no_baseline = int((~np.isfinite(baseline_lookup)).sum())

    pre = anomaly[pre_mask & finite]
    rest = anomaly[~pre_mask & finite]
    stat, p = mannwhitneyu(pre, rest, alternative="less")
    return {
        "test": "3_daily_self_baseline_anomaly_control",
        "method": "Mann-Whitney U, one-sided 'less', on anomaly = raw b_eff_below minus "
                  "that window's calendar-day trailing [-30,-21]-day mean computed from the "
                  "independent DAILY b_eff_below series (daily_features_Geysers.parquet), "
                  f"requiring >={MIN_BASELINE_NONNAN}/10 non-NaN daily baseline points; "
                  "same pre/rest mask as test 1",
        "U": float(stat),
        "p": float(p),
        "n_pre": int(len(pre)),
        "n_rest": int(len(rest)),
        "n_windows_dropped_no_baseline": n_dropped_no_baseline,
        "median_pre_anomaly": float(np.median(pre)),
        "median_rest_anomaly": float(np.median(rest)),
        "min_baseline_nonnan_of_10_required": MIN_BASELINE_NONNAN,
        "significant_at_0p05": bool(p < 0.05),
    }


def apply_decision_rule(r1, r2, r3):
    legacy_significant = r1["significant_at_0p05"]
    control2_significant = r2["significant_at_0p05"]
    control3_significant = r3["significant_at_0p05"]
    survives_both = control2_significant and control3_significant

    if legacy_significant and not survives_both:
        conclusion = (
            "earlier exploratory association explained by pseudo-replication and/or "
            "state dependence; does not survive autocorrelation-respecting null or "
            "self-baseline anomaly; SEA null stands."
        )
        decision = "SEA_NULL_STANDS"
    elif legacy_significant and survives_both:
        conclusion = (
            "genuine conflict -- flag for a second review before the precursor "
            "subsection is drafted."
        )
        decision = "GENUINE_CONFLICT_FLAG_FOR_REVIEW"
    else:
        # legacy did not even replicate as significant -- report neutrally,
        # does not match either pre-specified branch cleanly, so flag rather
        # than force a label.
        conclusion = (
            "legacy test did not replicate as significant under test 1; the "
            "pre-specified decision rule assumed replication as its premise -- "
            "flagging for a second review rather than forcing a branch."
        )
        decision = "LEGACY_DID_NOT_REPLICATE_FLAG_FOR_REVIEW"

    return {
        "decision": decision,
        "conclusion": conclusion,
        "legacy_significant": legacy_significant,
        "control2_significant": control2_significant,
        "control3_significant": control3_significant,
        "survives_both_controls": survives_both,
    }


def main():
    print("=" * 78)
    print("P5 RECONCILIATION -- Geysers b_eff_below precursor (C-BEFF-002)")
    print("=" * 78)

    b_below, pre_mask, t = load_window_data()
    print(f"\nLoaded window data: n={len(b_below)}  n_pre={int(pre_mask.sum())}  "
          f"n_rest={int((~pre_mask).sum())}")

    print("\n--- Test 1: legacy replication ---")
    r1 = test1_legacy_replication(b_below, pre_mask)
    print(json.dumps(r1, indent=2))

    print("\n--- Test 2: circular time-shift decorrelation control ---")
    r2 = test2_circular_shift(b_below, pre_mask, t, N_SHIFT, MIN_SHIFT_DAYS, rng)
    print(json.dumps(r2, indent=2))

    print("\n--- Test 3: daily self-baseline anomaly control ---")
    baseline_mean_by_date, baseline_n_by_date = load_daily_baseline()
    r3 = test3_baseline_anomaly(b_below, pre_mask, t, baseline_mean_by_date, baseline_n_by_date)
    print(json.dumps(r3, indent=2))

    print("\n--- Decision rule ---")
    decision = apply_decision_rule(r1, r2, r3)
    print(json.dumps(decision, indent=2))

    out = {
        "claim": "C-BEFF-002",
        "background": (
            "Legacy claim (approved_for_manuscript as of 2026-05-20): Geysers "
            "b_eff_below drop, Mann-Whitney p~1.4e-6, n=1,327 pre windows "
            "(max_mag_24h>=3.5). P5 superposed-epoch test (results/precursor/) "
            "found a null on the daily series with a self-baseline anomaly and "
            "a matched random-day null. This reconciliation runs the three "
            "pre-specified tests to determine mechanistically whether the "
            "legacy number reflects pseudo-replication/state-dependence."
        ),
        "test_1_legacy_replication": r1,
        "test_2_circular_time_shift_control": r2,
        "test_3_daily_self_baseline_anomaly_control": r3,
        "decision_rule_result": decision,
    }
    results_path = OUT_DIR / "reconcile_beff_results.json"
    with open(results_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\nSaved {results_path}")

    return out


if __name__ == "__main__":
    main()
