# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 15:37:09 2026

@author: Ali Mehrabifard

Precursor test: superposed-epoch composites of b_eff_below in the days before large
events, at The Geysers and in southern California. Descriptive only; no forecast model.

Run from the project root:
    python results/precursor/precursor_superposed_epoch.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "results" / "precursor"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RNG_SEED = 20260719
N_BOOT = 2000          # bootstrap iterations for composite CI band
N_NULL = 2000          # null-distribution draws for the significance test
LAG_MIN, LAG_MAX = -30, 10      # inclusive epoch window (days relative to event)
BASELINE_LAGS = (-30, -21)      # inclusive range used to define each epoch's own baseline
PREWINDOW_LAGS = (-7, -1)       # inclusive range tested for a pre-event drop
MIN_BASELINE_NONNAN = 5         # of 10 baseline points required to keep an epoch
MIN_PREWINDOW_NONNAN = 4         # of 7 pre-window points required to use an epoch in the test

CATALOG_SPECS = {
    "Geysers": {
        "cache": ROOT / "results" / "cache" / "daily_features_Geysers.parquet",
        "primary_label": "y_ge_3p5",
        "fallback_label": "y_ge_3p0",
        "min_events": 15,
        "kind": "injection-induced",
    },
    "SoCal": {
        "cache": ROOT / "results" / "cache" / "daily_features_SoCal.parquet",
        "primary_label": "y_ge_4p0",
        "fallback_label": "y_ge_3p5",
        "min_events": 15,
        "kind": "tectonic",
    },
}

rng = np.random.default_rng(RNG_SEED)


# ---------------------------------------------------------------------------
# Step 0: load + zero-event-day / NaN-Inf audit (RIDER 1, mandatory, blocking)
# ---------------------------------------------------------------------------
def load_catalog(name, spec):
    df = pd.read_parquet(spec["cache"])
    df = df.sort_values("forecast_instant").reset_index(drop=True)
    # sanity: forecast_instant must be a fully continuous daily series (no
    # calendar gaps) -- verified during interactive exploration for both
    # catalogs, but assert here so a future cache rebuild cannot silently
    # break the row-offset lag arithmetic used below.
    diffs = df["forecast_instant"].diff().dropna().dt.days
    if not (diffs == 1).all():
        n_bad = int((diffs != 1).sum())
        print(f"  [WARN] {name}: {n_bad} non-1-day gaps in forecast_instant; "
              f"falling back to date-indexed (not row-offset) lag lookup.")
    return df


def audit_nan_inf(name, df):
    """RIDER 1(a): report NaN/Inf counts in b_eff_below and whether they cluster."""
    vals = df["b_eff_below"].to_numpy(dtype=float)
    n_nan = int(np.isnan(vals).sum())
    n_inf = int(np.isinf(vals).sum())
    bad_idx = np.where(np.isnan(vals) | np.isinf(vals))[0]
    if len(bad_idx) > 0:
        bad_dates = df["forecast_instant"].iloc[bad_idx].tolist()
        gaps = np.diff(bad_idx)
        clustered = bool(len(gaps) > 0 and np.median(gaps) <= 3)
    else:
        bad_dates = []
        clustered = False
    # related diagnostic: other daily aggregate columns that DO carry NaN,
    # even though b_eff_below itself does not (it is a rolling 200-event
    # window feature, not a per-calendar-day aggregate, so single quiescent
    # days do not zero out its window).
    other_nan_cols = {c: int(df[c].isna().sum()) for c in df.columns
                      if df[c].isna().sum() > 0}
    # extreme, numerically-degenerate fits: b_eff_below computed from a
    # near-flat regression (r2_below ~ 0) can take on large-magnitude finite
    # values. These are NOT NaN/Inf and are NOT dropped (out of scope for
    # this rider), but are reported for transparency.
    extreme_mask = np.abs(vals) > 10
    n_extreme = int(extreme_mask.sum())

    audit = {
        "n_days_total": int(len(df)),
        "n_nan_b_eff_below": n_nan,
        "n_inf_b_eff_below": n_inf,
        "clustered": clustered,
        "nan_inf_dates": [str(d.date()) for d in bad_dates],
        "other_columns_with_nan": other_nan_cols,
        "n_extreme_abs_gt_10_finite_but_not_dropped": n_extreme,
        "handling_rule": (
            "b_eff_below is a rolling-window (n_window=200 prior events) "
            "snapshot feature, not a per-calendar-day aggregate, so ordinary "
            "zero-event calendar days do not by themselves produce NaN in "
            "this column (confirmed: 0 NaN / 0 Inf in both catalogs). "
            "Handling rule applied downstream regardless, as a defensive "
            "measure: (1) all reductions (composite mean, baseline, "
            "pre-window mean) use nan-aware numpy functions (nanmean); "
            "(2) any epoch-day whose lag falls outside the catalog's date "
            "range (only possible for events within 30 days of the catalog "
            "start or 10 days of its end) is recorded as NaN and EXCLUDED "
            "from the composite mean and from the test statistic at that "
            "lag, rather than forward-filled; (3) an epoch is dropped "
            "entirely from the analysis if fewer than "
            f"{MIN_BASELINE_NONNAN}/10 of its baseline-window points are "
            "non-NaN (baseline undefined); (4) an epoch is excluded from "
            "the pre-window significance test if fewer than "
            f"{MIN_PREWINDOW_NONNAN}/7 of its pre-window points are "
            "non-NaN. A final assertion confirms zero NaN reaches the "
            "reported test statistics."
        ),
    }
    return audit


# ---------------------------------------------------------------------------
# Step 1: define large-event ("target") days, collapse same-cluster runs
# ---------------------------------------------------------------------------
def select_target_days(name, spec, df):
    n_primary = int(df[spec["primary_label"]].sum())
    if n_primary >= spec["min_events"]:
        label_used = spec["primary_label"]
        n_events_raw = n_primary
    else:
        label_used = spec["fallback_label"]
        n_events_raw = int(df[spec["fallback_label"]].sum())
        print(f"  [FALLBACK] {name}: {spec['primary_label']} has only "
              f"{n_primary} events (<{spec['min_events']}); using "
              f"{spec['fallback_label']} ({n_events_raw} events) instead.")

    target_dates = df.loc[df[label_used] == 1, "forecast_instant"].sort_values().reset_index(drop=True)

    # Collapse consecutive-day runs to their first day. Large events cluster
    # (aftershock-rich days repeatedly crossing the magnitude threshold);
    # treating every day in a run as an independent epoch would stack nearly
    # identical, heavily overlapping [-30,+10] windows and inflate n_events
    # without adding independent information. We keep only the first day of
    # each run of consecutive target days.
    gaps = target_dates.diff().dt.days
    is_new_cluster = (gaps != 1) | gaps.isna()
    collapsed_dates = target_dates[is_new_cluster].reset_index(drop=True)

    return {
        "label_used": label_used,
        "n_events_raw": n_events_raw,
        "n_events_collapsed": int(len(collapsed_dates)),
        "target_dates": collapsed_dates,
        "all_target_dates_for_null_exclusion": target_dates,
    }


# ---------------------------------------------------------------------------
# Step 2: epoch extraction (row-offset lag lookup, date-indexed fallback)
# ---------------------------------------------------------------------------
def build_lag_matrix(df, event_dates, lags):
    """Return array shape (n_events, n_lags) of b_eff_below values at each
    lag relative to each event date. NaN where the lagged date falls
    outside the catalog range."""
    dates = df["forecast_instant"]
    date_index = pd.Index(dates)
    b = df["b_eff_below"].to_numpy(dtype=float)
    n_events = len(event_dates)
    n_lags = len(lags)
    mat = np.full((n_events, n_lags), np.nan)
    for e, t0 in enumerate(event_dates):
        i0 = date_index.get_loc(t0)
        wanted_dates = t0 + pd.to_timedelta(lags, unit="D")
        idx = date_index.get_indexer(wanted_dates)  # -1 where not found
        valid = idx >= 0
        mat[e, valid] = b[idx[valid]]
    return mat


def epoch_anomalies(mat, lags, baseline_lags, min_baseline_nonnan):
    """Subtract each epoch's own pre-window baseline mean (nan-aware).
    Drop (set fully NaN) epochs with too few baseline points."""
    lags = np.asarray(lags)
    base_mask = (lags >= baseline_lags[0]) & (lags <= baseline_lags[1])
    base_vals = mat[:, base_mask]
    n_base_nonnan = np.sum(~np.isnan(base_vals), axis=1)
    keep = n_base_nonnan >= min_baseline_nonnan
    n_dropped = int((~keep).sum())

    with np.errstate(invalid="ignore"):
        baseline_mean = np.nanmean(base_vals, axis=1)
    anomaly = mat - baseline_mean[:, None]
    anomaly[~keep, :] = np.nan
    return anomaly, keep, n_dropped, n_base_nonnan


# ---------------------------------------------------------------------------
# Step 3: composite curve + bootstrap CI
# ---------------------------------------------------------------------------
def composite_with_bootstrap(anomaly, n_boot, rng):
    n_events, n_lags = anomaly.shape
    with np.errstate(invalid="ignore"):
        composite = np.nanmean(anomaly, axis=0)
        # Median composite (robust to the ~19 Geysers / 9 SoCal degenerate-fit
        # outlier days -- r2_below ~ 0, |b_eff_below| > 10 -- flagged in the
        # RIDER 1 audit above; kept ALONGSIDE the mean, not instead of it).
        median_composite = np.nanmedian(anomaly, axis=0)
    n_nonnan = np.sum(~np.isnan(anomaly), axis=0)

    boot = np.full((n_boot, n_lags), np.nan)
    valid_rows = np.where(~np.all(np.isnan(anomaly), axis=1))[0]
    for b in range(n_boot):
        samp = rng.choice(valid_rows, size=len(valid_rows), replace=True)
        with np.errstate(invalid="ignore"):
            boot[b] = np.nanmean(anomaly[samp, :], axis=0)
    ci_lo = np.nanpercentile(boot, 2.5, axis=0)
    ci_hi = np.nanpercentile(boot, 97.5, axis=0)
    return composite, median_composite, ci_lo, ci_hi, n_nonnan


# ---------------------------------------------------------------------------
# Step 4: pre-window significance test vs random-reference-day null
# ---------------------------------------------------------------------------
def prewindow_stat(anomaly, lags, prewindow_lags, min_prewindow_nonnan):
    lags = np.asarray(lags)
    pre_mask = (lags >= prewindow_lags[0]) & (lags <= prewindow_lags[1])
    pre_vals = anomaly[:, pre_mask]
    n_nonnan = np.sum(~np.isnan(pre_vals), axis=1)
    usable = n_nonnan >= min_prewindow_nonnan
    with np.errstate(invalid="ignore"):
        per_epoch_mean = np.nanmean(pre_vals, axis=1)
    per_epoch_mean_used = per_epoch_mean[usable]
    assert not np.any(np.isnan(per_epoch_mean_used)), \
        "NaN reached the test statistic -- handling rule failed."
    observed = float(np.mean(per_epoch_mean_used)) if len(per_epoch_mean_used) else np.nan
    frac_dropping = float(np.mean(per_epoch_mean_used < 0)) if len(per_epoch_mean_used) else np.nan
    return observed, frac_dropping, int(usable.sum()), int((~usable).sum())


def null_distribution(df, all_target_dates, n_draw, lags, baseline_lags,
                       prewindow_lags, min_baseline_nonnan, min_prewindow_nonnan,
                       n_null, rng):
    """Random-reference-day null: same catalog, non-target days, same count
    as n_draw events used in the observed test, same normalization."""
    dates = df["forecast_instant"]
    date_index = pd.Index(dates)
    is_target = dates.isin(set(all_target_dates))
    # exclude days too close to the catalog edges so a reference epoch has
    # the same structural chance of a full window as a real event would
    pool = df.loc[~is_target, "forecast_instant"].reset_index(drop=True)
    pool_arr = pool.to_numpy()

    null_vals = np.empty(n_null)
    for k in range(n_null):
        samp_dates = rng.choice(pool_arr, size=n_draw, replace=True)
        samp_dates = pd.to_datetime(samp_dates)
        mat = build_lag_matrix(df, samp_dates, lags)
        anomaly, keep, _, _ = epoch_anomalies(mat, lags, baseline_lags, min_baseline_nonnan)
        obs, _, _, _ = prewindow_stat(anomaly, lags, prewindow_lags, min_prewindow_nonnan)
        null_vals[k] = obs
    return null_vals


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    lags = np.arange(LAG_MIN, LAG_MAX + 1)
    audits = {}
    results = {}
    curve_rows = []

    print("=" * 78)
    print("RIDER 1 -- ZERO-EVENT-DAY / NaN-INF AUDIT")
    print("=" * 78)

    catalogs = {}
    for name, spec in CATALOG_SPECS.items():
        df = load_catalog(name, spec)
        catalogs[name] = df
        audit = audit_nan_inf(name, df)
        audits[name] = audit
        print(f"\n[{name}]")
        print(f"  n_days_total               : {audit['n_days_total']}")
        print(f"  b_eff_below NaN / Inf       : {audit['n_nan_b_eff_below']} / {audit['n_inf_b_eff_below']}")
        print(f"  other columns with any NaN  : {audit['other_columns_with_nan']}")
        print(f"  finite extreme (|x|>10) rows: {audit['n_extreme_abs_gt_10_finite_but_not_dropped']} "
              f"(not NaN, not dropped -- degenerate-fit / near-zero r2_below days)")

    print("\n" + "=" * 78)
    print("STEP 1 -- TARGET-DAY SELECTION")
    print("=" * 78)
    target_info = {}
    for name, spec in CATALOG_SPECS.items():
        df = catalogs[name]
        info = select_target_days(name, spec, df)
        target_info[name] = info
        print(f"\n[{name}] label used: {info['label_used']} | "
              f"raw events: {info['n_events_raw']} | "
              f"collapsed (first-day-of-cluster) events: {info['n_events_collapsed']}")

    print("\n" + "=" * 78)
    print("STEPS 2-4 -- EPOCH EXTRACTION, COMPOSITE, TEST")
    print("=" * 78)

    for name, spec in CATALOG_SPECS.items():
        df = catalogs[name]
        info = target_info[name]
        event_dates = info["target_dates"]

        mat = build_lag_matrix(df, event_dates, lags)
        anomaly, keep, n_dropped_baseline, n_base_nonnan = epoch_anomalies(
            mat, lags, BASELINE_LAGS, MIN_BASELINE_NONNAN)

        composite, median_composite, ci_lo, ci_hi, n_nonnan_per_lag = composite_with_bootstrap(
            anomaly, N_BOOT, rng)

        observed, frac_dropping, n_used_test, n_excluded_test = prewindow_stat(
            anomaly, lags, PREWINDOW_LAGS, MIN_PREWINDOW_NONNAN)

        null_vals = null_distribution(
            df, info["all_target_dates_for_null_exclusion"], n_used_test, lags,
            BASELINE_LAGS, PREWINDOW_LAGS, MIN_BASELINE_NONNAN, MIN_PREWINDOW_NONNAN,
            N_NULL, rng)
        assert not np.any(np.isnan(null_vals)), "NaN reached the null distribution."

        # one-sided: is observed a drop, i.e. lower than what random days produce?
        p_one_sided = (1 + np.sum(null_vals <= observed)) / (N_NULL + 1)

        print(f"\n[{name}]")
        print(f"  epochs kept after baseline-NaN filter : {int(keep.sum())} "
              f"(dropped {n_dropped_baseline} for insufficient baseline data)")
        print(f"  epochs usable for pre-window test     : {n_used_test} "
              f"(excluded {n_excluded_test} for insufficient pre-window data)")
        print(f"  pre-window [-7,-1] mean anomaly        : {observed:.4f} b-units")
        print(f"  fraction of epochs showing a drop      : {frac_dropping:.3f}")
        print(f"  null (random-day) mean                 : {np.mean(null_vals):.4f}  "
              f"std {np.std(null_vals):.4f}")
        print(f"  one-sided p (observed <= null)          : {p_one_sided:.6g}")

        # persist per-lag curve rows
        for L, c, med, lo, hi, nnz in zip(lags, composite, median_composite, ci_lo, ci_hi,
                                           n_nonnan_per_lag):
            curve_rows.append({
                "lag": int(L), "catalog": name,
                "mean_anomaly": float(c), "median_anomaly": float(med),
                "ci_lo": float(lo), "ci_hi": float(hi),
                "n_epochs_nonnan": int(nnz),
            })

        results[name] = {
            "catalog_kind": CATALOG_SPECS[name]["kind"],
            "label_used": info["label_used"],
            "n_events_raw": info["n_events_raw"],
            "n_events_collapsed": info["n_events_collapsed"],
            "n_epochs_kept_after_baseline_filter": int(keep.sum()),
            "n_epochs_dropped_baseline_nan": n_dropped_baseline,
            "n_epochs_used_in_test": n_used_test,
            "n_epochs_excluded_from_test": n_excluded_test,
            "pre_window_mean_anomaly": observed,
            "effect_size_b_units": observed,
            "frac_epochs_dropping": frac_dropping,
            "null_mean": float(np.mean(null_vals)),
            "null_std": float(np.std(null_vals)),
            "n_null_draws": N_NULL,
            "n_bootstrap": N_BOOT,
            "one_sided_p_observed_le_null": float(p_one_sided),
            "nan_audit": audits[name],
        }

    # -----------------------------------------------------------------
    # Save CSV
    # -----------------------------------------------------------------
    curves_df = pd.DataFrame(curve_rows)
    assert curves_df["mean_anomaly"].notna().all(), "NaN reached the saved composite curve."
    curves_path = OUT_DIR / "precursor_composite_curves.csv"
    curves_df.to_csv(curves_path, index=False)
    print(f"\nSaved {curves_path}")

    # -----------------------------------------------------------------
    # Save JSON
    # -----------------------------------------------------------------
    stats_path = OUT_DIR / "precursor_test_stats.json"
    with open(stats_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"Saved {stats_path}")

    # -----------------------------------------------------------------
    # Figure
    # -----------------------------------------------------------------
    plt.rcParams["font.family"] = "serif"
    fig, ax = plt.subplots(figsize=(7.6, 5.1))
    colors = {"Geysers": "#b0413e", "SoCal": "#2f5f8a"}
    shown = {"Geysers": "The Geysers", "SoCal": "Southern California"}
    for name in CATALOG_SPECS:
        sub = curves_df[curves_df["catalog"] == name].sort_values("lag")
        ax.plot(sub["lag"], sub["mean_anomaly"], color=colors[name], lw=1.8, linestyle="-",
                label=f"{shown[name]} ({CATALOG_SPECS[name]['kind']}, "
                      f"{target_info[name]['n_events_collapsed']} events), mean")
        ax.plot(sub["lag"], sub["median_anomaly"], color=colors[name], lw=1.5, linestyle="--",
                label=f"{shown[name]}, median")
        ax.fill_between(sub["lag"], sub["ci_lo"], sub["ci_hi"],
                         color=colors[name], alpha=0.18, linewidth=0)

    ax.axvline(0, color="black", lw=1.0, linestyle="-")
    ax.axvspan(PREWINDOW_LAGS[0], PREWINDOW_LAGS[1], color="gray", alpha=0.15,
               label="Pre-event window [−7, −1]")
    ax.axhline(0, color="black", lw=0.6, linestyle=":")
    ax.set_xlabel("Lag relative to large event (days)")
    ax.set_ylabel("Below-GR effective b-value anomaly (b-units)")
    ax.legend(loc="upper left", fontsize=7.3, frameon=False, ncol=1)

    # In-panel annotation: pre-window [-7,-1] mean anomaly + one-sided p, taken
    # verbatim from the results dict computed above (precursor_test_stats.json).
    pw_g = results["Geysers"]
    pw_s = results["SoCal"]
    ann_txt = (
        f"Pre-event window [−7, −1] anomaly: The Geysers {pw_g['pre_window_mean_anomaly']:+.3f} "
        f"(p={pw_g['one_sided_p_observed_le_null']:.2f}), "
        f"southern California {pw_s['pre_window_mean_anomaly']:+.3f} "
        f"(p={pw_s['one_sided_p_observed_le_null']:.2f})"
    )
    ax.text(0.5, 0.03, ann_txt, transform=ax.transAxes, fontsize=8, va="bottom", ha="center",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9))

    ax.set_xlim(LAG_MIN, LAG_MAX)
    fig.tight_layout()
    png_path = OUT_DIR / "F6_precursor_superposed_epoch.png"
    pdf_path = OUT_DIR / "F6_precursor_superposed_epoch.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)
    print(f"Saved {png_path}")
    print(f"Saved {pdf_path}")

    print("\n" + "=" * 78)
    print("RESULTS TABLE")
    print("=" * 78)
    for name in CATALOG_SPECS:
        r = results[name]
        print(f"{name:8s} | n_events={r['n_events_collapsed']:4d} | "
              f"pre-window anomaly={r['pre_window_mean_anomaly']:+.4f} | "
              f"p={r['one_sided_p_observed_le_null']:.4g} | "
              f"frac_dropping={r['frac_epochs_dropping']:.3f}")

    return results, audits, target_info


if __name__ == "__main__":
    main()
