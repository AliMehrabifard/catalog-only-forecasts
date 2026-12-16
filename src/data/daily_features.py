# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 12:32:44 2026

@author: Ali Mehrabifard

Calendar-day feature layer. One row per UTC day D for each catalog; the forecast for D
uses only events before 00:00 UTC of D.

Features: the 41-feature snapshot of the last completed 200-event window before D, and
aggregates over day D-1 (count, max magnitude, b_eff_below mean and trend, moment rate,
mean inter-event time).
Labels: daily maximum magnitude from the full catalog, and y_ge_<thr> per threshold.
Feature cuts: Geysers M>=0.5, SoCal M>=2.0.
Thresholds: Geysers 2.0, 2.5, 3.0, 3.5; SoCal 3.0, 3.5, 4.0, 4.5.
Split: chronological 70/15/15 with a 24-h purge at each boundary.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from src.data.feature_eng import (
    ALL_FEATURE_COLS,
    WINDOW_SIZE,
    compute_features,
    filter_catalog_by_magnitude,
)
from src.data.loader import load_geysers_catalog
from src.data.hazard_dataset import build_temporal_split_masks

# --- configuration fixed before the test ---------------------------------------------
GEYSERS_FEATURE_MMIN = 0.5          # existing hazard-pipeline convention
SOCAL_FEATURE_MMIN = 2.0            # uniform completeness cut (Gate-1 rule 4)
GEYSERS_THRESHOLDS = (2.0, 2.5, 3.0, 3.5)
SOCAL_THRESHOLDS = (3.0, 3.5, 4.0, 4.5)

MOMENT_CONST = 6.07                 # matches feature_eng moment_rate: 10^(1.5*(m+6.07))
_DAY_NS = np.int64(86_400) * np.int64(1_000_000_000)


def _thr_label(thr: float) -> str:
    return "y_ge_" + f"{thr:.1f}".replace(".", "p")


# --- Catalog loaders (SoCal mirrors the Geysers lat/lon -> km projection) ----

def keep_earthquakes(df: pd.DataFrame, *, label: str = "SoCal") -> pd.DataFrame:
    """Keep only ComCat rows whose event type is "earthquake".

    Quarry blasts, explosions, chemical explosions, sonic booms and events of unreported
    type are dropped (Ali's decision, 15 Dec 2026). Prints how many rows were removed.
    """
    keep = df["type"] == "earthquake"
    removed = df.loc[~keep, "type"].value_counts()
    print(f"[{label}] Earthquakes-only filter removed {int((~keep).sum()):,} of {len(df):,} rows"
          + ("" if removed.empty else ": " + ", ".join(f"{k} {v:,}" for k, v in removed.items())))
    return df[keep].reset_index(drop=True)


def load_socal_catalog(path: str, earthquakes_only: bool = True) -> pd.DataFrame:
    """Load the SCEDC/ComCat SoCal catalog into the unified schema.

    Mirrors src.data.loader.load_geysers_catalog exactly: project lat/lon to a
    local km grid using the dataset median as reference so the two catalogs are
    handled identically and are cross-comparable.

    earthquakes_only : keep only rows of ComCat type "earthquake" (default), applied
                       before duplicate times are dropped.

    Returns a DataFrame: datetime (tz-naive UTC), x_km, y_km, z_km, mag.
    """
    df = pd.read_csv(path)
    if earthquakes_only:
        df = keep_earthquakes(df)
    # ComCat timestamps: mixed 'Z' and '+00:00'; parse as UTC then drop tz.
    dt = pd.to_datetime(df["time"], utc=True, format="mixed").dt.tz_convert("UTC").dt.tz_localize(None)
    df = df.assign(datetime=dt)
    df = (df.drop_duplicates(subset="time")
            .sort_values("datetime")
            .reset_index(drop=True))

    lat0 = df["latitude"].median()
    lon0 = df["longitude"].median()
    cos_lat = np.cos(np.radians(lat0))
    df["x_km"] = (df["longitude"] - lon0) * 111.0 * cos_lat
    df["y_km"] = (df["latitude"] - lat0) * 111.0
    df["z_km"] = df["depth"]
    df["mag"] = df["mag"]

    out = (df[["datetime", "x_km", "y_km", "z_km", "mag"]]
           .dropna(subset=["datetime", "mag"])
           .sort_values("datetime")
           .reset_index(drop=True))
    assert out.datetime.max() < pd.Timestamp("2020-01-01"), "seal: southern California data from 2020 onward"
    print(f"[SoCal] Loaded {len(out):,} events  mag [{out.mag.min():.2f}, {out.mag.max():.2f}]  "
          f"{out.datetime.min().date()} -> {out.datetime.max().date()}")
    return out


def _to_naive_utc(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a tz-naive (UTC) 'datetime' column, sorted."""
    out = df.copy()
    dt = pd.to_datetime(out["datetime"])
    if getattr(dt.dtype, "tz", None) is not None:
        dt = dt.dt.tz_convert("UTC").dt.tz_localize(None)
    out["datetime"] = dt
    return out.sort_values("datetime").reset_index(drop=True)


# --- Rolling 41-feature table (exact reuse of feature_eng) --------------------

def compute_rolling_features(feature_catalog: pd.DataFrame,
                             cache_path: str | None = None,
                             *,
                             force_recompute: bool = False,
                             n_jobs: int = -1) -> pd.DataFrame:
    """Compute the exact 41-feature rolling table on 200-event windows.

    Uses src.data.feature_eng.compute_features (include_fmd_branch=True) - the
    identical function that produced results/cache/hazard_*_features.parquet - so
    the snapshot block is byte-for-byte the same feature definitions.

    Adds three window-provenance columns needed by the daily layer and the
    leakage tests:
        window_end_time   : datetime of the LAST event in the 200-event window
        window_start_time : datetime of the FIRST event in the 200-event window
        window_dur_days   : (end - start) in days
    Indexed by the feature_catalog integer row position of the window endpoint.
    """
    if cache_path and (not force_recompute) and os.path.exists(cache_path):
        print(f"  Loading cached rolling features: {cache_path}")
        return pd.read_parquet(cache_path)

    cat = feature_catalog.reset_index(drop=True)
    feats, _ = compute_features(cat, window_size=WINDOW_SIZE, n_jobs=n_jobs,
                                include_fmd_branch=True)
    feats = feats[list(ALL_FEATURE_COLS)].copy()
    idx = feats.index.values  # window endpoint positions in cat
    dt = cat["datetime"].values.astype("datetime64[ns]")
    end_ns = dt[idx].astype("int64")
    start_ns = dt[idx - (WINDOW_SIZE - 1)].astype("int64")
    feats["window_end_time"] = dt[idx]
    feats["window_start_time"] = dt[idx - (WINDOW_SIZE - 1)]
    feats["window_dur_days"] = (end_ns - start_ns) / 8.64e13
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        feats.to_parquet(cache_path)
        print(f"  Saved rolling features -> {cache_path}  ({len(feats):,} rows)")
    return feats


# --- Calendar-day layer ------------------------------------------------------

def build_daily_features(feature_catalog: pd.DataFrame,
                         label_catalog: pd.DataFrame,
                         thresholds: tuple,
                         *,
                         catalog_name: str,
                         rolling_cache_path: str | None = None,
                         force_recompute: bool = False,
                         n_jobs: int = -1) -> pd.DataFrame:
    """Build the leak-free daily calendar-day feature/label table.

    Parameters
    ----------
    feature_catalog : magnitude-cut catalog used for FEATURES (blocks a & b).
    label_catalog   : FULL preferred-magnitude catalog used for LABELS only.
    thresholds      : per-catalog exceedance thresholds.
    """
    feature_catalog = _to_naive_utc(feature_catalog)
    label_catalog = _to_naive_utc(label_catalog)

    rolling = compute_rolling_features(feature_catalog, rolling_cache_path,
                                       force_recompute=force_recompute, n_jobs=n_jobs)

    # --- numpy views for fast day slicing (all int64 ns, UTC-naive) ----------
    fc_t = feature_catalog["datetime"].values.astype("datetime64[ns]").astype("int64")
    fc_m = feature_catalog["mag"].values.astype(float)

    lc_t = label_catalog["datetime"].values.astype("datetime64[ns]").astype("int64")
    lc_m = label_catalog["mag"].values.astype(float)

    roll_end = rolling["window_end_time"].values.astype("datetime64[ns]").astype("int64")
    roll_order = np.argsort(roll_end, kind="mergesort")
    roll_end_s = roll_end[roll_order]
    roll_beff = rolling["b_eff_below"].values[roll_order]
    snap_cols = list(ALL_FEATURE_COLS)
    snap_vals = rolling[snap_cols + ["window_start_time", "window_dur_days"]].values[roll_order]
    roll_start_s = rolling["window_start_time"].values.astype("datetime64[ns]").astype("int64")[roll_order]

    # --- calendar day range --------------------------------------------------
    # First day D: earliest midnight strictly AFTER the first completed window's
    # end (so a 200-event window fully before 00:00 D exists).
    first_end = roll_end_s.min()
    first_day = (np.datetime64("1970-01-01") + (first_end // _DAY_NS + 1) * np.timedelta64(1, "D"))
    # Last day D: label window [00:00 D, 00:00 D+1) must be fully covered.
    last_event = lc_t.max()
    last_day = (np.datetime64("1970-01-01") + (last_event // _DAY_NS) * np.timedelta64(1, "D")
                - np.timedelta64(1, "D"))
    days = np.arange(first_day, last_day + np.timedelta64(1, "D"), np.timedelta64(1, "D"))
    day_ns = days.astype("datetime64[ns]").astype("int64")

    rows = []
    for D in day_ns:
        forecast = np.int64(D)                    # 00:00 UTC of day D
        prev = forecast - np.int64(_DAY_NS)       # 00:00 UTC of day D-1
        nextd = forecast + np.int64(_DAY_NS)      # 00:00 UTC of day D+1

        # -- Block (a): last completed 200-event window with end < forecast ---
        j = np.searchsorted(roll_end_s, forecast, side="left") - 1
        if j < 0:
            continue
        snap = snap_vals[j]  # snap_cols..., window_start_time, window_dur_days
        win_end = roll_end_s[j]
        win_start = roll_start_s[j]
        win_dur = float(snap[len(snap_cols) + 1])

        # -- Block (b): aggregates over feature events in [D-1, D) ------------
        lo = np.searchsorted(fc_t, prev, side="left")
        hi = np.searchsorted(fc_t, forecast, side="left")
        prev_count = int(hi - lo)
        if prev_count > 0:
            pmags = fc_m[lo:hi]
            ptimes = fc_t[lo:hi]
            prev_max_mag = float(np.nanmax(pmags))
            moments = np.power(10.0, 1.5 * (pmags + MOMENT_CONST))
            prev_moment_rate = float(np.nansum(moments))  # per 1 day
            if prev_count >= 2:
                dt_days = np.diff(ptimes) / 8.64e13
                prev_mean_dt = float(np.mean(dt_days))
            else:
                prev_mean_dt = np.nan
        else:
            prev_max_mag = np.nan
            prev_moment_rate = np.nan
            prev_mean_dt = np.nan

        # b_eff_below over rolling rows whose window ends in [D-1, D)
        blo = np.searchsorted(roll_end_s, prev, side="left")
        bhi = np.searchsorted(roll_end_s, forecast, side="left")
        beff = roll_beff[blo:bhi].astype(float)
        beff_t = roll_end_s[blo:bhi]
        fin = np.isfinite(beff)
        if fin.sum() >= 1:
            prev_beff_mean = float(np.mean(beff[fin]))
        else:
            prev_beff_mean = np.nan
        if fin.sum() >= 2:
            tt = (beff_t[fin] - beff_t[fin][0]) / 8.64e13  # days since first
            prev_beff_trend = float(np.polyfit(tt, beff[fin], 1)[0])  # per day
        else:
            prev_beff_trend = np.nan

        # max event timestamp used by ANY feature (block a end or block b last)
        max_feat_t = win_end
        if prev_count > 0:
            max_feat_t = max(max_feat_t, int(fc_t[hi - 1]))
        if bhi > blo:
            max_feat_t = max(max_feat_t, int(roll_end_s[bhi - 1]))

        # -- Label: FULL catalog events in [D, D+1) --------------------------
        llo = np.searchsorted(lc_t, forecast, side="left")
        lhi = np.searchsorted(lc_t, nextd, side="left")
        if lhi > llo:
            daily_max_mag = float(np.nanmax(lc_m[llo:lhi]))
            label_min_event_t = int(lc_t[llo])
        else:
            daily_max_mag = np.nan
            label_min_event_t = -1

        row = {snap_cols[k]: float(snap[k]) for k in range(len(snap_cols))}
        row.update({
            "date": np.datetime64(int(D), "ns"),
            "forecast_instant": np.datetime64(int(D), "ns"),
            "label_end": np.datetime64(int(nextd), "ns"),
            "window_start_time": np.datetime64(int(win_start), "ns"),
            "window_end_time": np.datetime64(int(win_end), "ns"),
            "window_dur_days": win_dur,
            "n_window": WINDOW_SIZE,
            "max_feat_event_time": np.datetime64(int(max_feat_t), "ns"),
            "label_min_event_time": (np.datetime64(int(label_min_event_t), "ns")
                                     if label_min_event_t >= 0 else pd.NaT),
            "prev_count": prev_count,
            "prev_max_mag": prev_max_mag,
            "prev_b_eff_below_mean": prev_beff_mean,
            "prev_b_eff_below_trend": prev_beff_trend,
            "prev_moment_rate": prev_moment_rate,
            "prev_mean_dt": prev_mean_dt,
            "daily_max_mag": daily_max_mag,
        })
        for thr in thresholds:
            row[_thr_label(thr)] = int((not np.isnan(daily_max_mag)) and daily_max_mag >= thr)
        rows.append(row)

    daily = pd.DataFrame(rows).sort_values("forecast_instant").reset_index(drop=True)

    # --- chronological 70/15/15 split + 24-h purge (reuse pipeline) ----------
    masks = build_temporal_split_masks(
        pd.Series(daily["forecast_instant"].values),
        pd.Series(daily["label_end"].values),
        train_ratio=0.70, val_ratio=0.15,
    )
    split = np.full(len(daily), "purged", dtype=object)
    split[masks.train_mask] = "train"
    split[masks.val_mask] = "val"
    split[masks.test_mask] = "test"
    daily["split"] = split

    # order columns: labels/meta first for readability, then 41 snapshot feats
    meta = ["date", "forecast_instant", "label_end", "split",
            "daily_max_mag"] + [_thr_label(t) for t in thresholds] + [
            "prev_count", "prev_max_mag", "prev_b_eff_below_mean",
            "prev_b_eff_below_trend", "prev_moment_rate", "prev_mean_dt",
            "window_start_time", "window_end_time", "window_dur_days", "n_window",
            "max_feat_event_time", "label_min_event_time"]
    daily = daily[meta + snap_cols]
    return daily


def build_and_cache(catalog_name: str,
                    data_root: str = "Data",
                    cache_dir: str = "results/cache",
                    *,
                    force_recompute: bool = False,
                    n_jobs: int = -1) -> pd.DataFrame:
    """End-to-end build for 'Geysers' or 'SoCal'; caches parquet + csv."""
    name = catalog_name.lower()
    if name == "geysers":
        full = load_geysers_catalog(os.path.join(data_root, "Geysers"))
        thresholds = GEYSERS_THRESHOLDS
        feat_cat = filter_catalog_by_magnitude(full, GEYSERS_FEATURE_MMIN)
        out_stub = os.path.join(cache_dir, "daily_features_Geysers")
        roll_cache = os.path.join(cache_dir, "rolling41_Geysers.parquet")
    elif name == "socal":
        full = load_socal_catalog(os.path.join(data_root, "SoCal", "SCEDC_ComCat_2008_2019.csv"))
        thresholds = SOCAL_THRESHOLDS
        feat_cat = filter_catalog_by_magnitude(full, SOCAL_FEATURE_MMIN)
        out_stub = os.path.join(cache_dir, "daily_features_SoCal")
        roll_cache = os.path.join(cache_dir, "rolling41_SoCal.parquet")
    else:
        raise ValueError(f"Unknown catalog '{catalog_name}' (use 'Geysers' or 'SoCal')")

    daily = build_daily_features(
        feature_catalog=feat_cat,
        label_catalog=full,
        thresholds=thresholds,
        catalog_name=catalog_name,
        rolling_cache_path=roll_cache,
        force_recompute=force_recompute,
        n_jobs=n_jobs,
    )
    os.makedirs(cache_dir, exist_ok=True)
    daily.to_parquet(out_stub + ".parquet")
    daily.to_csv(out_stub + ".csv", index=False)
    print(f"[{catalog_name}] daily rows: {len(daily):,}  ->  {out_stub}.parquet / .csv")
    return daily


if __name__ == "__main__":
    for cat in ("Geysers", "SoCal"):
        build_and_cache(cat)
