# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 13:49:16 2026

@author: Ali Mehrabifard

Audit: can a simple recent-activity predictor (recent maximum magnitude, recent counts)
beat climatology? If it can and ETAS cannot, the problem is in ETAS; if it cannot, the
daily target has little short-term predictability at these thresholds.
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.loader import load_geysers_catalog
from src.data.daily_features import load_socal_catalog

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RIDGECREST = np.datetime64("2019-07-04T00:00:00")
_D = np.timedelta64(1, "D")


def recent_stat(cat_t, cat_m, inst, ndays, mmin, kind):
    """For each forecast instant D: stat over events in [D-ndays, D)."""
    out = np.empty(len(inst))
    lo_edge = inst - np.timedelta64(int(ndays), "D")
    for i in range(len(inst)):
        lo = np.searchsorted(cat_t, lo_edge[i], "left")
        hi = np.searchsorted(cat_t, inst[i], "left")
        if hi <= lo:
            out[i] = 0.0 if kind == "count" else -9.0
            continue
        seg = cat_m[lo:hi]
        if kind == "max":
            out[i] = float(np.nanmax(seg))
        else:  # count of events >= mmin
            out[i] = float(np.sum(seg >= mmin))
    return out


def auc_pr(y, s):
    if y.sum() == 0 or y.sum() == y.size:
        return np.nan, np.nan
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def audit_catalog(name, cat, daily_path, thr_col, thr, exclude_ridgecrest=False):
    df = pd.read_parquet(daily_path)
    df = df[df.split == "test"].reset_index(drop=True)
    df["forecast_instant"] = pd.to_datetime(df["forecast_instant"]).dt.tz_localize(None)
    if exclude_ridgecrest:
        df = df[df.forecast_instant.values.astype("datetime64[ns]") < RIDGECREST].reset_index(drop=True)
    y = df[thr_col].astype(int).values
    inst = df["forecast_instant"].values.astype("datetime64[ns]")

    cat = cat[cat["mag"] >= 1.0].sort_values("datetime").reset_index(drop=True)
    cat_t = cat["datetime"].values.astype("datetime64[ns]")
    cat_m = cat["mag"].values.astype(float)

    base = float(y.mean())
    print(f"\n=== {name}  {thr_col} (M>={thr})  test pos {int(y.sum())}/{len(y)}  base {base:.3f}"
          + ("  [without-Ridgecrest]" if exclude_ridgecrest else "") + " ===")
    print(f"  {'predictor':<28} {'AUC':>6} {'PR-AUC':>7}  (clim PR-AUC = base = {base:.3f})")
    preds = []
    for nd in (1, 3, 7, 14):
        preds.append((f"max_mag_last_{nd}d", recent_stat(cat_t, cat_m, inst, nd, 0, "max")))
    for nd in (3, 7, 14):
        preds.append((f"count_ge_{thr-1:.1f}_last_{nd}d", recent_stat(cat_t, cat_m, inst, nd, thr - 1.0, "count")))
    for nd in (3, 7, 14):
        preds.append((f"count_ge_{thr:.1f}_last_{nd}d", recent_stat(cat_t, cat_m, inst, nd, thr, "count")))
    best_auc = 0.5
    for pname, s in preds:
        a, p = auc_pr(y, s)
        flag = ""
        if np.isfinite(a):
            best_auc = max(best_auc, a)
            if a > 0.55 and p > base:
                flag = "  <-- beats clim"
        print(f"  {pname:<28} {a:>6.3f} {p:>7.3f}{flag}")
    verdict = ("naive recent-activity BEATS climatology (AUC>0.55) -> task IS predictable; "
               "ETAS defect is ETAS-SPECIFIC (bug)." if best_auc > 0.55 else
               "naive recent-activity ALSO fails (AUC<=0.55) -> little short-term predictability "
               "in this daily target at this tier; re-examine the TARGET, not only the ETAS.")
    print(f"  >>> {name} {thr_col}: {verdict}")
    return best_auc


def main():
    print("AUDIT: is the common-tier failure ETAS-specific or task-wide?")
    geysers = load_geysers_catalog(os.path.join(ROOT, "Data", "Geysers"))
    geysers["datetime"] = pd.to_datetime(geysers["datetime"]).dt.tz_localize(None)
    socal = load_socal_catalog(os.path.join(ROOT, "Data", "SoCal", "SCEDC_ComCat_2008_2019.csv"))
    socal["datetime"] = pd.to_datetime(socal["datetime"]).dt.tz_localize(None)

    gpath = os.path.join(ROOT, "results", "cache", "daily_features_Geysers.parquet")
    spath = os.path.join(ROOT, "results", "cache", "daily_features_SoCal.parquet")

    audit_catalog("Geysers", geysers, gpath, "y_ge_2p0", 2.0)
    audit_catalog("Geysers", geysers, gpath, "y_ge_2p5", 2.5)
    audit_catalog("SoCal", socal, spath, "y_ge_3p0", 3.0, exclude_ridgecrest=True)
    audit_catalog("SoCal", socal, spath, "y_ge_3p5", 3.5, exclude_ridgecrest=True)
    # with-Ridgecrest SoCal M>=3.0 too (clustering should be VERY strong in the aftershock seq)
    audit_catalog("SoCal", socal, spath, "y_ge_3p0", 3.0, exclude_ridgecrest=False)


if __name__ == "__main__":
    main()
