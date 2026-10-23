# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 16:43:17 2026

@author: Ali Mehrabifard

Audit: does fixing alpha = b ln10 restore ETAS exceedance skill? Compares free-alpha and
fixed-alpha ETAS at the common tiers (AUC, PR-AUC, log loss against climatology).
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.loader import load_geysers_catalog
from src.data.daily_features import load_socal_catalog
from src.models.rolling_etas import RollingETAS
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RIDGECREST = np.datetime64("2019-07-04T00:00:00")


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def clamp(p): return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def clim_roll90(full, col):
    y = full[col].values.astype(float)
    prev = np.full(len(full), np.nan)
    tr = float(full.loc[full.split == "train", col].mean())
    for i in range(len(full)):
        lo = max(0, i - 90)
        prev[i] = (y[lo:i].mean() if i - lo >= 10 else (y[:i].mean() if i > 0 else tr))
    return prev


def run(name, cat, daily_path, m0, thr, thr_col, excl_rc):
    df = pd.read_parquet(daily_path)
    df = df[df.split != "purged"].reset_index(drop=True)
    df["forecast_instant"] = pd.to_datetime(df["forecast_instant"]).dt.tz_localize(None)
    tr = df[df.split == "train"]
    te = df[df.split == "test"].reset_index(drop=True)
    full = df.sort_values("forecast_instant").reset_index(drop=True)
    full["_r90"] = clim_roll90(full, thr_col)
    r90_map = full.set_index("forecast_instant")["_r90"]

    te_eval = te.copy()
    if excl_rc:
        te_eval = te_eval[te_eval.forecast_instant.values.astype("datetime64[ns]") < RIDGECREST].reset_index(drop=True)
    y = te_eval[thr_col].astype(int).values
    p_cs = np.full(len(y), float(tr[thr_col].mean()))
    p_cr = r90_map.reindex(te_eval.forecast_instant).values
    ll_cs = log_loss(y, clamp(p_cs), labels=[0, 1])
    ll_cr = log_loss(y, clamp(p_cr), labels=[0, 1])
    pr_c = float(average_precision_score(y, p_cr))

    print(f"\n=== {name} M>={thr} {thr_col}{' [without-RC]' if excl_rc else ''}  "
          f"pos {int(y.sum())}/{len(y)} base {y.mean():.3f} ===")
    print(f"  {'variant':<18} {'alpha':>6} {'AUC':>6} {'PR':>6} {'PRclim':>6} {'LL':>7} {'LLcs':>7} {'LLcr':>7} {'beats?':>8}")
    for tag, mode in (("free-alpha(legacy)", None), ("fixed a=b*ln10", "b_ln10")):
        r = RollingETAS(m0=m0, cadence="monthly", lookback_days=30.0, n_fit_max=2000,
                        maxiter=250, alpha_mode=mode)
        r.fit_rolling(cat, te.forecast_instant)
        fc = r.forecast_days(te_eval.forecast_instant, cat, (thr,), 24.0)
        p = clamp(fc[f"etas_p_ge_{str(thr).replace('.', 'p')}"].values)
        a = float(roc_auc_score(y, p)); pr = float(average_precision_score(y, p))
        ll = log_loss(y, p, labels=[0, 1])
        amean = float(np.mean([v["alpha"] for v in r.refits_.values()]))
        beats = (pr > pr_c) and (ll < ll_cr)
        print(f"  {tag:<18} {amean:>6.2f} {a:>6.3f} {pr:>6.3f} {pr_c:>6.3f} {ll:>7.4f} "
              f"{ll_cs:>7.4f} {ll_cr:>7.4f} {'YES' if beats else 'no':>8}")


def main():
    geysers = load_geysers_catalog(os.path.join(ROOT, "Data", "Geysers"))
    geysers["datetime"] = pd.to_datetime(geysers["datetime"]).dt.tz_localize(None)
    socal = load_socal_catalog(os.path.join(ROOT, "Data", "SoCal", "SCEDC_ComCat_2008_2019.csv"))
    socal["datetime"] = pd.to_datetime(socal["datetime"]).dt.tz_localize(None)
    gpath = os.path.join(ROOT, "results", "cache", "daily_features_Geysers.parquet")
    spath = os.path.join(ROOT, "results", "cache", "daily_features_SoCal.parquet")

    run("SoCal", socal, spath, 2.0, 3.0, "y_ge_3p0", excl_rc=True)   # the frozen control tier
    run("SoCal", socal, spath, 2.0, 3.0, "y_ge_3p0", excl_rc=False)  # with-RC (strong clustering)
    run("Geysers", geysers, gpath, 0.5, 2.0, "y_ge_2p0", excl_rc=False)
    run("Geysers", geysers, gpath, 0.5, 2.5, "y_ge_2p5", excl_rc=False)


if __name__ == "__main__":
    main()
