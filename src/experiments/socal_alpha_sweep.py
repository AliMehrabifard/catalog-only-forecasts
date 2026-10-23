# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 21:49:33 2026

@author: Ali Mehrabifard

Southern California: sweep of the ETAS alpha parameter, chosen on the validation split
and reported on the test split, with and without Ridgecrest.
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.daily_features import load_socal_catalog
from src.models.rolling_etas import RollingETAS
from sklearn.metrics import roc_auc_score, average_precision_score, log_loss

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RIDGECREST = np.datetime64("2019-07-04T00:00:00")
M0 = 2.0
THR = 3.0
THR_COL = "y_ge_3p0"
ALPHAS = [0.4, 0.6, 0.8, 1.0, 1.2]


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def clamp(p): return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def roll90(full, col):
    y = full[col].values.astype(float); prev = np.full(len(full), np.nan)
    tr = float(full.loc[full.split == "train", col].mean())
    for i in range(len(full)):
        lo = max(0, i - 90)
        prev[i] = (y[lo:i].mean() if i - lo >= 10 else (y[:i].mean() if i > 0 else tr))
    return prev


def main():
    df = pd.read_parquet(os.path.join(ROOT, "results", "cache", "daily_features_SoCal.parquet"))
    df = df[df.split != "purged"].reset_index(drop=True)
    df["forecast_instant"] = pd.to_datetime(df["forecast_instant"]).dt.tz_localize(None)
    cat = load_socal_catalog(os.path.join(ROOT, "Data", "SoCal", "SCEDC_ComCat_2008_2019.csv"))
    cat["datetime"] = pd.to_datetime(cat["datetime"]).dt.tz_localize(None)

    tr = df[df.split == "train"]; va = df[df.split == "val"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    full = df.sort_values("forecast_instant").reset_index(drop=True)
    full["_r90"] = roll90(full, THR_COL)
    r90 = full.set_index("forecast_instant")["_r90"]

    va_inst = va.forecast_instant; te_inst = te.forecast_instant
    yva = va[THR_COL].astype(int).values
    te_no = te[te.forecast_instant.values.astype("datetime64[ns]") < RIDGECREST].reset_index(drop=True)
    yte_no = te_no[THR_COL].astype(int).values
    yte_all = te[THR_COL].astype(int).values

    # climatology references (roll90 = stronger)
    p_cr_no = clamp(r90.reindex(te_no.forecast_instant).values)
    p_cr_all = clamp(r90.reindex(te.forecast_instant).values)
    ll_cr_no = log_loss(yte_no, p_cr_no, labels=[0, 1]); pr_cr_no = average_precision_score(yte_no, p_cr_no)
    ll_cr_all = log_loss(yte_all, p_cr_all, labels=[0, 1]); pr_cr_all = average_precision_score(yte_all, p_cr_all)
    log(f"clim roll90: without-RC PR {pr_cr_no:.3f} LL {ll_cr_no:.4f} | with-RC PR {pr_cr_all:.3f} LL {ll_cr_all:.4f}")

    print(f"\n{'alpha':>6} | {'VAL_LL':>7} {'VAL_PR':>6} | {'noRC_AUC':>8} {'noRC_PR':>7} {'noRC_LL':>7} {'beats_noRC':>10} "
          f"| {'RC_AUC':>6} {'RC_PR':>6} {'RC_LL':>6} {'beats_RC':>8}")
    results = []
    for a in ALPHAS:
        r = RollingETAS(m0=M0, cadence="monthly", lookback_days=30.0, n_fit_max=2000,
                        maxiter=250, alpha_mode=float(a))
        # fit refits covering val+test
        r.fit_rolling(cat, pd.concat([va_inst, te_inst]))
        fva = clamp(r.forecast_days(va_inst, cat, (THR,), 24.0)[f"etas_p_ge_3p0"].values)
        fte = r.forecast_days(te_inst, cat, (THR,), 24.0)[f"etas_p_ge_3p0"].values
        # test subsets
        p_no = clamp(fte[te.forecast_instant.values.astype("datetime64[ns]") < RIDGECREST])
        p_all = clamp(fte)
        val_ll = log_loss(yva, fva, labels=[0, 1]); val_pr = average_precision_score(yva, fva)
        no_auc = roc_auc_score(yte_no, p_no); no_pr = average_precision_score(yte_no, p_no); no_ll = log_loss(yte_no, p_no, labels=[0, 1])
        rc_auc = roc_auc_score(yte_all, p_all); rc_pr = average_precision_score(yte_all, p_all); rc_ll = log_loss(yte_all, p_all, labels=[0, 1])
        beats_no = (no_pr > pr_cr_no) and (no_ll < ll_cr_no)
        beats_rc = (rc_pr > pr_cr_all) and (rc_ll < ll_cr_all)
        results.append(dict(alpha=a, val_ll=val_ll, val_pr=val_pr, no_auc=no_auc, no_pr=no_pr,
                            no_ll=no_ll, beats_no=beats_no, rc_auc=rc_auc, rc_pr=rc_pr, rc_ll=rc_ll, beats_rc=beats_rc))
        print(f"{a:>6.1f} | {val_ll:>7.4f} {val_pr:>6.3f} | {no_auc:>8.3f} {no_pr:>7.3f} {no_ll:>7.4f} {str(beats_no):>10} "
              f"| {rc_auc:>6.3f} {rc_pr:>6.3f} {rc_ll:>6.4f} {str(beats_rc):>8}")

    best = min(results, key=lambda d: d["val_ll"])
    print(f"\nVAL-selected alpha* = {best['alpha']} (min val log-loss {best['val_ll']:.4f}).")
    print(f"  -> test without-RC: AUC {best['no_auc']:.3f} PR {best['no_pr']:.3f} (clim {pr_cr_no:.3f}) "
          f"LL {best['no_ll']:.4f} (clim {ll_cr_no:.4f})  CLEARS FROZEN CRITERION (PR&LL): {best['beats_no']}")
    print(f"  -> test with-RC:    AUC {best['rc_auc']:.3f} PR {best['rc_pr']:.3f} (clim {pr_cr_all:.3f}) "
          f"LL {best['rc_ll']:.4f} (clim {ll_cr_all:.4f})  beats clim: {best['beats_rc']}")
    print("\nVerdict: if alpha* does NOT clear without-RC -> R-B (marginal-skill honest null) is firm;")
    print("         ETAS's with-RC PR edge is clustering-driven, reported honestly, not general skill.")


if __name__ == "__main__":
    main()
