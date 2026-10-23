# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 13:37:31 2026

@author: Ali Mehrabifard

Positive control: rolling ETAS against both climatology variants at M>=3.0 in southern
California, outside the 2019 Ridgecrest sequence (PR-AUC and log loss, Diebold-Mariano
with weekly-block bootstrap).
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.daily_features import load_socal_catalog
from src.models.rolling_etas import RollingETAS, aki_utsu_b
from src.train.gate2_stats import (block_bootstrap_metric, diebold_mariano)
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "hazard_daily", "socal_control")
os.makedirs(OUT, exist_ok=True)
M0 = 2.0                                   # SoCal completeness-safe rate floor (Mc=1.30)
THRESHOLDS = (3.0, 3.5, 4.0)
THR_COL = {3.0: "y_ge_3p0", 3.5: "y_ge_3p5", 4.0: "y_ge_4p0"}
RIDGECREST = np.datetime64("2019-07-04T00:00:00")
HORIZON = 24.0


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def pcol(m):
    return f"etas_p_ge_{str(m).replace('.', 'p')}"


def clamp(p):
    return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def logloss_vec(y, p):
    p = clamp(p)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def reliability(y, p, nb=6):
    p = clamp(p)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, nb + 1)))
    out = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == len(edges) - 2 else p < hi)
        if m.sum() >= 5:
            out.append((float(p[m].mean()), float(y[m].mean()), int(m.sum())))
    return out


def monotone_incr(rel, tol=0.02):
    ys = [o[1] for o in rel]
    # allow tiny non-monotone wiggle (tol); require net increase & mostly rising
    incr = all(ys[i + 1] >= ys[i] - tol for i in range(len(ys) - 1))
    net = ys[-1] > ys[0]
    return bool(incr and net)


def rolling90_prevalence(full_daily, thr_col):
    y = full_daily[thr_col].values.astype(float)
    prev = np.full(len(full_daily), np.nan)
    train_rate = float(full_daily.loc[full_daily.split == "train", thr_col].mean())
    for i in range(len(full_daily)):
        lo = max(0, i - 90)
        if i - lo >= 10:
            prev[i] = y[lo:i].mean()
        else:
            prev[i] = y[:i].mean() if i > 0 else train_rate
    return prev


def evaluate(tag, base, insts_dates, thresholds):
    """Score ETAS vs both climatology variants on the given (sub)frame."""
    res = {}
    for m in thresholds:
        y = base[THR_COL[m]].astype(int).values
        npos = int(y.sum())
        p_e = base[pcol(m)].values
        p_cs = base[f"clim_static_{m}"].values
        p_cr = base[f"clim_roll90_{m}"].values
        dates = insts_dates
        row = dict(npos=npos, n=len(y), base_rate=float(y.mean()))
        if 0 < npos < len(y):
            row["auc"] = float(roc_auc_score(y, p_e))
            # PR-AUC with weekly-block CIs
            row["prauc_etas"] = block_bootstrap_metric(y, p_e, dates, "pr_auc", n_boot=1500, seed=0)
            row["prauc_clim_static"] = block_bootstrap_metric(y, p_cs, dates, "pr_auc", n_boot=1500, seed=1)
            row["prauc_clim_roll90"] = block_bootstrap_metric(y, p_cr, dates, "pr_auc", n_boot=1500, seed=2)
        row["ll_etas"] = float(log_loss(y, clamp(p_e), labels=[0, 1]))
        row["ll_clim_static"] = float(log_loss(y, clamp(p_cs), labels=[0, 1]))
        row["ll_clim_roll90"] = float(log_loss(y, clamp(p_cr), labels=[0, 1]))
        # DM tests on log-loss differentials: ETAS vs each climatology (neg => ETAS better)
        row["dm_vs_static"] = diebold_mariano(logloss_vec(y, p_e), logloss_vec(y, p_cs), dates, n_boot=1500)
        row["dm_vs_roll90"] = diebold_mariano(logloss_vec(y, p_e), logloss_vec(y, p_cr), dates, n_boot=1500)
        row["reliability"] = reliability(y, p_e)
        row["reliability_monotone"] = monotone_incr(row["reliability"]) if row["reliability"] else False
        res[m] = row
    return res


def main():
    log("Loading SoCal daily features + catalog")
    df = pd.read_parquet(os.path.join(ROOT, "results", "cache", "daily_features_SoCal.parquet"))
    df = df[df.split != "purged"].reset_index(drop=True)
    df["forecast_instant"] = pd.to_datetime(df["forecast_instant"]).dt.tz_localize(None)
    cat = load_socal_catalog(os.path.join(ROOT, "Data", "SoCal", "SCEDC_ComCat_2008_2019.csv"))

    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    log(f"train {len(tr)} / test {len(te)} days; catalog {len(cat)} events; "
        f"test span {te.forecast_instant.min().date()}..{te.forecast_instant.max().date()}")
    for m in THRESHOLDS:
        log(f"  M>={m}: train pos {int(tr[THR_COL[m]].sum())}, test pos {int(te[THR_COL[m]].sum())}")

    # ---- rolling-ETAS ----
    t0 = time.time()
    r = RollingETAS(m0=M0, cadence="monthly", lookback_days=30.0, n_fit_max=2000, maxiter=250)
    r.fit_rolling(cat, te.forecast_instant)
    bvals = [v["b"] for v in r.refits_.values()]
    log(f"rolling-ETAS: {len(r.refits_)} refits in {time.time()-t0:.1f}s; b in [{min(bvals):.3f},{max(bvals):.3f}]")
    fc = r.forecast_days(te.forecast_instant, cat, THRESHOLDS, HORIZON)
    base = te[["forecast_instant"] + [THR_COL[m] for m in THRESHOLDS] + ["daily_max_mag"]].copy()
    for m in THRESHOLDS:
        base[pcol(m)] = fc[pcol(m)].values

    # ---- climatology variants ----
    full = df.sort_values("forecast_instant").reset_index(drop=True)
    roll_map = full.set_index("forecast_instant")
    for m in THRESHOLDS:
        base[f"clim_static_{m}"] = float(tr[THR_COL[m]].mean())
        r90 = rolling90_prevalence(full, THR_COL[m])
        full[f"_r90_{m}"] = r90
        base[f"clim_roll90_{m}"] = full.set_index("forecast_instant").loc[base.forecast_instant, f"_r90_{m}"].values

    base.to_parquet(os.path.join(OUT, "socal_predictions_test.parquet"), index=False)

    # ---- WITHOUT-Ridgecrest (primary) and WITH-Ridgecrest (sensitivity) ----
    dates_all = base.forecast_instant.values
    mask_no_rc = base.forecast_instant.values.astype("datetime64[ns]") < RIDGECREST
    base_no = base[mask_no_rc].reset_index(drop=True)
    log(f"without-Ridgecrest: {len(base_no)}/{len(base)} test days (excluded {int((~mask_no_rc).sum())} from {str(RIDGECREST)})")
    for m in THRESHOLDS:
        log(f"  M>={m} without-RC test pos: {int(base_no[THR_COL[m]].sum())}")

    res_no = evaluate("without_RC", base_no, base_no.forecast_instant.values, THRESHOLDS)
    res_all = evaluate("with_RC", base, base.forecast_instant.values, THRESHOLDS)

    # ---- PASS/FAIL per frozen Gate-2.5 criterion (M>=3.0 without-RC) ----
    g = res_no[3.0]
    pra_e = g["prauc_etas"]["point"]
    pra_cs = g["prauc_clim_static"]["point"]
    pra_cr = g["prauc_clim_roll90"]["point"]
    beats_pr = (pra_e > pra_cs) and (pra_e > pra_cr)
    beats_ll = (g["ll_etas"] < g["ll_clim_static"]) and (g["ll_etas"] < g["ll_clim_roll90"])
    dm_ok = (g["dm_vs_static"]["a_better"] and g["dm_vs_static"]["p_boot"] < 0.05) and \
            (g["dm_vs_roll90"]["a_better"] and g["dm_vs_roll90"]["p_boot"] < 0.05)
    mono = g["reliability_monotone"]
    PASS = bool(beats_pr and beats_ll and dm_ok and mono)

    print("\n" + "=" * 72)
    print("SoCal POSITIVE CONTROL - M>=3.0 WITHOUT-Ridgecrest (frozen criterion)")
    print("=" * 72)
    print(f"  test pos-days: {g['npos']}/{g['n']}  (base rate {g['base_rate']:.3f})   AUC {g.get('auc', float('nan')):.3f}")
    print(f"  PR-AUC   ETAS {pra_e:.3f} [{g['prauc_etas']['ci_lo']:.3f},{g['prauc_etas']['ci_hi']:.3f}]  |  "
          f"clim-static {pra_cs:.3f}  clim-roll90 {pra_cr:.3f}   -> {'PASS' if beats_pr else 'FAIL'}")
    print(f"  log-loss ETAS {g['ll_etas']:.4f}  |  clim-static {g['ll_clim_static']:.4f}  "
          f"clim-roll90 {g['ll_clim_roll90']:.4f}   -> {'PASS' if beats_ll else 'FAIL'}")
    print(f"  DM ETAS vs static : mean_d {g['dm_vs_static']['mean_diff']:+.4f}  p_boot {g['dm_vs_static']['p_boot']:.3f}  "
          f"({'ETAS better' if g['dm_vs_static']['a_better'] else 'clim better'})")
    print(f"  DM ETAS vs roll90 : mean_d {g['dm_vs_roll90']['mean_diff']:+.4f}  p_boot {g['dm_vs_roll90']['p_boot']:.3f}  "
          f"({'ETAS better' if g['dm_vs_roll90']['a_better'] else 'clim better'})   -> {'PASS' if dm_ok else 'FAIL'}")
    print(f"  reliability monotone-increasing: {mono}   -> {'PASS' if mono else 'FAIL'}")
    print(f"  reliability curve: " + " ".join(f"{pm:.2f}->{ob:.2f}({n})" for pm, ob, n in g["reliability"]))
    print("\n  >>> CONTROL VERDICT: " + ("PASS (implementation validated; Geysers null is a finding; proceed to ML)"
                                          if PASS else "FAIL -> stop and audit ETAS"))

    print("\n-- M>=3.5 without-RC (reported, non-gating) --")
    h = res_no[3.5]
    print(f"  pos {h['npos']}/{h['n']}  PR-AUC ETAS {h.get('prauc_etas', {}).get('point', float('nan')):.3f} "
          f"vs roll90 {h.get('prauc_clim_roll90', {}).get('point', float('nan')):.3f}  "
          f"LL ETAS {h['ll_etas']:.4f} vs roll90 {h['ll_clim_roll90']:.4f}")

    # ---- persist ----
    def _clean(o):
        if isinstance(o, dict):
            return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [_clean(v) for v in o]
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        return o
    payload = {"m0": M0, "thresholds": list(THRESHOLDS), "ridgecrest_excl": str(RIDGECREST),
               "n_refits": len(r.refits_), "b_range": [min(bvals), max(bvals)],
               "PASS_without_RC_M3.0": PASS,
               "criterion_flags": {"beats_prauc": beats_pr, "beats_logloss": beats_ll,
                                   "dm_sig": dm_ok, "reliability_monotone": mono},
               "without_RC": res_no, "with_RC": res_all}
    with open(os.path.join(OUT, "socal_control_results.json"), "w") as f:
        json.dump(_clean(payload), f, indent=2)
    log(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
