# -*- coding: utf-8 -*-
"""
Created on Sun Jul 19 06:54:52 2026

@author: Ali Mehrabifard

Equivalence bounds for the null comparisons (Table 5): paired weekly-block bootstrap
intervals of the PR-AUC and log-loss differences between each model and the rolling
90-day climatology. Uses the saved forecasts; no retraining.
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.train.gate2_stats import week_ids

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "hazard_daily")
RIDGECREST = np.datetime64("2019-07-04T00:00:00")
NBOOT = 2000


def clamp(p):
    return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def tag(m):
    return str(m).replace(".", "p")


def paired_boot(y, p_model, p_clim, dates, seed):
    """Weekly-block bootstrap CIs for ΔPR-AUC (model−clim) and Δlog-loss (model−clim)."""
    weeks = week_ids(dates); uniq = np.unique(weeks)
    groups = {w: np.where(weeks == w)[0] for w in uniq}
    rng = np.random.default_rng(seed)
    dpr = np.full(NBOOT, np.nan); dll = np.full(NBOOT, np.nan)
    for i in range(NBOOT):
        picks = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([groups[w] for w in picks])
        yi = y[idx]
        if yi.sum() == 0 or yi.sum() == yi.size:
            continue
        dpr[i] = average_precision_score(yi, p_model[idx]) - average_precision_score(yi, p_clim[idx])
        dll[i] = (log_loss(yi, p_model[idx], labels=[0, 1]) - log_loss(yi, p_clim[idx], labels=[0, 1]))
    dpr = dpr[np.isfinite(dpr)]; dll = dll[np.isfinite(dll)]
    pr0 = average_precision_score(y, p_model) - average_precision_score(y, p_clim)
    ll0 = log_loss(y, p_model, labels=[0, 1]) - log_loss(y, p_clim, labels=[0, 1])
    return dict(
        d_prauc=round(float(pr0), 4), prauc_ci=[round(float(np.percentile(dpr, 2.5)), 4),
                                                round(float(np.percentile(dpr, 97.5)), 4)],
        d_logloss=round(float(ll0), 4), logloss_ci=[round(float(np.percentile(dll, 2.5)), 4),
                                                    round(float(np.percentile(dll, 97.5)), 4)])


def best_col(df, y, cands):
    best, ap0 = None, -1
    for c in cands:
        if c in df:
            ap = average_precision_score(y, df[c].values)
            if ap > ap0:
                ap0, best = ap, c
    return best


def bound_sentence(d):
    """Turn a differential CI into an equivalence-style bound sentence (PR-AUC)."""
    lo, hi = d["prauc_ci"]
    return f"ΔPR-AUC {d['d_prauc']:+} (95% CI [{lo:+}, {hi:+}]); any advantage bounded ≤ {hi:+}"


def main():
    results = []

    # ---------------- SoCal without-Ridgecrest ----------------
    s = pd.read_parquet(os.path.join(OUT, "socal_ml", "socal_predictions_test.parquet"))
    s["forecast_instant"] = pd.to_datetime(s["forecast_instant"]).dt.tz_localize(None)
    no = s[s.forecast_instant.values.astype("datetime64[ns]") < RIDGECREST].reset_index(drop=True)
    dts = no.forecast_instant.values
    for m in (3.0, 3.5):
        y = no[f"y_ge_{tag(m)}"].values.astype(int)
        p_cl = clamp(no[f"roll90_p_ge_{tag(m)}"].values)
        ml_col = best_col(no, y, [f"dist_p_ge_{tag(m)}", f"cb_m{tag(m)}_mean"])
        et_col = best_col(no, y, [f"etas_monthly_p_ge_{tag(m)}", f"etas_quarterly_p_ge_{tag(m)}",
                                  f"etas_expanding_p_ge_{tag(m)}"])
        for lab, col in [("ML-best", ml_col), ("ETAS-best", et_col)]:
            d = paired_boot(y, clamp(no[col].values), p_cl, dts, seed=int(100 * m) + len(lab))
            results.append(dict(catalog="SoCal", subset="without_RC", tier=m, n_pos=int(y.sum()),
                                model=lab, model_col=col, **d))

    # ---------------- Geysers common tiers: ETAS vs clim ----------------
    g = pd.read_parquet(os.path.join(OUT, "predictions_test.parquet"))
    gdts = g["forecast_instant"].values
    for m in (2.0, 2.5):
        y = g[f"y_ge_{tag(m)}"].values.astype(int)
        p_cl = clamp(g[f"roll90_p_ge_{tag(m)}"].values)
        et_col = best_col(g, y, [f"etas_monthly_p_ge_{tag(m)}", f"etas_quarterly_p_ge_{tag(m)}",
                                 f"etas_expanding_p_ge_{tag(m)}"])
        d = paired_boot(y, clamp(g[et_col].values), p_cl, gdts, seed=int(200 * m))
        results.append(dict(catalog="Geysers", subset="full_test", tier=m, n_pos=int(y.sum()),
                            model="ETAS-best", model_col=et_col, **d))

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT, "gate2_c3_equivalence_bounds.csv"), index=False)
    with open(os.path.join(OUT, "gate2_c3_equivalence_bounds.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("=" * 90)
    print("C3 - Equivalence-style bounds on load-bearing nulls (vs stronger roll90 climatology)")
    print("=" * 90)
    print(f"{'catalog':>8} {'subset':>10} {'tier':>5} {'pos':>4} {'model':>9} | "
          f"{'ΔPR-AUC':>8} {'PR 95% CI':>18} | {'Δlog-loss':>9} {'LL 95% CI':>18}")
    for r in results:
        print(f"{r['catalog']:>8} {r['subset']:>10} {r['tier']:>5} {r['n_pos']:>4} {r['model']:>9} | "
              f"{r['d_prauc']:>+8.4f} [{r['prauc_ci'][0]:>+7.4f},{r['prauc_ci'][1]:>+7.4f}] | "
              f"{r['d_logloss']:>+9.4f} [{r['logloss_ci'][0]:>+7.4f},{r['logloss_ci'][1]:>+7.4f}]")
    print("\nReading: Δ>0 PR-AUC or Δ<0 log-loss favors the model over climatology. A CI that spans 0")
    print("is an equivalence bound (no detectable advantage), and its edges cap how large any true")
    print("advantage could plausibly be - the forecastability bound.")
    print(f"\nSaved -> gate2_c3_equivalence_bounds.csv / .json")


if __name__ == "__main__":
    main()
