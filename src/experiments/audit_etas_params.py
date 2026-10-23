# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 13:51:52 2026

@author: Ali Mehrabifard

Audit: compares the saved southern California ETAS forecasts with a recent-count predictor,
and prints the ETAS parameters fitted on several history windows.
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.daily_features import load_socal_catalog
from src.models.etas_model import ETASModel
from src.models.rolling_etas import aki_utsu_b

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
_D = np.timedelta64(1, "D")


def naive_count(cat_t, cat_m, inst, ndays, mmin):
    out = np.empty(len(inst))
    lo_edge = inst - np.timedelta64(int(ndays), "D")
    for i in range(len(inst)):
        lo = np.searchsorted(cat_t, lo_edge[i], "left")
        hi = np.searchsorted(cat_t, inst[i], "left")
        seg = cat_m[lo:hi]
        out[i] = float(np.sum(seg >= mmin))
    return out


def main():
    socal = load_socal_catalog(os.path.join(ROOT, "Data", "SoCal", "SCEDC_ComCat_2008_2019.csv"))
    socal["datetime"] = pd.to_datetime(socal["datetime"]).dt.tz_localize(None)
    ct = socal["datetime"].values.astype("datetime64[ns]")
    cm = socal["mag"].values.astype(float)

    # (1) correlation ETAS P vs naive recent count on SoCal test
    pred = pd.read_parquet(os.path.join(ROOT, "results", "hazard_daily", "socal_control",
                                        "socal_predictions_test.parquet"))
    pred["forecast_instant"] = pd.to_datetime(pred["forecast_instant"]).dt.tz_localize(None)
    inst = pred["forecast_instant"].values.astype("datetime64[ns]")
    p_etas = pred["etas_p_ge_3p0"].values.astype(float)
    y = pred["y_ge_3p0"].astype(int).values

    n7_2 = naive_count(ct, cm, inst, 7, 2.0)
    n7_3 = naive_count(ct, cm, inst, 7, 3.0)
    n1_2 = naive_count(ct, cm, inst, 1, 2.0)

    print("=== (1) Is ETAS P inverted vs recent activity? (SoCal test, all days) ===")
    for nm, v in (("count>=2.0 last7d", n7_2), ("count>=3.0 last7d", n7_3), ("count>=2.0 last1d", n1_2)):
        r = stats.spearmanr(p_etas, v)
        print(f"  spearman(ETAS P(M>=3), {nm}) = {r.statistic:+.3f}  (p={r.pvalue:.1e})")
    ry = stats.spearmanr(p_etas, y)
    print(f"  spearman(ETAS P(M>=3), outcome y) = {ry.statistic:+.3f}  (p={ry.pvalue:.1e})")
    print(f"  spearman(naive count>=2.0 last7d, outcome y) = "
          f"{stats.spearmanr(n7_2, y).statistic:+.3f}")
    print("  --> If ETAS P correlates POSITIVELY with recent count but NEGATIVELY with y,")
    print("      the exceedance mapping (fixed-b GR x total-rate) is the inverter, not a code bug.")
    print("  --> If ETAS P correlates NEGATIVELY with recent count, the forecast itself is broken.")

    # (2) fitted parameters on a few SoCal windows
    print("\n=== (2) Fitted single-ETAS parameters on SoCal history windows ===")
    m0 = 2.0
    cat = socal[socal["mag"] >= m0].sort_values("datetime").reset_index(drop=True)
    boundaries = [pd.Timestamp("2018-01-01"), pd.Timestamp("2018-07-01"),
                  pd.Timestamp("2019-01-01"), pd.Timestamp("2019-06-01")]
    print(f"  m0={m0}; bounds shown as: fit on last 2000 events strictly before boundary")
    hdr = f"  {'boundary':<12} {'nfit':>5} {'mu':>8} {'K':>8} {'alpha':>6} {'c':>8} {'p':>6} {'b_MLE':>6} {'b_aki':>6} {'dLL':>8}"
    print(hdr)
    for bnd in boundaries:
        hist = cat[cat["datetime"] < bnd]
        if len(hist) < 200:
            print(f"  {str(bnd.date()):<12}  too few ({len(hist)})")
            continue
        fit_hist = hist.tail(2000)
        model = ETASModel(m0=m0)
        model.fit(fit_hist, m0=m0, lookback_days=30.0, n_fit_max=2000, maxiter=250)
        b_aki = aki_utsu_b(hist["mag"].values, m0)
        pr = model.params_dict()
        alpha_flag = " <-alpha@lowbound" if pr["alpha"] <= 0.55 else ""
        print(f"  {str(bnd.date()):<12} {model._fit_n_events:>5} {pr['mu']:>8.4f} {pr['K']:>8.4f} "
              f"{pr['alpha']:>6.3f} {pr['c']:>8.4f} {pr['p']:>6.3f} {pr['b']:>6.3f} {b_aki:>6.3f} "
              f"{model.log_likelihood_improvement():>8.1f}{alpha_flag}")
    print("\n  Interpretation: healthy tectonic ETAS ~ alpha 0.8-1.5, K>0, p 1.05-1.3, dLL>>0.")
    print("  alpha pinned near 0.5 (lower bound) or K~0 => productivity mis-fit => lambda driven by")
    print("  tiny-event count, not large-event triggering => exceedance ranking degrades/inverts.")


if __name__ == "__main__":
    main()
