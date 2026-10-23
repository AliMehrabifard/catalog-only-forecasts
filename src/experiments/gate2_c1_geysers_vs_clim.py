# -*- coding: utf-8 -*-
"""
Created on Sun Jul 19 06:53:34 2026

@author: Ali Mehrabifard

The Geysers: distributional CatBoost against the rolling 90-day climatology at M>=2.0 and
2.5 (PR-AUC bootstrap difference, Diebold-Mariano tests on log loss and Brier, twCRPS),
with Holm-Bonferroni correction. Uses the saved forecasts; no retraining.
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.train.gate2_stats import (diebold_mariano, week_ids, twcrps_from_cdf,
                                    holm_bonferroni)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "hazard_daily")
M0 = 0.5
TAIL = 3.0
NBOOT = 2000
# climatological Poisson-GR (train-era) for the clim x GR daily-max CDF
LAM_CLIM = 30.2158        # mean daily count of M>=m0 over train span
B_CLIM = 0.8904           # Aki-Utsu b on train catalog


def clamp(p):
    return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def tag(m):
    return str(m).replace(".", "p")


def pr_diff_bootstrap(y, pa, pb, dates, seed=7):
    """Paired weekly-block bootstrap of PR-AUC(a) - PR-AUC(b)."""
    weeks = week_ids(dates); uniq = np.unique(weeks)
    groups = {w: np.where(weeks == w)[0] for w in uniq}
    rng = np.random.default_rng(seed)
    bd = np.empty(NBOOT)
    for i in range(NBOOT):
        picks = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([groups[w] for w in picks])
        yi = y[idx]
        if yi.sum() == 0 or yi.sum() == yi.size:
            bd[i] = np.nan; continue
        bd[i] = average_precision_score(yi, pa[idx]) - average_precision_score(yi, pb[idx])
    bd = bd[np.isfinite(bd)]
    d0 = average_precision_score(y, pa) - average_precision_score(y, pb)
    lo, hi = np.percentile(bd, [2.5, 97.5])
    p_boot = 2 * min(np.mean(bd >= 0), np.mean(bd <= 0))
    return dict(diff=float(d0), ci_lo=float(lo), ci_hi=float(hi),
                p_boot=float(min(p_boot, 1)), a_beats_b_sig=bool(lo > 0))


def main():
    df = pd.read_parquet(os.path.join(OUT, "predictions_test.parquet"))
    dates = df["forecast_instant"].values
    grid = np.load(os.path.join(OUT, "grid.npy"))
    dist_cdf = np.load(os.path.join(OUT, "dist_cdf_test_seedmean.npy"))
    y_max = df["daily_max_mag"].values.astype(float)
    n_nan = int(np.isnan(y_max).sum())
    y_max = np.where(np.isfinite(y_max), y_max, M0)   # censor no-event days
    print(f"Geysers test days {len(df)}, weeks {np.unique(week_ids(dates)).size}, "
          f"floored {n_nan} no-event day(s) to m0={M0}")

    # ---- best-ETAS exceedance column per tier (variant with highest PR-AUC) ----
    ETAS_VARIANTS = ["etas_monthly", "etas_quarterly", "etas_expanding"]

    def best_etas(m):
        y = df[f"y_ge_{tag(m)}"].values.astype(int)
        best, ap0 = None, -1
        for v in ETAS_VARIANTS:
            c = f"{v}_p_ge_{tag(m)}"
            if c in df:
                ap = average_precision_score(y, df[c].values)
                if ap > ap0:
                    ap0, best = ap, c
        return best

    # ==================================================================
    # A. dist & ETAS vs rolling-90d climatology at M>=2.0 & 2.5
    # ==================================================================
    fam_p = {}            # family of p-values for Holm (proper-score tests)
    rows = []
    for m in (2.0, 2.5):
        y = df[f"y_ge_{tag(m)}"].values.astype(int)
        p_dist = clamp(df[f"dist_p_ge_{tag(m)}"].values)
        p_cl = clamp(df[f"roll90_p_ge_{tag(m)}"].values)
        p_et = clamp(df[best_etas(m)].values)

        pr = pr_diff_bootstrap(y, p_dist, p_cl, dates, seed=int(10 * m))
        ll_dist = -(y * np.log(p_dist) + (1 - y) * np.log(1 - p_dist))
        ll_cl = -(y * np.log(p_cl) + (1 - y) * np.log(1 - p_cl))
        br_dist = (p_dist - y) ** 2; br_cl = (p_cl - y) ** 2
        dm_ll = diebold_mariano(ll_dist, ll_cl, dates=dates, n_boot=NBOOT, seed=1)
        dm_br = diebold_mariano(br_dist, br_cl, dates=dates, n_boot=NBOOT, seed=2)
        fam_p[f"prauc_dist_vs_clim_m{tag(m)}"] = pr["p_boot"]
        fam_p[f"logloss_dist_vs_clim_m{tag(m)}"] = dm_ll.get("p_boot", 1.0)
        rows.append(dict(
            tier=m, n_pos=int(y.sum()),
            pr_dist=round(average_precision_score(y, p_dist), 4),
            pr_clim=round(average_precision_score(y, p_cl), 4),
            pr_etas=round(average_precision_score(y, p_et), 4),
            pr_diff=round(pr["diff"], 4), pr_ci=[round(pr["ci_lo"], 4), round(pr["ci_hi"], 4)],
            pr_p=round(pr["p_boot"], 4), pr_dist_beats_clim_sig=pr["a_beats_b_sig"],
            ll_dist=round(float(ll_dist.mean()), 4), ll_clim=round(float(ll_cl.mean()), 4),
            dm_ll_p=round(dm_ll.get("p_boot", 1.0), 4), dm_ll_dist_better=bool(dm_ll["a_better"]),
            dm_brier_p=round(dm_br.get("p_boot", 1.0), 4), dm_brier_dist_better=bool(dm_br["a_better"])))

    # ==================================================================
    # B. dist vs climatology x GR daily-max CDF on twCRPS(z>=3.0)
    # ==================================================================
    # clim x GR daily-max CDF: F(m) = P(daily max < m) = exp(-lam_clim * 10^(-b(m-m0)))
    clim_gr_cdf_row = np.exp(-LAM_CLIM * np.power(10.0, -B_CLIM * (grid - M0)))
    clim_gr_cdf_row = np.clip(clim_gr_cdf_row, 0.0, 1.0)
    clim_gr_cdf = np.tile(clim_gr_cdf_row, (len(df), 1))

    tw_dist = twcrps_from_cdf(y_max, grid, dist_cdf, weight=TAIL)
    tw_clim = twcrps_from_cdf(y_max, grid, clim_gr_cdf, weight=TAIL)
    dm_tw = diebold_mariano(tw_dist, tw_clim, dates=dates, n_boot=NBOOT, seed=3)
    fam_p["twcrps_dist_vs_climGR_tail3.0"] = dm_tw.get("p_boot", 1.0)

    # ==================================================================
    # Holm across the proper-score family
    # ==================================================================
    holm = holm_bonferroni(fam_p)

    # ==================================================================
    # Branch letter
    # ==================================================================
    # dist significantly beats climatology if any Holm-significant test where dist is better
    sig_hits = []
    for r in rows:
        if r["pr_dist_beats_clim_sig"] and holm[f"prauc_dist_vs_clim_m{tag(r['tier'])}"]["reject"]:
            sig_hits.append(f"PR-AUC dist>clim @M>={r['tier']}")
        if r["dm_ll_dist_better"] and holm[f"logloss_dist_vs_clim_m{tag(r['tier'])}"]["reject"]:
            sig_hits.append(f"log-loss dist>clim @M>={r['tier']}")
    if dm_tw["a_better"] and holm["twcrps_dist_vs_climGR_tail3.0"]["reject"]:
        sig_hits.append("twCRPS dist>climGR @z>=3.0")
    branch = "R-A-modest" if sig_hits else "R-B"

    # ==================================================================
    # report
    # ==================================================================
    print("\n" + "=" * 78)
    print("C1 - Geysers: does distributional ML beat CLIMATOLOGY? (frozen criterion-2)")
    print("=" * 78)
    for r in rows:
        print(f"\nM>={r['tier']}  (pos {r['n_pos']})")
        print(f"  PR-AUC  dist {r['pr_dist']} vs roll90-clim {r['pr_clim']} (ETAS-best {r['pr_etas']})  "
              f"diff {r['pr_diff']:+} CI {r['pr_ci']} p {r['pr_p']}  dist-sig>clim={r['pr_dist_beats_clim_sig']}")
        print(f"  log-loss dist {r['ll_dist']} vs clim {r['ll_clim']}  DM p {r['dm_ll_p']} dist-better={r['dm_ll_dist_better']}")
        print(f"  Brier    DM p {r['dm_brier_p']} dist-better={r['dm_brier_dist_better']}")
    print(f"\ntwCRPS(z>={TAIL})  dist {tw_dist.mean():.4f} vs clim x GR {tw_clim.mean():.4f}  "
          f"DM mean_diff {dm_tw['mean_diff']:+.4f} p {dm_tw.get('p_boot')} dist-better={dm_tw['a_better']}")
    print("\nHolm-adjusted proper-score family:")
    for k, v in holm.items():
        print(f"  {k}: p {v['p']:.4f} -> p_holm {v['p_holm']:.4f}  reject={v['reject']}")
    print("\n" + "-" * 78)
    print(f"Significant dist>climatology hits (Holm): {sig_hits if sig_hits else 'NONE'}")
    print(f">>> BRANCH LETTER: {branch}")
    print("    R-A-modest = ML recovers a small but significant edge over climatology somewhere;")
    print("    R-B        = nothing beats climatology at the daily task (clean forecastability bound).")

    def _clean(o):
        if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        return o
    payload = dict(catalog="Geysers", tail=TAIL, lam_clim=LAM_CLIM, b_clim=B_CLIM,
                   common_tiers=rows,
                   twcrps=dict(dist=float(tw_dist.mean()), clim_gr=float(tw_clim.mean()), dm=dm_tw),
                   holm=holm, sig_hits=sig_hits, branch_letter=branch)
    with open(os.path.join(OUT, "gate2_c1_branch_letter.json"), "w") as f:
        json.dump(_clean(payload), f, indent=2)
    print(f"\nSaved -> {os.path.join(OUT, 'gate2_c1_branch_letter.json')}")


if __name__ == "__main__":
    main()
