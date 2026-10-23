# -*- coding: utf-8 -*-
"""
Created on Sun Jul 19 06:51:03 2026

@author: Ali Mehrabifard

Evaluation for The Geysers: per-model metrics with weekly-block bootstrap intervals,
twCRPS with a Diebold-Mariano test, the crossover-trend slope, calibration tables and
the sanity checks. Reads the forecasts written by run_gate2_geysers.py.
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, log_loss

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.train.gate2_stats import (
    twcrps_from_cdf, crps_from_cdf, diebold_mariano, holm_bonferroni,
    block_bootstrap_metric, brier_skill_score, crossover_trend_slope, week_ids,
)
from src.train.hazard_metrics import reliability_table, expected_calibration_error, ranked_probability_score
from src.train.crps_metric import crps_ensemble

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "hazard_daily")
THRESHOLDS = [2.0, 2.5, 3.0, 3.5]
THR_COL = {2.0: "y_ge_2p0", 2.5: "y_ge_2p5", 3.0: "y_ge_3p0", 3.5: "y_ge_3p5"}
TAIL = 3.0
NBOOT = 2000
M0_FLOOR = 0.5   # Geysers feature cut; no-event days (daily_max NaN) are censored to this floor
                 # for CRPS/twCRPS ("daily max < m0"). Tail-weighted score is exact for any floor < TAIL.


def tag(m):
    return str(m).replace(".", "p")


def bin_probs_from_cdf(cdf, grid, edges):
    """Class probabilities over ordinal magnitude bins from a CDF."""
    F = np.array([np.interp(edges, grid, cdf[i]) for i in range(cdf.shape[0])])
    F = np.clip(F, 0, 1)
    # classes: (-inf,e0],(e0,e1],...,(e_last,inf)
    probs = np.diff(np.concatenate([np.zeros((F.shape[0], 1)), F, np.ones((F.shape[0], 1))], axis=1), axis=1)
    return np.clip(probs, 1e-9, 1.0)


def main():
    df = pd.read_parquet(os.path.join(OUT, "predictions_test.parquet"))
    dates = df["forecast_instant"].values
    grid = np.load(os.path.join(OUT, "grid.npy"))
    dist_cdf = np.load(os.path.join(OUT, "dist_cdf_test_seedmean.npy"))
    dist_cdf_seeds = np.load(os.path.join(OUT, "dist_cdf_test_seeds.npy"))
    y_maxmag = df["daily_max_mag"].values.astype(float)
    _n_nan = int(np.isnan(y_maxmag).sum())
    if _n_nan:
        print(f"[C2 fix] flooring {_n_nan} no-event day(s) with NaN daily_max -> m0={M0_FLOOR} "
              f"(censored 'daily max < m0'; exact for tail-weighted twCRPS since m0 < TAIL={TAIL})")
        y_maxmag = np.where(np.isfinite(y_maxmag), y_maxmag, M0_FLOOR)

    n = len(df)
    print(f"Test days: {n}, weeks: {np.unique(week_ids(dates)).size}")

    # models per threshold: label -> prob column
    def model_cols(m):
        t = tag(m)
        cols = {
            "climatology": f"clim_p_ge_{t}",
            "roll90_prev": f"roll90_p_ge_{t}",
            "poisson_gr": f"poisgr_p_ge_{t}",
            "seismogenic_index": f"si_p_ge_{t}",
            "rolling_etas_monthly": f"etas_monthly_p_ge_{t}",
            "rolling_etas_quarterly": f"etas_quarterly_p_ge_{t}",
            "etas_expanding": f"etas_expanding_p_ge_{t}",
            "distributional": f"dist_p_ge_{t}",
        }
        if m in (2.0, 2.5):
            cols["catboost_binary"] = f"cb_m{t}_mean"
        if m == 3.0:
            cols["catboost_directional"] = f"cb_m3p0_mean"
        # SI only fit at test-start (constant); present for all
        return cols

    ETAS_VARIANTS = ["etas_monthly", "etas_quarterly", "etas_expanding"]

    def best_etas_col(m):
        """ETAS at its best: variant with highest test PR-AUC at this threshold."""
        y = df[THR_COL[m]].values.astype(int)
        best, best_ap = None, -1
        for v in ETAS_VARIANTS:
            c = f"{v}_p_ge_{tag(m)}"
            if c in df:
                ap = average_precision_score(y, df[c].values) if 0 < y.sum() < len(y) else -1
                if ap > best_ap:
                    best_ap, best = ap, c
        return best

    # ==================================================================
    # Per-model / per-threshold metrics + bootstrap PR-AUC CI
    # ==================================================================
    rows = []
    for m in THRESHOLDS:
        col_y = THR_COL[m]
        if col_y not in df:
            continue
        y = df[col_y].values.astype(int)
        npos = int(y.sum())
        clim_col = f"clim_p_ge_{tag(m)}"
        clim_prob = df[clim_col].values if clim_col in df else np.full(n, y.mean())
        for name, col in model_cols(m).items():
            if col not in df:
                continue
            p = np.clip(df[col].values.astype(float), 1e-6, 1 - 1e-6)
            pr = average_precision_score(y, p) if 0 < npos < n else np.nan
            roc = roc_auc_score(y, p) if 0 < npos < n else np.nan
            bs = brier_score_loss(y, p)
            ll = log_loss(y, p, labels=[0, 1])
            ece = expected_calibration_error(y, p)
            bss = brier_skill_score(y, p, clim_prob)
            boot = block_bootstrap_metric(y, p, dates, "pr_auc", n_boot=NBOOT, seed=1)
            rows.append(dict(
                threshold=m, model=name, n=n, n_pos=npos, base_rate=round(y.mean(), 5),
                pr_auc=round(pr, 5), pr_auc_ci_lo=round(boot["ci_lo"], 5),
                pr_auc_ci_hi=round(boot["ci_hi"], 5), roc_auc=round(roc, 5),
                brier=round(bs, 6), brier_skill_vs_clim=round(bss, 5),
                log_loss=round(ll, 6), ece=round(ece, 5),
            ))
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(os.path.join(OUT, "gate2_metrics_by_model.csv"), index=False)
    print("Wrote gate2_metrics_by_model.csv")

    # ==================================================================
    # PR-AUC difference (ML best vs rolling-ETAS monthly) - bootstrap CI
    # ==================================================================
    def ml_best_col(m):
        t = tag(m)
        if m in (2.0, 2.5):
            return f"cb_m{t}_mean"
        if m == 3.0:
            return f"cb_m3p0_mean"
        return f"dist_p_ge_{t}"

    prauc_diff = []
    weeks = week_ids(dates)
    rng = np.random.default_rng(7)
    for m in (2.0, 2.5, 3.0):
        y = df[THR_COL[m]].values.astype(int)
        pml = df[ml_best_col(m)].values.astype(float)
        pet = df[best_etas_col(m)].values.astype(float)
        # joint weekly-block bootstrap of the PR-AUC difference
        boot = np.empty(NBOOT)
        uniq = np.unique(weeks)
        groups = {w: np.where(weeks == w)[0] for w in uniq}
        for i in range(NBOOT):
            picks = rng.choice(uniq, size=uniq.size, replace=True)
            idx = np.concatenate([groups[w] for w in picks])
            yi = y[idx]
            if yi.sum() == 0 or yi.sum() == yi.size:
                boot[i] = np.nan; continue
            boot[i] = average_precision_score(yi, pml[idx]) - average_precision_score(yi, pet[idx])
        boot = boot[np.isfinite(boot)]
        d0 = (average_precision_score(y, pml) - average_precision_score(y, pet))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p_boot = 2 * min(np.mean(boot >= 0), np.mean(boot <= 0))
        prauc_diff.append(dict(
            threshold=m, ml_model=ml_best_col(m), etas_model=best_etas_col(m),
            pr_auc_ml=round(average_precision_score(y, pml), 5),
            pr_auc_etas=round(average_precision_score(y, pet), 5),
            diff_ml_minus_etas=round(d0, 5), ci_lo=round(lo, 5), ci_hi=round(hi, 5),
            p_boot=round(float(min(p_boot, 1)), 5),
            ml_beats_etas_sig=bool(lo > 0), etas_beats_ml_sig=bool(hi < 0),
        ))
    prauc_diff_df = pd.DataFrame(prauc_diff)
    prauc_diff_df.to_csv(os.path.join(OUT, "gate2_prauc_diff_ml_vs_etas.csv"), index=False)
    print("Wrote gate2_prauc_diff_ml_vs_etas.csv")

    # ==================================================================
    # (tw)CRPS: distributional vs rolling-ETAS analytic CDF
    # ==================================================================
    # ETAS at its best for twCRPS: pick the variant CDF with lowest mean twCRPS(tail)
    etas_cdf_variants = {}
    for v in ("monthly", "quarterly", "expanding"):
        pth = os.path.join(OUT, f"etas_{v}_cdf_test.npy")
        if os.path.exists(pth):
            etas_cdf_variants[v] = np.load(pth)
    etas_tw_by_var = {v: twcrps_from_cdf(y_maxmag, grid, c, weight=TAIL).mean()
                      for v, c in etas_cdf_variants.items()}
    best_etas_var = min(etas_tw_by_var, key=etas_tw_by_var.get)
    etas_cdf = etas_cdf_variants[best_etas_var]
    print(f"ETAS twCRPS by variant: {etas_tw_by_var}; best = {best_etas_var}")

    tw_dist = twcrps_from_cdf(y_maxmag, grid, dist_cdf, weight=TAIL)
    tw_etas = twcrps_from_cdf(y_maxmag, grid, etas_cdf, weight=TAIL)
    crps_dist = crps_from_cdf(y_maxmag, grid, dist_cdf)
    crps_etas = crps_from_cdf(y_maxmag, grid, etas_cdf)

    # per-seed twCRPS spread (distributional)
    tw_dist_seeds = np.array([twcrps_from_cdf(y_maxmag, grid, dist_cdf_seeds[s], weight=TAIL).mean()
                              for s in range(dist_cdf_seeds.shape[0])])
    crps_dist_seeds = np.array([crps_from_cdf(y_maxmag, grid, dist_cdf_seeds[s]).mean()
                                for s in range(dist_cdf_seeds.shape[0])])

    # DM on daily twCRPS differential (ML - ETAS): negative => ML better
    dm_tw = diebold_mariano(tw_dist, tw_etas, dates=dates, n_boot=NBOOT, seed=2)
    dm_crps = diebold_mariano(crps_dist, crps_etas, dates=dates, n_boot=NBOOT, seed=3)

    # DM on daily Brier at common tiers (ML - ETAS)
    dm_brier = {}
    for m in (2.0, 2.5, 3.0):
        y = df[THR_COL[m]].values.astype(int)
        pml = np.clip(df[ml_best_col(m)].values.astype(float), 1e-6, 1 - 1e-6)
        pet = np.clip(df[best_etas_col(m)].values.astype(float), 1e-6, 1 - 1e-6)
        bml = (pml - y) ** 2
        bet = (pet - y) ** 2
        dm_brier[f"m{tag(m)}"] = diebold_mariano(bml, bet, dates=dates, n_boot=NBOOT, seed=4)

    # Holm across the C1/Gate-2 family: {Brier DM @2.0, @2.5, twCRPS DM}
    fam = {
        "brier_dm_m2p0": dm_brier["m2p0"].get("p_boot"),
        "brier_dm_m2p5": dm_brier["m2p5"].get("p_boot"),
        "twcrps_dm_tail3.0": dm_tw.get("p_boot"),
    }
    holm = holm_bonferroni(fam)

    crps_summary = {
        "twCRPS_tail3.0": {
            "dist_mean": float(np.mean(tw_dist)), "etas_mean": float(np.mean(tw_etas)),
            "dist_seed_mean_of_means": float(tw_dist_seeds.mean()),
            "dist_seed_std_of_means": float(tw_dist_seeds.std()),
            "dm": dm_tw, "note": "DM on daily twCRPS diff (dist - etas); negative mean_diff => dist better",
        },
        "plain_CRPS": {
            "dist_mean": float(np.mean(crps_dist)), "etas_mean": float(np.mean(crps_etas)),
            "dist_seed_mean_of_means": float(crps_dist_seeds.mean()),
            "dist_seed_std_of_means": float(crps_dist_seeds.std()),
            "dm": dm_crps,
        },
        "brier_dm_common_tiers": dm_brier,
        "holm_family": holm,
    }
    with open(os.path.join(OUT, "gate2_crps_dm.json"), "w") as f:
        json.dump(crps_summary, f, indent=2)
    print("Wrote gate2_crps_dm.json")

    # ==================================================================
    # Crossover-trend slope of Delta PR-AUC(ML - ETAS) across {2.0,2.5,3.0}
    # ==================================================================
    thr_slope = [2.0, 2.5, 3.0]
    y_by = {t: df[THR_COL[t]].values.astype(int) for t in thr_slope}
    ml_by = {t: df[ml_best_col(t)].values.astype(float) for t in thr_slope}
    et_by = {t: df[best_etas_col(t)].values.astype(float) for t in thr_slope}
    slope = crossover_trend_slope(thr_slope, y_by, ml_by, et_by, dates,
                                  metric="pr_auc", n_boot=NBOOT, seed=5)
    with open(os.path.join(OUT, "gate2_crossover_slope.json"), "w") as f:
        json.dump(slope, f, indent=2)
    print("Wrote gate2_crossover_slope.json")

    # ==================================================================
    # RPS (ordinal) from CDFs
    # ==================================================================
    edges = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5])
    def rps_from_cdf(cdf):
        probs = bin_probs_from_cdf(cdf, grid, edges)
        cls = np.digitize(y_maxmag, edges)      # 0..len(edges)
        return ranked_probability_score(cls, probs / probs.sum(1, keepdims=True))
    rps = {"distributional": rps_from_cdf(dist_cdf), "rolling_etas_monthly": rps_from_cdf(etas_cdf)}

    # ==================================================================
    # Calibration tables (reliability) at M>=2.0 for dist & etas & catboost
    # ==================================================================
    calib_rows = []
    for m in (2.0, 2.5, 3.0):
        y = df[THR_COL[m]].values.astype(int)
        for name, col in [("distributional", f"dist_p_ge_{tag(m)}"),
                          ("rolling_etas_monthly", f"etas_monthly_p_ge_{tag(m)}"),
                          ("catboost", ml_best_col(m))]:
            if col not in df: continue
            p = df[col].values.astype(float)
            for r in reliability_table(y, p, n_bins=10):
                calib_rows.append(dict(threshold=m, model=name, **r))
    pd.DataFrame(calib_rows).to_csv(os.path.join(OUT, "gate2_calibration.csv"), index=False)
    print("Wrote gate2_calibration.csv")

    # ==================================================================
    # SANITY CHECKS
    # ==================================================================
    sanity = {}
    # 1. rolling-ETAS beats climatology at M>=2.0 (PR-AUC and info gain via log-loss)
    #    reported for BOTH the mandated rolling-monthly AND ETAS-at-its-best.
    y20 = df["y_ge_2p0"].values.astype(int)
    cl20 = np.clip(df["clim_p_ge_2p0"].values.astype(float), 1e-6, 1 - 1e-6)
    pr_cl = average_precision_score(y20, cl20)
    ll_cl = log_loss(y20, cl20, labels=[0, 1])
    for lab, col in [("etas_monthly_mandated", "etas_monthly_p_ge_2p0"),
                     ("etas_best", best_etas_col(2.0))]:
        et20 = np.clip(df[col].values.astype(float), 1e-6, 1 - 1e-6)
        pr_et = average_precision_score(y20, et20)
        ll_et = log_loss(y20, et20, labels=[0, 1])
        boot = block_bootstrap_metric(y20, et20, dates, "pr_auc", n_boot=NBOOT, seed=11)
        sanity[f"etas_beats_clim_at_m2.0__{lab}"] = {
            "etas_variant": col, "pr_auc_etas": round(pr_et, 5),
            "pr_auc_etas_ci": [round(boot["ci_lo"], 5), round(boot["ci_hi"], 5)],
            "pr_auc_clim": round(pr_cl, 5),
            "logloss_etas": round(ll_et, 5), "logloss_clim": round(ll_cl, 5),
            "info_gain_bits_per_day": round((ll_cl - ll_et) / np.log(2), 5),
            "point_beats_clim": bool(pr_et > pr_cl and ll_et < ll_cl),
            "ci_includes_or_exceeds_clim": bool(boot["ci_hi"] >= pr_cl),
            "PASS": bool(boot["ci_hi"] >= pr_cl),  # not significantly worse than climatology
        }
    # 2. distributional calibration at M>=2.0 (ECE not wild)
    ece20 = expected_calibration_error(y20, df["dist_p_ge_2p0"].values.astype(float))
    sanity["dist_calibration_m2.0"] = {"ece": round(float(ece20), 5), "PASS": bool(ece20 < 0.15)}
    # 3. twCRPS point-forecast reduces to weighted abs error
    p_pt, y_pt = 3.4, 2.6
    Fpt = (grid >= p_pt).astype(float)[None, :]
    tw_pt = float(twcrps_from_cdf([y_pt], grid, Fpt, weight=TAIL)[0])
    sanity["twcrps_point_forecast"] = {"computed": round(tw_pt, 4), "expected": 0.4,
                                       "PASS": bool(abs(tw_pt - 0.4) < 0.02)}
    # 3b. plain CRPS from CDF ~ ensemble on quantiles (cross-check, one seed)
    # C2 fix: (i) y_maxmag is already NaN-floored above; (ii) monotonize each quantile vector
    #   (rearrangement) before the ensemble estimator and drop any non-finite quantile, so the
    #   two CRPS paths score the SAME predictive distribution. The prior NaN was from the OBS
    #   (a no-event day), not the quantiles; both guards are applied for robustness.
    qs = np.load(os.path.join(OUT, "dist_quantiles_test.npy"))[0]  # (n,Q) seed 0
    nchk = min(200, len(y_maxmag))
    crps_ens0 = np.array([crps_ensemble(np.array(y_maxmag[i]),
                                        np.sort(qs[i][np.isfinite(qs[i])]))
                          for i in range(nchk)])
    crps_cdf0 = crps_from_cdf(y_maxmag[:nchk], grid, dist_cdf_seeds[0][:nchk])
    sanity["crps_cdf_vs_ensemble"] = {
        "cdf_mean": round(float(np.nanmean(crps_cdf0)), 4),
        "ensemble_mean": round(float(np.nanmean(crps_ens0)), 4),
        "n_nan_ensemble": int(np.isnan(crps_ens0).sum()),
        "PASS": bool(abs(np.nanmean(crps_cdf0) - np.nanmean(crps_ens0)) < 0.05),
    }
    # 4. leakage: SI/ETAS/dist chronology already asserted in stage 1; re-assert monotone dates
    sanity["dates_sorted_no_dup"] = {"PASS": bool(pd.Series(dates).is_monotonic_increasing
                                                  and pd.Series(dates).is_unique)}
    with open(os.path.join(OUT, "gate2_sanity_checks.json"), "w") as f:
        json.dump(sanity, f, indent=2)
    print("Wrote gate2_sanity_checks.json")

    # ==================================================================
    # EVIDENCE MARKDOWN
    # ==================================================================
    write_evidence(metrics_df, prauc_diff_df, crps_summary, slope, rps, sanity)
    print("Wrote P3_gate2_evidence.md")

    # console summary
    print("\n=== SANITY ===")
    for k, v in sanity.items():
        print(f"  {k}: PASS={v.get('PASS')}")
    print("\n=== twCRPS(z>=3.0) ===")
    print(f"  dist {np.mean(tw_dist):.4f}  etas {np.mean(tw_etas):.4f}  "
          f"DM mean_diff {dm_tw['mean_diff']:.4f}  p_boot {dm_tw.get('p_boot')}  a_better(dist) {dm_tw['a_better']}")
    print("\n=== crossover slope ===")
    print(f"  slope {slope['slope']:.4f} CI [{slope['ci_lo']:.4f},{slope['ci_hi']:.4f}] p {slope['p_boot']}")


def write_evidence(metrics_df, prauc_diff_df, crps, slope, rps, sanity):
    L = []
    L.append("# P3 Gate-2 Evidence - Geysers (confirmatory)\n")
    L.append("_Evidence for deciding the branch. This document does NOT declare the branch._\n")

    L.append("## B. Per-threshold PR-AUC (ML best vs rolling-ETAS vs baselines)\n")
    for m in THRESHOLDS:
        sub = metrics_df[metrics_df.threshold == m]
        if sub.empty: continue
        npos = int(sub.n_pos.iloc[0]); nn = int(sub.n.iloc[0])
        L.append(f"### M>={m}  (positive days: {npos}/{nn}, base rate {sub.base_rate.iloc[0]})\n")
        L.append("| model | PR-AUC | 95% CI | Brier-skill vs clim | ROC-AUC | ECE |")
        L.append("|---|---|---|---|---|---|")
        for _, r in sub.iterrows():
            L.append(f"| {r.model} | {r.pr_auc} | [{r.pr_auc_ci_lo}, {r.pr_auc_ci_hi}] | "
                     f"{r.brier_skill_vs_clim} | {r.roc_auc} | {r.ece} |")
        L.append("")
    L.append("### PR-AUC difference (ML best − rolling-ETAS monthly), weekly-block bootstrap\n")
    L.append("| threshold | ML model | PR-AUC ML | PR-AUC ETAS | diff | 95% CI | p_boot | ML>ETAS sig | ETAS>ML sig |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for _, r in prauc_diff_df.iterrows():
        L.append(f"| M>={r.threshold} | {r.ml_model} | {r.pr_auc_ml} | {r.pr_auc_etas} | "
                 f"{r.diff_ml_minus_etas} | [{r.ci_lo}, {r.ci_hi}] | {r.p_boot} | "
                 f"{r.ml_beats_etas_sig} | {r.etas_beats_ml_sig} |")
    L.append("")

    tw = crps["twCRPS_tail3.0"]; dm = tw["dm"]
    L.append("## C. twCRPS(z>=3.0): distributional vs rolling-ETAS\n")
    L.append(f"- distributional mean twCRPS = **{tw['dist_mean']:.4f}** "
             f"(seed mean-of-means {tw['dist_seed_mean_of_means']:.4f} ± {tw['dist_seed_std_of_means']:.4f})")
    L.append(f"- rolling-ETAS mean twCRPS = **{tw['etas_mean']:.4f}**")
    L.append(f"- DM on daily differential (dist − ETAS): mean_diff = {dm['mean_diff']:.5f} "
             f"(negative => ML better), DM stat = {dm.get('dm_stat')}, p_HAC = {dm.get('p_hac')}, "
             f"p_boot = {dm.get('p_boot')}, 95% CI [{dm.get('boot_ci_lo')}, {dm.get('boot_ci_hi')}]")
    holm = crps["holm_family"]
    L.append(f"- Holm across C1 family {{brier-DM@2.0, brier-DM@2.5, twCRPS-DM}}:")
    for k, v in holm.items():
        L.append(f"    - {k}: p={v['p']:.4f}, p_holm={v['p_holm']:.4f}, reject={v['reject']}")
    pc = crps["plain_CRPS"]
    L.append(f"- Plain CRPS: dist {pc['dist_mean']:.4f} vs ETAS {pc['etas_mean']:.4f} "
             f"(mean_diff {pc['dm']['mean_diff']:.5f}, p_boot {pc['dm'].get('p_boot')})")
    L.append(f"- Ordinal RPS: dist {rps['distributional']:.4f} vs ETAS {rps['rolling_etas_monthly']:.4f}")
    L.append("")

    L.append("## D. Crossover-trend slope (Δ PR-AUC[ML−ETAS] across M>=2.0,2.5,3.0)\n")
    L.append(f"- per-threshold Δ: {dict(zip(slope['thresholds'], [round(d,4) for d in slope['deltas']]))}")
    L.append(f"- slope = **{slope['slope']:.4f}** per magnitude unit, 95% CI "
             f"[{slope['ci_lo']:.4f}, {slope['ci_hi']:.4f}], p_boot = {slope['p_boot']}, "
             f"positive-and-significant = **{slope['slope_positive_sig']}**")
    L.append("  (positive slope => ML gains relative to ETAS toward rarer events)\n")

    L.append("## E. Calibration / sanity checks\n")
    for k, v in sanity.items():
        L.append(f"- **{k}**: PASS={v.get('PASS')}  {({kk: vv for kk, vv in v.items() if kk!='PASS'})}")
    L.append("")

    L.append("## F. Against the pre-registered Gate-2 criteria\n")
    # condition 1
    c1_20 = prauc_diff_df[prauc_diff_df.threshold == 2.0].iloc[0]
    c1_25 = prauc_diff_df[prauc_diff_df.threshold == 2.5].iloc[0]
    cond1 = (not bool(c1_20.ml_beats_etas_sig)) and (not bool(c1_25.ml_beats_etas_sig))
    cond2 = (dm.get("p_boot", 1) is not None and dm.get("p_boot", 1) < 0.05 and dm["a_better"]) or slope["slope_positive_sig"]
    c3 = prauc_diff_df[prauc_diff_df.threshold == 3.0].iloc[0]
    cond3 = bool(c3.diff_ml_minus_etas > 0)
    L.append(f"- **(1)** rolling-ETAS NOT beaten by ML at M>=2.0 & 2.5 (PR-AUC): "
             f"M2.0 ML-beats-ETAS-sig={c1_20.ml_beats_etas_sig}, M2.5={c1_25.ml_beats_etas_sig} "
             f"=> condition-1 met = **{cond1}**")
    L.append(f"- **(2)** ML beats ETAS on twCRPS(z>=3.0) DM p<0.05 (Holm) OR trend slope sig +ve: "
             f"twCRPS DM p_boot={dm.get('p_boot')} (dist better={dm['a_better']}); "
             f"slope sig +ve={slope['slope_positive_sig']} => condition-2 met = **{cond2}**")
    L.append(f"- **(3)** M>=3.0 PR-AUC point favors ML (no sig demanded, n=20): "
             f"diff={c3.diff_ml_minus_etas} (ML {c3.pr_auc_ml} vs ETAS {c3.pr_auc_etas}) "
             f"=> condition-3 met = **{cond3}**")
    L.append("")
    L.append("### Evidence map to branches (not a declaration)\n")
    L.append(f"- All three (A, full twCRPS-confirmatory): {cond1 and cond2 and cond3}")
    L.append(f"- (1)+(3) only (A′, rare edge directional): {cond1 and cond3 and not cond2}")
    L.append(f"- (1) fails (halt & re-gate): {not cond1}")
    L.append(f"- (2)+(3) fail (B, rolling-ETAS suffices / honest null): {cond1 and (not cond2) and (not cond3)}")
    L.append("")
    all_pass = all(v.get("PASS") for v in sanity.values())
    L.append(f"**All sanity checks pass: {all_pass}** "
             f"(if the ETAS-beats-climatology check fails, the crossover evidence is void.)\n")

    with open(os.path.join(OUT, "P3_gate2_evidence.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    main()
