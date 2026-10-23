# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 22:47:35 2026

@author: Ali Mehrabifard

Southern California: the same model suite as The Geysers, run and scored in one script,
with and without the 2019 Ridgecrest sequence. m0 = 2.0; Ridgecrest starts 2019-07-04.
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json
import time

import numpy as np
import pandas as pd
import catboost as cb
from sklearn.metrics import (average_precision_score, roc_auc_score,
                             brier_score_loss, log_loss)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.daily_features import load_socal_catalog
from src.models.rolling_etas import RollingETAS, aki_utsu_b
from src.models.seismogenic_index import SeismogenicIndex
from src.models.etas_model import ETASModel
from src.train.gate2_stats import (block_bootstrap_metric, diebold_mariano,
                                    week_ids, brier_skill_score,
                                    twcrps_from_cdf, crps_from_cdf)
from src.train.hazard_metrics import expected_calibration_error

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "hazard_daily", "socal_ml")
os.makedirs(OUT, exist_ok=True)

M0 = 2.0
ALPHA_MODE = 0.4                              # VAL-selected base-10 productivity (socal_alpha_sweep)
THRESHOLDS = (3.0, 3.5, 4.0)                  # 3.0 & 3.5 = common/scored tiers; 4.0 report-only
COMMON = (3.0, 3.5)
THR_COL = {3.0: "y_ge_3p0", 3.5: "y_ge_3p5", 4.0: "y_ge_4p0"}
RIDGECREST = np.datetime64("2019-07-04T00:00:00")
HORIZON = 24.0
GRID = np.arange(1.0, 7.6001, 0.02)          # magnitude grid for CDF/CRPS (daily_max in [1.48, 7.2])
TAIL = 3.5                                    # twCRPS tail weight (common rare tier)
NBOOT = 2000
QLEVELS = np.unique(np.concatenate([
    np.round(np.arange(0.02, 0.90, 0.02), 4),
    [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999],
]))

META = ["date", "forecast_instant", "label_end", "split", "window_start_time",
        "window_end_time", "max_feat_event_time", "label_min_event_time",
        "window_dur_days", "n_window"]
LABELS = ["daily_max_mag", "y_ge_3p0", "y_ge_3p5", "y_ge_4p0", "y_ge_4p5"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tag(m):
    return str(m).replace(".", "p")


def clamp(p):
    return np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)


def cdf_from_quantiles(qvals, taus, grid):
    n = qvals.shape[0]; K = grid.size
    out = np.empty((n, K))
    lo = grid[0] - 1.0; hi = grid[-1] + 1.0
    tau_ext = np.concatenate([[0.0], taus, [1.0]])
    for i in range(n):
        q = np.sort(qvals[i])
        q_ext = np.concatenate([[lo], q, [hi]])
        q_ext, idx = np.unique(q_ext, return_index=True)
        out[i] = np.clip(np.interp(grid, q_ext, tau_ext[idx]), 0.0, 1.0)
    return out


def prob_ge_from_cdf(cdf, grid, m):
    j = np.searchsorted(grid, m); j = min(max(j, 1), grid.size - 1)
    x0, x1 = grid[j - 1], grid[j]
    f0, f1 = cdf[:, j - 1], cdf[:, j]
    w = (m - x0) / (x1 - x0)
    return 1.0 - (f0 + w * (f1 - f0))


# ===========================================================================
def main():
    log("Loading SoCal daily features + catalog")
    df = pd.read_parquet(os.path.join(ROOT, "results", "cache", "daily_features_SoCal.parquet"))
    df = df[df.split != "purged"].reset_index(drop=True)
    df["forecast_instant"] = pd.to_datetime(df["forecast_instant"]).dt.tz_localize(None)
    cat = load_socal_catalog(os.path.join(ROOT, "Data", "SoCal", "SCEDC_ComCat_2008_2019.csv"))
    cat["datetime"] = pd.to_datetime(cat["datetime"]).dt.tz_localize(None)

    features = [c for c in df.columns if c not in META + LABELS]
    log(f"{len(df)} daily rows, {len(features)} features; splits {df.split.value_counts().to_dict()}")

    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    assert tr.forecast_instant.max() <= va.forecast_instant.min(), "train/val overlap!"
    assert va.forecast_instant.max() <= te.forecast_instant.min(), "val/test overlap!"
    log(f"Split order OK: train<= {tr.forecast_instant.max().date()} < val <= "
        f"{va.forecast_instant.max().date()} < test [{te.forecast_instant.min().date()}..{te.forecast_instant.max().date()}]")
    for m in THRESHOLDS:
        log(f"  M>={m}: train pos {int(tr[THR_COL[m]].sum())}, val {int(va[THR_COL[m]].sum())}, test {int(te[THR_COL[m]].sum())}")

    base = te[["date", "forecast_instant", "label_end"] + LABELS].copy()
    base_va = va[["date", "forecast_instant", "label_end"] + LABELS].copy()

    # ==================================================================
    # 1. ROLLING-ETAS (monthly + quarterly + expanding), VAL-selected alpha
    # ==================================================================
    for cad in ("monthly", "quarterly"):
        log(f"Rolling-ETAS ({cad}, alpha={ALPHA_MODE}) - fitting refits")
        t0 = time.time()
        r = RollingETAS(m0=M0, cadence=cad, lookback_days=30.0, n_fit_max=2000,
                        maxiter=250, alpha_mode=float(ALPHA_MODE))
        r.fit_rolling(cat, te.forecast_instant)
        log(f"  {len(r.refits_)} refits in {time.time()-t0:.1f}s")
        fc = r.forecast_days(te.forecast_instant, cat, THRESHOLDS, HORIZON)
        for m in THRESHOLDS:
            base[f"etas_{cad}_p_ge_{tag(m)}"] = fc[f"etas_p_ge_{tag(m)}"].values
        base[f"etas_{cad}_lambda_m0"] = fc["etas_lambda_m0"].values
        base[f"etas_{cad}_b"] = fc["etas_b"].values
        cdf = RollingETAS.daily_cdf(base[f"etas_{cad}_lambda_m0"].values,
                                    base[f"etas_{cad}_b"].values, M0, GRID)
        np.save(os.path.join(OUT, f"etas_{cad}_cdf_test.npy"), cdf)
        log(f"  {cad} b range [{base[f'etas_{cad}_b'].min():.3f},{base[f'etas_{cad}_b'].max():.3f}] "
            f"lambda_m0 mean {base[f'etas_{cad}_lambda_m0'].mean():.2f}")

    log("Rolling-ETAS (single expanding fit @ test start)")
    test_start0 = pd.to_datetime(te.forecast_instant.min())
    hist0 = cat[cat.datetime < test_start0]
    mx = ETASModel(m0=M0)
    mx.fit(hist0, m0=M0, lookback_days=30.0, n_fit_max=5000, maxiter=250, fix_alpha=float(ALPHA_MODE))
    b_exp = aki_utsu_b(hist0["mag"].values, M0)
    mx.b = b_exp if np.isfinite(b_exp) else mx.b
    fce = mx.forecast_batch(pd.to_datetime(te.forecast_instant).dt.tz_localize(None),
                            THRESHOLDS, cat, HORIZON, lookback_days=30.0)
    for m in THRESHOLDS:
        base[f"etas_expanding_p_ge_{tag(m)}"] = fce[f"etas_p_ge_{tag(m)}"].values
    base["etas_expanding_lambda_m0"] = fce["etas_rate_24h"].values
    base["etas_expanding_b"] = mx.b
    cdf_e = RollingETAS.daily_cdf(base["etas_expanding_lambda_m0"].values,
                                  np.full(len(base), mx.b), M0, GRID)
    np.save(os.path.join(OUT, "etas_expanding_cdf_test.npy"), cdf_e)

    # ==================================================================
    # 2. BASELINES
    # ==================================================================
    log("Baselines: climatology, rolling-90d prevalence, Poisson-GR, SI, clim-CDF")
    for m in THRESHOLDS:
        rate = float(tr[THR_COL[m]].mean())
        base[f"clim_p_ge_{tag(m)}"] = rate
        base_va[f"clim_p_ge_{tag(m)}"] = rate

    full = df.sort_values("forecast_instant").reset_index(drop=True)
    for m in THRESHOLDS:
        y = full[THR_COL[m]].values.astype(float)
        prev = np.full(len(full), np.nan)
        train_rate = float(tr[THR_COL[m]].mean())
        for i in range(len(full)):
            lo = max(0, i - 90)
            if i - lo >= 10:
                prev[i] = y[lo:i].mean()
            else:
                prev[i] = y[:i].mean() if i > 0 else train_rate
        full[f"roll90_p_ge_{tag(m)}"] = prev
    roll_map = full.set_index("forecast_instant")
    for m in THRESHOLDS:
        col = f"roll90_p_ge_{tag(m)}"
        base[col] = roll_map.loc[base.forecast_instant, col].values
        base_va[col] = roll_map.loc[base_va.forecast_instant, col].values

    cat_t = cat["datetime"].values; cat_m = cat["mag"].values
    for split_name, bframe in (("test", base), ("val", base_va)):
        insts = pd.to_datetime(bframe.forecast_instant).dt.tz_localize(None)
        lam_day = np.empty(len(insts)); bval = np.empty(len(insts))
        for i, inst in enumerate(insts):
            t0 = np.datetime64(inst) - np.timedelta64(30, "D")
            mask = (cat_t < np.datetime64(inst)) & (cat_t >= t0) & (cat_m >= M0)
            n = int(mask.sum())
            lam_day[i] = n / 30.0
            bval[i] = aki_utsu_b(cat_m[mask], M0) if n >= 30 else np.nan
        bval = pd.Series(bval).ffill().bfill().values
        for m in THRESHOLDS:
            lam_m = lam_day * np.power(10.0, -bval * (m - M0))
            bframe[f"poisgr_p_ge_{tag(m)}"] = 1.0 - np.exp(-np.maximum(lam_m, 0.0))

    test_start = pd.to_datetime(te.forecast_instant.min())
    si = SeismogenicIndex(m_ref=M0)
    si.fit(cat[cat.datetime < test_start], t_end=test_start)
    log(f"  SI: b={si.b:.3f} daily_rate_m0={si.daily_rate(M0):.2f}")
    for m in THRESHOLDS:
        base[f"si_p_ge_{tag(m)}"] = si.probability_ge(m, HORIZON)

    # climatological daily-max CDF: empirical train distribution, broadcast to all test days
    train_maxmag = tr["daily_max_mag"].values.astype(float)
    clim_cdf_row = np.array([(train_maxmag <= g).mean() for g in GRID])
    clim_cdf = np.tile(clim_cdf_row, (len(te), 1))
    np.save(os.path.join(OUT, "clim_cdf_test.npy"), clim_cdf)

    # ==================================================================
    # 3. CATBOOST binary heads (common tiers) + directional 4.0
    # ==================================================================
    Xtr, Xva, Xte = tr[features], va[features], te[features]
    cb_params = dict(depth=6, learning_rate=0.05, l2_leaf_reg=3.0,
                     loss_function="Logloss", eval_metric="Logloss", verbose=0)

    def train_binary(col, seeds, iterations=None, early_stop=True):
        ytr, yva = tr[col].astype(int), va[col].astype(int)
        preds_te, preds_va, best_iters = [], [], []
        for s in seeds:
            p = dict(cb_params, random_seed=s, iterations=(iterations if iterations else 2000))
            model = cb.CatBoostClassifier(**p)
            if early_stop:
                model.fit(Xtr, ytr, eval_set=(Xva, yva), early_stopping_rounds=100, use_best_model=True)
                best_iters.append(model.get_best_iteration())
            else:
                model.fit(Xtr, ytr)
            preds_te.append(model.predict_proba(Xte)[:, 1])
            preds_va.append(model.predict_proba(Xva)[:, 1])
        return np.array(preds_te), np.array(preds_va), best_iters

    seeds10 = list(range(10)); seeds3 = list(range(3))
    cb_meta = {}
    for m in COMMON:
        log(f"CatBoost binary M>={m} (10 seeds, early stop on val)")
        pte, pva, bi = train_binary(THR_COL[m], seeds10, early_stop=True)
        t = tag(m)
        for s, row in zip(seeds10, pte):
            base[f"cb_m{t}_seed{s}"] = row
        base[f"cb_m{t}_mean"] = pte.mean(0)
        base_va[f"cb_m{t}_mean"] = pva.mean(0)
        cb_meta[f"m{t}"] = {"best_iters": bi, "mean_best_iter": int(np.mean(bi))}
        log(f"  best iters {bi} -> mean {np.mean(bi):.0f}")

    frozen_iters = cb_meta["m3p5"]["mean_best_iter"]
    log(f"CatBoost binary M>=4.0 directional (3 seeds, FROZEN HP, iters={frozen_iters})")
    pte4, _, _ = train_binary(THR_COL[4.0], seeds3, iterations=frozen_iters, early_stop=False)
    for s, row in zip(seeds3, pte4):
        base[f"cb_m4p0_seed{s}"] = row
    base["cb_m4p0_mean"] = pte4.mean(0)
    cb_meta["m4p0"] = {"frozen_iters": int(frozen_iters), "n_seeds": 3, "hp_inherited_from": "m3p5"}

    # ==================================================================
    # 4. DISTRIBUTIONAL MultiQuantile -> daily-max CDF
    # ==================================================================
    log(f"CatBoost MultiQuantile distributional (10 seeds, {len(QLEVELS)} quantiles)")
    ytr_r = tr["daily_max_mag"].astype(float); yva_r = va["daily_max_mag"].astype(float)
    alpha_str = ",".join(str(round(float(q), 4)) for q in QLEVELS)
    q_te_seeds, dist_best = [], []
    for s in seeds10:
        model = cb.CatBoostRegressor(
            loss_function=f"MultiQuantile:alpha={alpha_str}",
            iterations=2000, depth=6, learning_rate=0.05, l2_leaf_reg=3.0,
            random_seed=s, verbose=0)
        model.fit(Xtr, ytr_r, eval_set=(Xva, yva_r), early_stopping_rounds=100, use_best_model=True)
        dist_best.append(model.get_best_iteration())
        q_te_seeds.append(model.predict(Xte))
    q_te_seeds = np.array(q_te_seeds)
    log(f"  best iters {dist_best}")

    np.save(os.path.join(OUT, "dist_quantiles_test.npy"), q_te_seeds)
    np.save(os.path.join(OUT, "grid.npy"), GRID)
    q_te_mean = q_te_seeds.mean(0)
    cdf_mean = cdf_from_quantiles(q_te_mean, QLEVELS, GRID)
    np.save(os.path.join(OUT, "dist_cdf_test_seedmean.npy"), cdf_mean)
    for m in THRESHOLDS:
        base[f"dist_p_ge_{tag(m)}"] = prob_ge_from_cdf(cdf_mean, GRID, m)
    cdf_seeds = np.array([cdf_from_quantiles(q_te_seeds[s], QLEVELS, GRID) for s in range(len(seeds10))])
    cb_meta["dist"] = {"best_iters": dist_best, "n_seeds": 10, "n_quantiles": int(len(QLEVELS))}

    base.to_parquet(os.path.join(OUT, "socal_predictions_test.parquet"), index=False)
    base_va.to_parquet(os.path.join(OUT, "socal_predictions_val.parquet"), index=False)
    with open(os.path.join(OUT, "catboost_meta.json"), "w") as f:
        json.dump(cb_meta, f, indent=2)
    log(f"Saved predictions ({base.shape}) to {OUT}")

    # ==================================================================
    # 5. EVALUATION - ML vs stronger (roll90) climatology, +/-Ridgecrest
    # ==================================================================
    def ml_best_col(m):
        return f"cb_m{tag(m)}_mean" if m in COMMON else f"dist_p_ge_{tag(m)}"

    ETAS_VARIANTS = ["etas_monthly", "etas_quarterly", "etas_expanding"]

    def best_etas_col(m, sub):
        y = sub[THR_COL[m]].values.astype(int)
        best, best_ap = None, -1
        for v in ETAS_VARIANTS:
            c = f"{v}_p_ge_{tag(m)}"
            if c in sub and 0 < y.sum() < len(y):
                ap = average_precision_score(y, sub[c].values)
                if ap > best_ap:
                    best_ap, best = ap, c
        return best

    MODELS = {
        "climatology_static": "clim_p_ge_{t}",
        "climatology_roll90": "roll90_p_ge_{t}",
        "poisson_gr": "poisgr_p_ge_{t}",
        "seismogenic_index": "si_p_ge_{t}",
        "rolling_etas_monthly": "etas_monthly_p_ge_{t}",
        "rolling_etas_quarterly": "etas_quarterly_p_ge_{t}",
        "etas_expanding": "etas_expanding_p_ge_{t}",
        "distributional": "dist_p_ge_{t}",
    }

    def eval_frame(sub, label):
        dates = sub["forecast_instant"].values
        rows = []
        for m in THRESHOLDS:
            y = sub[THR_COL[m]].values.astype(int)
            npos = int(y.sum()); n = len(y)
            ref = clamp(sub[f"roll90_p_ge_{tag(m)}"].values)     # stronger climatology = reference
            cols = dict(MODELS)
            if m in COMMON:
                cols[f"catboost_binary_m{tag(m)}"] = "cb_m{t}_mean"
            for name, tmpl in cols.items():
                col = tmpl.format(t=tag(m))
                if col not in sub:
                    continue
                p = clamp(sub[col].values.astype(float))
                pr = average_precision_score(y, p) if 0 < npos < n else np.nan
                roc = roc_auc_score(y, p) if 0 < npos < n else np.nan
                boot = block_bootstrap_metric(y, p, dates, "pr_auc", n_boot=NBOOT, seed=1) if 0 < npos < n else {"ci_lo": np.nan, "ci_hi": np.nan}
                rows.append(dict(
                    subset=label, threshold=m, model=name, n=n, n_pos=npos,
                    base_rate=round(y.mean(), 5), pr_auc=round(pr, 5),
                    pr_auc_ci_lo=round(boot["ci_lo"], 5), pr_auc_ci_hi=round(boot["ci_hi"], 5),
                    roc_auc=round(roc, 5), brier=round(brier_score_loss(y, p), 6),
                    brier_skill_vs_roll90=round(brier_skill_score(y, p, ref), 5),
                    log_loss=round(log_loss(y, p, labels=[0, 1]), 6),
                    ece=round(expected_calibration_error(y, p), 5)))
        return pd.DataFrame(rows)

    def head_to_head(sub, label):
        """ML best vs roll90 climatology AND vs best-ETAS at common tiers: DM + PR-AUC diff."""
        dates = sub["forecast_instant"].values
        out = []
        for m in COMMON:
            y = sub[THR_COL[m]].values.astype(int)
            if not (0 < y.sum() < len(y)):
                continue
            pml = clamp(sub[ml_best_col(m)].values.astype(float))
            pcl = clamp(sub[f"roll90_p_ge_{tag(m)}"].values.astype(float))
            pet = clamp(sub[best_etas_col(m, sub)].values.astype(float))
            # DM on daily log-loss (neg mean_diff => ML better) and Brier
            ll_ml = -(y * np.log(pml) + (1 - y) * np.log(1 - pml))
            ll_cl = -(y * np.log(pcl) + (1 - y) * np.log(1 - pcl))
            ll_et = -(y * np.log(pet) + (1 - y) * np.log(1 - pet))
            br_ml = (pml - y) ** 2; br_cl = (pcl - y) ** 2; br_et = (pet - y) ** 2
            # weekly-block bootstrap of PR-AUC diff ML - clim
            weeks = week_ids(dates); uniq = np.unique(weeks)
            groups = {w: np.where(weeks == w)[0] for w in uniq}
            rng = np.random.default_rng(7)
            bd = np.empty(NBOOT)
            for i in range(NBOOT):
                picks = rng.choice(uniq, size=uniq.size, replace=True)
                idx = np.concatenate([groups[w] for w in picks])
                yi = y[idx]
                if yi.sum() == 0 or yi.sum() == yi.size:
                    bd[i] = np.nan; continue
                bd[i] = average_precision_score(yi, pml[idx]) - average_precision_score(yi, pcl[idx])
            bd = bd[np.isfinite(bd)]
            lo, hi = np.percentile(bd, [2.5, 97.5])
            out.append(dict(
                subset=label, threshold=m, ml_model=ml_best_col(m),
                pr_auc_ml=round(average_precision_score(y, pml), 5),
                pr_auc_clim=round(average_precision_score(y, pcl), 5),
                pr_diff_ml_minus_clim=round(average_precision_score(y, pml) - average_precision_score(y, pcl), 5),
                pr_diff_ci=[round(lo, 5), round(hi, 5)], ml_beats_clim_prauc_sig=bool(lo > 0),
                ll_ml=round(float(ll_ml.mean()), 5), ll_clim=round(float(ll_cl.mean()), 5),
                dm_ll_ml_vs_clim=diebold_mariano(ll_ml, ll_cl, dates=dates, n_boot=NBOOT, seed=2),
                dm_brier_ml_vs_clim=diebold_mariano(br_ml, br_cl, dates=dates, n_boot=NBOOT, seed=3),
                etas_model=best_etas_col(m, sub),
                pr_auc_etas=round(average_precision_score(y, pet), 5),
                dm_ll_ml_vs_etas=diebold_mariano(ll_ml, ll_et, dates=dates, n_boot=NBOOT, seed=4)))
        return out

    def twcrps_block(sub, label):
        idx = sub.index.values
        ymax = sub["daily_max_mag"].values.astype(float)
        dcdf = cdf_mean[idx]
        # best-ETAS CDF variant by twCRPS
        etas_cdfs = {"monthly": np.load(os.path.join(OUT, "etas_monthly_cdf_test.npy"))[idx],
                     "quarterly": np.load(os.path.join(OUT, "etas_quarterly_cdf_test.npy"))[idx],
                     "expanding": np.load(os.path.join(OUT, "etas_expanding_cdf_test.npy"))[idx]}
        tw_by = {k: twcrps_from_cdf(ymax, GRID, c, weight=TAIL).mean() for k, c in etas_cdfs.items()}
        best_v = min(tw_by, key=tw_by.get)
        ccdf = clim_cdf[idx]
        tw_dist = twcrps_from_cdf(ymax, GRID, dcdf, weight=TAIL)
        tw_etas = twcrps_from_cdf(ymax, GRID, etas_cdfs[best_v], weight=TAIL)
        tw_clim = twcrps_from_cdf(ymax, GRID, ccdf, weight=TAIL)
        dates = sub["forecast_instant"].values
        return dict(subset=label, tail=TAIL, best_etas_variant=best_v,
                    twcrps_dist=round(float(tw_dist.mean()), 5),
                    twcrps_etas=round(float(tw_etas.mean()), 5),
                    twcrps_clim=round(float(tw_clim.mean()), 5),
                    dm_dist_vs_clim=diebold_mariano(tw_dist, tw_clim, dates=dates, n_boot=NBOOT, seed=5),
                    dm_dist_vs_etas=diebold_mariano(tw_dist, tw_etas, dates=dates, n_boot=NBOOT, seed=6),
                    crps_dist=round(float(crps_from_cdf(ymax, GRID, dcdf).mean()), 5),
                    crps_clim=round(float(crps_from_cdf(ymax, GRID, ccdf).mean()), 5))

    mask_no = base.forecast_instant.values.astype("datetime64[ns]") < RIDGECREST
    base_no = base[mask_no].reset_index(drop=True)
    base_all = base.reset_index(drop=True)
    # index-preserving subsets for CDF slicing
    base_no_idx = base[mask_no]
    base_all_idx = base

    metrics = pd.concat([eval_frame(base_no, "without_RC"),
                         eval_frame(base_all, "with_RC")], ignore_index=True)
    metrics.to_csv(os.path.join(OUT, "socal_metrics_by_model.csv"), index=False)
    log("Wrote socal_metrics_by_model.csv")

    h2h = head_to_head(base_no, "without_RC") + head_to_head(base_all, "with_RC")
    tw = [twcrps_block(base_no_idx, "without_RC"), twcrps_block(base_all_idx, "with_RC")]

    def _clean(o):
        if isinstance(o, dict): return {str(k): _clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [_clean(v) for v in o]
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        return o
    summary = {"m0": M0, "alpha_mode": ALPHA_MODE, "thresholds": list(THRESHOLDS),
               "common_tiers": list(COMMON), "ridgecrest": str(RIDGECREST),
               "head_to_head": h2h, "twcrps": tw}
    with open(os.path.join(OUT, "socal_gate2_summary.json"), "w") as f:
        json.dump(_clean(summary), f, indent=2)
    log("Wrote socal_gate2_summary.json")

    # ---- console verdict ----
    print("\n" + "=" * 78)
    print("SoCal ML vs stronger (roll90) climatology - is the Geysers edge universal?")
    print("=" * 78)
    for rec in h2h:
        d_ll = rec["dm_ll_ml_vs_clim"]; d_br = rec["dm_brier_ml_vs_clim"]
        print(f"\n[{rec['subset']}] M>={rec['threshold']}  ML={rec['ml_model']}")
        print(f"  PR-AUC  ML {rec['pr_auc_ml']:.3f} vs clim {rec['pr_auc_clim']:.3f}  "
              f"diff {rec['pr_diff_ml_minus_clim']:+.3f} CI {rec['pr_diff_ci']}  sig={rec['ml_beats_clim_prauc_sig']}")
        print(f"  log-loss ML {rec['ll_ml']:.4f} vs clim {rec['ll_clim']:.4f}  "
              f"DM mean_diff {d_ll['mean_diff']:+.4f} p_boot {d_ll.get('p_boot')} ML-better={d_ll['a_better']}")
        print(f"  Brier    DM mean_diff {d_br['mean_diff']:+.5f} p_boot {d_br.get('p_boot')} ML-better={d_br['a_better']}")
        print(f"  vs ETAS ({rec['etas_model']}): PR-AUC ML {rec['pr_auc_ml']:.3f} vs ETAS {rec['pr_auc_etas']:.3f}  "
              f"LL DM p_boot {rec['dm_ll_ml_vs_etas'].get('p_boot')} ML-better={rec['dm_ll_ml_vs_etas']['a_better']}")
    print("\n-- twCRPS (distributional daily-max) --")
    for t in tw:
        print(f"  [{t['subset']}] tail>={t['tail']}: dist {t['twcrps_dist']:.4f} | clim {t['twcrps_clim']:.4f} "
              f"| etas({t['best_etas_variant']}) {t['twcrps_etas']:.4f}  "
              f"| DM dist<clim p {t['dm_dist_vs_clim'].get('p_boot')} dist-better={t['dm_dist_vs_clim']['a_better']}")


if __name__ == "__main__":
    main()
