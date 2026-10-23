# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 13:29:12 2026

@author: Ali Mehrabifard

Daily forecasts for The Geysers from every model, saved to results/hazard_daily:
rolling ETAS (monthly and quarterly refits), CatBoost binary (M>=2.0 and 2.5, 10 seeds;
M>=3.0, 3 seeds), CatBoost multi-quantile distributional (10 seeds), and the baselines
(climatology, rolling 90-day rate, Poisson-GR, seismogenic index).
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import json
import time

import numpy as np
import pandas as pd
import catboost as cb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.loader import load_dataset
from src.models.rolling_etas import RollingETAS, aki_utsu_b
from src.models.seismogenic_index import SeismogenicIndex

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "hazard_daily")
os.makedirs(OUT, exist_ok=True)

M0 = 0.5
THRESHOLDS = (2.0, 2.5, 3.0, 3.5)
THR_COL = {2.0: "y_ge_2p0", 2.5: "y_ge_2p5", 3.0: "y_ge_3p0", 3.5: "y_ge_3p5"}
HORIZON = 24.0
GRID = np.arange(0.0, 5.6001, 0.02)          # magnitude grid for CDF/CRPS
QLEVELS = np.unique(np.concatenate([
    np.round(np.arange(0.02, 0.90, 0.02), 4),
    [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99, 0.995, 0.999],
]))

META = ["date", "forecast_instant", "label_end", "split", "window_start_time",
        "window_end_time", "max_feat_event_time", "label_min_event_time",
        "window_dur_days", "n_window"]
LABELS = ["daily_max_mag", "y_ge_2p0", "y_ge_2p5", "y_ge_3p0", "y_ge_3p5"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
def cdf_from_quantiles(qvals: np.ndarray, taus: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Piecewise-linear predictive CDF F(grid) from predicted quantiles.

    qvals: (n, Q) quantile predictions; taus: (Q,) levels; returns (n, K)."""
    n = qvals.shape[0]
    K = grid.size
    out = np.empty((n, K))
    lo = grid[0] - 1.0
    hi = grid[-1] + 1.0
    tau_ext = np.concatenate([[0.0], taus, [1.0]])
    for i in range(n):
        q = np.sort(qvals[i])                      # enforce monotone (rearrangement)
        q_ext = np.concatenate([[lo], q, [hi]])
        # collapse ties so np.interp is well-defined
        q_ext, idx = np.unique(q_ext, return_index=True)
        out[i] = np.clip(np.interp(grid, q_ext, tau_ext[idx]), 0.0, 1.0)
    return out


def prob_ge_from_cdf(cdf: np.ndarray, grid: np.ndarray, m: float) -> np.ndarray:
    """P(M >= m) = 1 - F(m) via interpolation on the grid."""
    j = np.searchsorted(grid, m)
    j = min(max(j, 1), grid.size - 1)
    # linear interp of F at m
    x0, x1 = grid[j - 1], grid[j]
    f0, f1 = cdf[:, j - 1], cdf[:, j]
    w = (m - x0) / (x1 - x0)
    Fm = f0 + w * (f1 - f0)
    return 1.0 - Fm


# ---------------------------------------------------------------------------
def main():
    log("Loading daily features + catalog")
    df = pd.read_parquet(os.path.join(ROOT, "results", "cache", "daily_features_Geysers.parquet"))
    df = df[df.split != "purged"].reset_index(drop=True)
    cat = load_dataset("Geysers")
    cat["datetime"] = pd.to_datetime(cat["datetime"]).dt.tz_localize(None)

    features = [c for c in df.columns if c not in META + LABELS]
    log(f"{len(df)} daily rows, {len(features)} features; "
        f"splits {df.split.value_counts().to_dict()}")

    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)

    # ---- leakage assertion: chronological order train<val<test ----
    assert tr.forecast_instant.max() <= va.forecast_instant.min(), "train/val overlap!"
    assert va.forecast_instant.max() <= te.forecast_instant.min(), "val/test overlap!"
    log(f"Split order OK: train<= {tr.forecast_instant.max().date()} < val <= "
        f"{va.forecast_instant.max().date()} < test [{te.forecast_instant.min().date()}..{te.forecast_instant.max().date()}]")

    # base output frame (test) with meta+labels
    base = te[["date", "forecast_instant", "label_end"] + LABELS].copy()
    base_va = va[["date", "forecast_instant", "label_end"] + LABELS].copy()

    # ==================================================================
    # 1. ROLLING-ETAS  (monthly + quarterly)
    # ==================================================================
    etas_params = {}
    for cad in ("monthly", "quarterly"):
        log(f"Rolling-ETAS ({cad}) - fitting refits")
        t0 = time.time()
        r = RollingETAS(m0=M0, cadence=cad, lookback_days=60.0, n_fit_max=3000, maxiter=250)
        # ETAS is deterministic (no val tuning) -> refits only need to cover TEST span
        r.fit_rolling(cat, te.forecast_instant)
        log(f"  {len(r.refits_)} refits in {time.time()-t0:.1f}s")
        for split_name, sdf, bframe in (("test", te, base),):
            fc = r.forecast_days(sdf.forecast_instant, cat, THRESHOLDS, HORIZON)
            for m in THRESHOLDS:
                col = f"etas_{cad}_p_ge_{str(m).replace('.', 'p')}"
                bframe[col] = fc[f"etas_p_ge_{str(m).replace('.', 'p')}"].values
            bframe[f"etas_{cad}_lambda_m0"] = fc["etas_lambda_m0"].values
            bframe[f"etas_{cad}_b"] = fc["etas_b"].values
        # save analytic CDF (test) for CRPS - monthly is primary
        cdf = RollingETAS.daily_cdf(base[f"etas_{cad}_lambda_m0"].values,
                                    base[f"etas_{cad}_b"].values, M0, GRID)
        np.save(os.path.join(OUT, f"etas_{cad}_cdf_test.npy"), cdf)
        etas_params[cad] = {str(k.date()): v for k, v in r.refits_.items()}
        log(f"  {cad} b range [{base[f'etas_{cad}_b'].min():.3f},{base[f'etas_{cad}_b'].max():.3f}] "
            f"lambda_m0 mean {base[f'etas_{cad}_lambda_m0'].mean():.2f}")
    # single expanding fit (fit once before test start; most stable background)
    log("Rolling-ETAS (single expanding fit @ test start) - ETAS best-case reference")
    from src.models.etas_model import ETASModel
    test_start0 = pd.to_datetime(te.forecast_instant.min())
    hist0 = cat[cat.datetime < test_start0]
    mx = ETASModel(m0=M0)
    mx.fit(hist0, m0=M0, lookback_days=60.0, n_fit_max=5000, maxiter=250)
    b_exp = aki_utsu_b(hist0["mag"].values, M0)
    mx.b = b_exp if np.isfinite(b_exp) else mx.b
    fce = mx.forecast_batch(pd.to_datetime(te.forecast_instant).dt.tz_localize(None),
                            THRESHOLDS, cat, HORIZON, lookback_days=60.0)
    for m in THRESHOLDS:
        base[f"etas_expanding_p_ge_{str(m).replace('.', 'p')}"] = fce[f"etas_p_ge_{str(m).replace('.', 'p')}"].values
    base["etas_expanding_lambda_m0"] = fce["etas_rate_24h"].values
    base["etas_expanding_b"] = mx.b
    cdf_e = RollingETAS.daily_cdf(base["etas_expanding_lambda_m0"].values,
                                  np.full(len(base), mx.b), M0, GRID)
    np.save(os.path.join(OUT, "etas_expanding_cdf_test.npy"), cdf_e)
    etas_params["expanding"] = {"params": mx.params_dict(), "b_akiutsu": float(mx.b),
                                "n_fit": int(mx._fit_n_events)}
    with open(os.path.join(OUT, "etas_refit_params.json"), "w") as f:
        json.dump(etas_params, f, indent=2)

    # ==================================================================
    # 2. BASELINES
    # ==================================================================
    log("Baselines: climatology, rolling-90d prevalence, Poisson-GR, SI")
    # climatology = train base rate per threshold
    for m in THRESHOLDS:
        rate = float(tr[THR_COL[m]].mean())
        base[f"clim_p_ge_{str(m).replace('.', 'p')}"] = rate
        base_va[f"clim_p_ge_{str(m).replace('.', 'p')}"] = float(tr[THR_COL[m]].mean())

    # rolling-90-day prevalence (uses only past daily labels)
    full = df.sort_values("forecast_instant").reset_index(drop=True)
    for m in THRESHOLDS:
        y = full[THR_COL[m]].values.astype(float)
        prev = np.full(len(full), np.nan)
        for i in range(len(full)):
            lo = max(0, i - 90)
            if i - lo >= 10:
                prev[i] = y[lo:i].mean()
            else:
                prev[i] = y[:i].mean() if i > 0 else float(tr[THR_COL[m]].mean())
        full[f"roll90_p_ge_{str(m).replace('.', 'p')}"] = prev
    roll_map = full.set_index("forecast_instant")
    for m in THRESHOLDS:
        col = f"roll90_p_ge_{str(m).replace('.', 'p')}"
        base[col] = roll_map.loc[base.forecast_instant, col].values
        base_va[col] = roll_map.loc[base_va.forecast_instant, col].values

    # Poisson-GR with rolling 30-day b + rate (catalog, no Omori)
    cat_t = cat["datetime"].values
    cat_m = cat["mag"].values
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
            bframe[f"poisgr_p_ge_{str(m).replace('.', 'p')}"] = 1.0 - np.exp(-np.maximum(lam_m, 0.0))

    # Seismogenic Index (stationary, fit on events before test start)
    test_start = pd.to_datetime(te.forecast_instant.min())
    si = SeismogenicIndex(m_ref=M0)
    si.fit(cat[cat.datetime < test_start], t_end=test_start)
    log(f"  SI: b={si.b:.3f} daily_rate_m0={si.daily_rate(M0):.2f}")
    for m in THRESHOLDS:
        base[f"si_p_ge_{str(m).replace('.', 'p')}"] = si.probability_ge(m, HORIZON)

    # ==================================================================
    # 3. CATBOOST binary heads
    # ==================================================================
    Xtr, Xva, Xte = tr[features], va[features], te[features]
    cb_params = dict(depth=6, learning_rate=0.05, l2_leaf_reg=3.0,
                     loss_function="Logloss", eval_metric="Logloss", verbose=0)

    def train_binary(col, seeds, iterations=None, early_stop=True):
        ytr, yva = tr[col].astype(int), va[col].astype(int)
        preds_te, preds_va, best_iters = [], [], []
        for s in seeds:
            p = dict(cb_params, random_seed=s,
                     iterations=(iterations if iterations else 2000))
            model = cb.CatBoostClassifier(**p)
            if early_stop:
                model.fit(Xtr, ytr, eval_set=(Xva, yva),
                          early_stopping_rounds=100, use_best_model=True)
                best_iters.append(model.get_best_iteration())
            else:
                model.fit(Xtr, ytr)
            preds_te.append(model.predict_proba(Xte)[:, 1])
            preds_va.append(model.predict_proba(Xva)[:, 1])
        return np.array(preds_te), np.array(preds_va), best_iters

    seeds10 = list(range(10))
    seeds3 = list(range(3))
    cb_meta = {}
    for m in (2.0, 2.5):
        log(f"CatBoost binary M>={m} (10 seeds, early stop on val)")
        pte, pva, bi = train_binary(THR_COL[m], seeds10, early_stop=True)
        tag = str(m).replace(".", "p")
        for s, row in zip(seeds10, pte):
            base[f"cb_m{tag}_seed{s}"] = row
        base[f"cb_m{tag}_mean"] = pte.mean(0)
        base_va[f"cb_m{tag}_mean"] = pva.mean(0)
        cb_meta[f"m{tag}"] = {"best_iters": bi, "mean_best_iter": int(np.mean(bi))}
        log(f"  best iters {bi} -> mean {np.mean(bi):.0f}")

    # M>=3.0 directional: FROZEN HP from M2.5, fixed iters = mean best-iter@2.5
    frozen_iters = cb_meta["m2p5"]["mean_best_iter"]
    log(f"CatBoost binary M>=3.0 directional (3 seeds, FROZEN HP, iters={frozen_iters}, no val tuning)")
    pte3, _, _ = train_binary(THR_COL[3.0], seeds3, iterations=frozen_iters, early_stop=False)
    for s, row in zip(seeds3, pte3):
        base[f"cb_m3p0_seed{s}"] = row
    base["cb_m3p0_mean"] = pte3.mean(0)
    cb_meta["m3p0"] = {"frozen_iters": int(frozen_iters), "n_seeds": 3, "hp_inherited_from": "m2p5"}

    # ==================================================================
    # 4. DISTRIBUTIONAL MultiQuantile (10 seeds) -> daily-max CDF
    # ==================================================================
    log(f"CatBoost MultiQuantile distributional (10 seeds, {len(QLEVELS)} quantiles)")
    ytr_r = tr["daily_max_mag"].astype(float)
    yva_r = va["daily_max_mag"].astype(float)
    alpha_str = ",".join(str(round(float(q), 4)) for q in QLEVELS)
    q_te_seeds, q_va_seeds, dist_best = [], [], []
    for s in seeds10:
        model = cb.CatBoostRegressor(
            loss_function=f"MultiQuantile:alpha={alpha_str}",
            iterations=2000, depth=6, learning_rate=0.05, l2_leaf_reg=3.0,
            random_seed=s, verbose=0)
        model.fit(Xtr, ytr_r, eval_set=(Xva, yva_r),
                  early_stopping_rounds=100, use_best_model=True)
        dist_best.append(model.get_best_iteration())
        q_te_seeds.append(model.predict(Xte))    # (n_te, Q)
        q_va_seeds.append(model.predict(Xva))
    q_te_seeds = np.array(q_te_seeds)             # (10, n_te, Q)
    q_va_seeds = np.array(q_va_seeds)
    log(f"  best iters {dist_best}")

    # per-seed CDF + implied probs; and seed-mean quantiles -> representative CDF
    np.save(os.path.join(OUT, "dist_quantiles_test.npy"), q_te_seeds)
    np.save(os.path.join(OUT, "dist_qlevels.npy"), QLEVELS)
    np.save(os.path.join(OUT, "grid.npy"), GRID)

    q_te_mean = q_te_seeds.mean(0)                # (n_te, Q) seed-mean predictions
    cdf_mean = cdf_from_quantiles(q_te_mean, QLEVELS, GRID)
    np.save(os.path.join(OUT, "dist_cdf_test_seedmean.npy"), cdf_mean)
    # implied exceedance probs from the seed-mean CDF
    for m in THRESHOLDS:
        base[f"dist_p_ge_{str(m).replace('.', 'p')}"] = prob_ge_from_cdf(cdf_mean, GRID, m)
    # per-seed CDFs (for seed spread on CRPS)
    cdf_seeds = np.array([cdf_from_quantiles(q_te_seeds[s], QLEVELS, GRID) for s in range(len(seeds10))])
    np.save(os.path.join(OUT, "dist_cdf_test_seeds.npy"), cdf_seeds)

    cb_meta["dist"] = {"best_iters": dist_best, "n_seeds": 10,
                       "n_quantiles": int(len(QLEVELS)), "qlevels": [float(q) for q in QLEVELS]}

    # ==================================================================
    # SAVE
    # ==================================================================
    base.to_parquet(os.path.join(OUT, "predictions_test.parquet"), index=False)
    base_va.to_parquet(os.path.join(OUT, "predictions_val.parquet"), index=False)
    with open(os.path.join(OUT, "catboost_meta.json"), "w") as f:
        json.dump(cb_meta, f, indent=2)
    log(f"Saved predictions_test.parquet ({base.shape}) + val + CDFs + meta to {OUT}")


if __name__ == "__main__":
    main()
