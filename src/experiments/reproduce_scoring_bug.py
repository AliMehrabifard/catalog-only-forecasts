# -*- coding: utf-8 -*-
"""
Created on Mon Oct 12 08:36:42 2026

@author: Ali Mehrabifard

Rescores the saved Geysers test forecasts twice, with the no-event day left undefined (as in
the first evaluation run) and with it censored to m0 (the corrected run), using the same
functions, seeds and bootstrap settings as eval_gate2_geysers.py. Uses the saved forecasts;
no retraining. Writes results/hazard_daily/scoring_bug_reproduction.json.

    python src/experiments/reproduce_scoring_bug.py
    python src/experiments/reproduce_scoring_bug.py --results <folder> --out <file>
"""
from __future__ import annotations
import os; os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys; sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import argparse
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.train.gate2_stats import twcrps_from_cdf, crps_from_cdf, diebold_mariano
from src.train.crps_metric import crps_ensemble

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TAIL = 3.0        # as eval_gate2_geysers.py
NBOOT = 2000      # as eval_gate2_geysers.py
DM_SEED = 2       # the seed eval_gate2_geysers.py uses for the twCRPS test
M0_FLOOR = 0.5    # Geysers feature cut, the censoring value of the corrected run
N_CHECK = 200     # days in the CDF-versus-ensemble cross-check, as eval_gate2_geysers.py
ETAS_VARIANTS = ("monthly", "quarterly", "expanding")


def score(y, grid, dist_cdf, etas_cdfs, qs0, dist_cdf_seed0, dates, rows):
    """The twCRPS comparison and the CRPS cross-check for one version of the observations."""
    tw_by_var = {v: float(twcrps_from_cdf(y, grid, c, weight=TAIL).mean()) for v, c in etas_cdfs.items()}
    best = min(tw_by_var, key=tw_by_var.get)
    tw_dist = twcrps_from_cdf(y, grid, dist_cdf, weight=TAIL)
    tw_etas = twcrps_from_cdf(y, grid, etas_cdfs[best], weight=TAIL)
    crps_dist = crps_from_cdf(y, grid, dist_cdf)
    dm = diebold_mariano(tw_dist, tw_etas, dates=dates, n_boot=NBOOT, seed=DM_SEED)
    n = min(N_CHECK, len(y))
    ens = np.array([crps_ensemble(np.array(y[i]), np.sort(qs0[i][np.isfinite(qs0[i])])) for i in range(n)])
    cdf = crps_from_cdf(y[:n], grid, dist_cdf_seed0[:n])
    return {
        "etas_twcrps_by_variant": tw_by_var, "etas_best_variant": best,
        "twcrps_dist_mean": float(tw_dist.mean()), "twcrps_etas_mean": float(tw_etas.mean()),
        "twcrps_mean_diff": dm["mean_diff"], "twcrps_dm_p_boot": dm["p_boot"],
        "no_event_days": {str(r): {"twcrps_dist": float(tw_dist[r]), "twcrps_etas": float(tw_etas[r]),
                                   "crps_dist": float(crps_dist[r])} for r in rows},
        "crps_check": {"days": n, "cdf_mean": float(np.nanmean(cdf)), "cdf_mean_plain": float(np.mean(cdf)),
                       "ensemble_mean": float(np.nanmean(ens)), "n_nan_ensemble": int(np.isnan(ens).sum())},
    }


def main():
    ap = argparse.ArgumentParser(description="Reproduce the CRPS scoring bug and its correction.")
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "hazard_daily"))
    ap.add_argument("--out", default=None, help="default: <results>/scoring_bug_reproduction.json")
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "scoring_bug_reproduction.json")

    df = pd.read_parquet(os.path.join(a.results, "predictions_test.parquet"))
    socal = pd.read_parquet(os.path.join(a.results, "socal_ml", "socal_predictions_test.parquet"))
    grid = np.load(os.path.join(a.results, "grid.npy"))
    dist_cdf = np.load(os.path.join(a.results, "dist_cdf_test_seedmean.npy"))
    dist_cdf_seed0 = np.load(os.path.join(a.results, "dist_cdf_test_seeds.npy"))[0]
    qs0 = np.load(os.path.join(a.results, "dist_quantiles_test.npy"))[0]
    etas_cdfs = {v: np.load(os.path.join(a.results, f"etas_{v}_cdf_test.npy")) for v in ETAS_VARIANTS}
    dates = df["forecast_instant"].values

    y_raw = df["daily_max_mag"].values.astype(float)
    rows = [int(i) for i in np.where(~np.isfinite(y_raw))[0]]
    y_fixed = np.where(np.isfinite(y_raw), y_raw, M0_FLOOR)

    result = {
        "test_days": int(len(df)),
        "no_event_rows": rows,
        "no_event_dates": [str(pd.Timestamp(dates[r]).date()) for r in rows],
        "socal_test_days": int(len(socal)),
        "socal_no_event_days": int(socal["daily_max_mag"].isna().sum()),
        "censor_value": M0_FLOOR, "tail": TAIL, "n_boot": NBOOT, "dm_seed": DM_SEED,
        "first_run": score(y_raw, grid, dist_cdf, etas_cdfs, qs0, dist_cdf_seed0, dates, rows),
        "corrected": score(y_fixed, grid, dist_cdf, etas_cdfs, qs0, dist_cdf_seed0, dates, rows),
    }
    with open(out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
