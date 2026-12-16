# Rolling ETAS results depend on the numerical library version

Recorded 15 December 2026. Southern California only, unfiltered catalog (178,826 events after duplicate
times are dropped), frozen daily table `results/cache/daily_features_SoCal.parquet` from `main`, code
unchanged from `main` (c366c89).

## What was compared

- **Frozen:** the archived results on `main`, produced in July 2026 in an environment that no longer exists.
- **Rerun:** the same scripts run on 15 December 2026 in the conda environment `eq_forecast_p2` (Python 3.11,
  numpy 2.4.6, scipy 1.17.1, pandas 3.0.6, scikit-learn 1.9.1, catboost 1.2.10, OpenBLAS 0.3.31).
  The rerun files are in `results/socal_earthquakes_only/sanity_unfiltered/`
  (`socal_metrics_by_model_unfiltered_rerun.csv`, `socal_control_results_unfiltered_rerun.json`, logs).

## What stays the same

40 of the 52 rows of `results/hazard_daily/socal_ml/socal_metrics_by_model.csv` are identical in every
column: both base rates (the training rate and the rolling 90-day rate), Poisson-GR, the constant-rate GR
baseline, the single ETAS fit made before the test period, the distributional model and the CatBoost classifiers.
The saved forecasts agree too. Every CatBoost and distributional column of `socal_predictions_test.parquet`
is identical, and the single-fit ETAS probabilities differ by at most 1.3e-6.

## What changes

Only the two ETAS versions refitted at intervals (monthly and quarterly) change. Most refits reproduce to
about 1e-6, but some converge to a different optimum of the likelihood. The ETAS fit is maximized with
L-BFGS-B on finite-difference gradients, capped at 250 iterations, and in several windows the productivity
exponent sits at its bound (Supplement S2). A change in the last digits of the floating-point arithmetic is
then enough to move the result. In the run with the productivity exponent held at 0.4, the daily forecasts
differ from the refits used from April 2018, February 2019, April 2019, June 2019, July 2019 and October 2019.

| Regime | Tier | Model | PR-AUC [95% CI], frozen | PR-AUC [95% CI], eq_forecast_p2 | Log-loss frozen / eq_forecast_p2 | Brier frozen / eq_forecast_p2 | ECE frozen / eq_forecast_p2 |
|---|---|---|---|---|---|---|---|
| Quiescent | M>=3.0 | ETAS, monthly | 0.266 [0.222, 0.335] | 0.285 [0.238, 0.346] | 0.604 / 0.604 | 0.2065 / 0.2066 | 0.107 / 0.113 |
| Quiescent | M>=3.0 | ETAS, quarterly | 0.275 [0.222, 0.343] | 0.254 [0.212, 0.309] | 0.613 / 0.618 | 0.2098 / 0.2125 | 0.115 / 0.112 |
| Quiescent | M>=3.5 | ETAS, monthly | 0.106 [0.066, 0.200] | 0.093 [0.060, 0.188] | 0.315 / 0.316 | 0.0829 / 0.0833 | 0.084 / 0.082 |
| Quiescent | M>=3.5 | ETAS, quarterly | 0.086 [0.058, 0.154] | 0.086 [0.058, 0.144] | 0.321 / 0.319 | 0.0844 / 0.0844 | 0.090 / 0.086 |
| Quiescent | M>=4.0 | ETAS, monthly | 0.029 [0.015, 0.061] | 0.026 [0.014, 0.051] | 0.131 / 0.131 | 0.0248 / 0.0248 | 0.044 / 0.045 |
| Quiescent | M>=4.0 | ETAS, quarterly | 0.022 [0.012, 0.044] | 0.029 [0.014, 0.077] | 0.133 / 0.131 | 0.0251 / 0.0250 | 0.044 / 0.044 |
| Clustering | M>=3.0 | ETAS, monthly | 0.538 [0.443, 0.629] | 0.560 [0.464, 0.653] | 0.632 / 0.625 | 0.2180 / 0.2151 | 0.101 / 0.094 |
| Clustering | M>=3.0 | ETAS, quarterly | 0.491 [0.382, 0.597] | 0.540 [0.429, 0.640] | 0.647 / 0.634 | 0.2266 / 0.2207 | 0.071 / 0.084 |
| Clustering | M>=3.5 | ETAS, monthly | 0.275 [0.179, 0.415] | 0.287 [0.186, 0.453] | 0.420 / 0.414 | 0.1286 / 0.1261 | 0.079 / 0.078 |
| Clustering | M>=3.5 | ETAS, quarterly | 0.342 [0.175, 0.509] | 0.379 [0.214, 0.539] | 0.411 / 0.398 | 0.1225 / 0.1186 | 0.076 / 0.057 |
| Clustering | M>=4.0 | ETAS, monthly | 0.147 [0.030, 0.330] | 0.143 [0.030, 0.314] | 0.190 / 0.189 | 0.0442 / 0.0440 | 0.047 / 0.052 |
| Clustering | M>=4.0 | ETAS, quarterly | 0.248 [0.037, 0.450] | 0.229 [0.033, 0.407] | 0.174 / 0.178 | 0.0401 / 0.0411 | 0.040 / 0.047 |

The largest changes are 0.049 in PR-AUC (clustering regime, M>=3.0, quarterly refits) and 0.014 in log-loss.

The original positive control (monthly refits, productivity exponent fitted freely, M>=3.0 without
Ridgecrest, `socal_control_results.json`) also moves:

| Quantity | Frozen | eq_forecast_p2 |
|---|---|---|
| ROC AUC | 0.438 | 0.447 |
| PR-AUC | 0.247 | 0.249 |
| Log-loss | 0.613 | 0.610 |
| Diebold-Mariano p (block bootstrap), ETAS against the training rate | 0.019 | 0.531 |
| Diebold-Mariano p (block bootstrap), ETAS against the rolling 90-day rate | 0.012 | 0.020 |
| ROC AUC with Ridgecrest | 0.633 | 0.628 |

## Third environment: the one rebuilt from environment.yml

The same unfiltered runs were repeated in `eq_forecast_env`, which was rebuilt from the repository's
`environment.yml` (numpy 1.26.4, scipy 1.11.4, pandas 2.1.4, MKL; see `ENVIRONMENT.md`). The frozen daily
table was used. Files are in `results/socal_earthquakes_only/sanity_rebuilt_env/`. The same 40 rows are
identical to the frozen file, and CatBoost differs by at most 4e-16. The same 12 ETAS rows change again, to a
third set of values (largest change from frozen: 0.077 in PR-AUC, 0.021 in log-loss):

| Regime | Tier | Model | PR-AUC frozen / eq_forecast_env / eq_forecast_p2 | Log-loss frozen / eq_forecast_env / eq_forecast_p2 |
|---|---|---|---|---|
| Quiescent | M>=3.0 | ETAS, monthly | 0.266 / 0.271 / 0.285 | 0.604 / 0.598 / 0.604 |
| Quiescent | M>=3.0 | ETAS, quarterly | 0.275 / 0.279 / 0.254 | 0.613 / 0.608 / 0.618 |
| Quiescent | M>=3.5 | ETAS, monthly | 0.106 / 0.088 / 0.093 | 0.315 / 0.310 / 0.316 |
| Quiescent | M>=3.5 | ETAS, quarterly | 0.086 / 0.086 / 0.086 | 0.321 / 0.313 / 0.319 |
| Quiescent | M>=4.0 | ETAS, monthly | 0.029 / 0.028 / 0.026 | 0.131 / 0.128 / 0.131 |
| Quiescent | M>=4.0 | ETAS, quarterly | 0.022 / 0.039 / 0.029 | 0.133 / 0.129 / 0.131 |
| Clustering | M>=3.0 | ETAS, monthly | 0.538 / 0.563 / 0.560 | 0.632 / 0.620 / 0.625 |
| Clustering | M>=3.0 | ETAS, quarterly | 0.491 / 0.568 / 0.540 | 0.647 / 0.626 / 0.634 |
| Clustering | M>=3.5 | ETAS, monthly | 0.275 / 0.290 / 0.287 | 0.420 / 0.410 / 0.414 |
| Clustering | M>=3.5 | ETAS, quarterly | 0.342 / 0.396 / 0.379 | 0.411 / 0.394 / 0.398 |
| Clustering | M>=4.0 | ETAS, monthly | 0.147 / 0.145 / 0.143 | 0.190 / 0.186 / 0.189 |
| Clustering | M>=4.0 | ETAS, quarterly | 0.248 / 0.240 / 0.229 | 0.174 / 0.177 / 0.178 |

Original positive control in `eq_forecast_env`: ROC AUC 0.448 (frozen 0.438), PR-AUC 0.248, log-loss 0.609,
Diebold-Mariano p 0.548 against the training rate (frozen 0.019) and 0.017 against the rolling 90-day rate
(frozen 0.012).

`environment.yml` is not the environment that produced the frozen results. The code calls `np.trapezoid`
(`twcrps_from_cdf` in `src/train/gate2_stats.py`), which numpy 1.26 does not have. The run in `eq_forecast_env`
therefore stopped with an AttributeError after it had written the metrics table, before the summary JSON.
The July 2026 original of the same file (`Downloads/time_Series_IS/src/train/gate2_stats.py`) makes the same
call, so the July environment had numpy 2.0 or later.

## What this touches in the paper (values as they would read in eq_forecast_p2; not a proposed edit)

- Without Ridgecrest at M>=3.0, the best-scoring ETAS version (ETAS-best) switches from quarterly (0.275)
  to monthly (0.285 PR-AUC).
- In the original positive control, ETAS is still worse than the rolling 90-day rate on log-loss (p = 0.020).
  It is no longer significantly worse than the training rate (p 0.019 to 0.531). Section 5.2 and Supplement
  S1.6 say both comparisons are significant.
- The control fails its criterion in both environments. Without Ridgecrest at M>=3.0, no ETAS version beats
  the rolling 90-day rate on both PR-AUC and log-loss (log-loss 0.604 to 0.618 against 0.584).
- The base rates, the machine-learning forecasts and the single ETAS fit do not depend on the environment.
