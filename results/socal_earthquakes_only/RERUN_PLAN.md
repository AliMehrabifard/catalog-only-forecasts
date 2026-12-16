# Southern California rerun with earthquakes only: plan

Written 15 December 2026, before any filtered run. Branch `socal-earthquakes-only`, from `main` at c366c89.

## Why

The southern California catalog `Data/SoCal/SCEDC_ComCat_2008_2019.csv` (ComCat, box 32-37 N, 122-114 W,
M>=1.0, 2008-2019) carries a `type` column. Counted on 15 December 2026 from the file itself:

| type | rows |
|---|---|
| earthquake | 171,288 |
| quarry blast | 7,369 |
| explosion | 149 |
| chemical explosion | 21 |
| sonic boom | 7 |
| not reported | 2 |
| total | 178,836 |

After the loader drops rows with a repeated `time` string (178,826 rows), 7,547 are not earthquakes: none at
M>=3.0, 8 at M>=2.5 and 196 of 35,295 at M>=2.0 (the feature cut m0). Latest event time 2019-12-31 23:28:38
UTC, so the file holds no event from the sealed years 2020 onward. Ali decided on 15 December 2026 to keep
only `type == "earthquake"` and rerun.

One repeated time stamp (2010-04-24 18:13:12.21) pairs an earthquake (M1.01) with a quarry blast (M1.38).
The filter is applied before the de-duplication, so the earthquake row is kept. Either order gives 171,279
rows.

## Where the filter goes

1. `load_socal_catalog` in `src/data/daily_features.py`: new argument `earthquakes_only=True` (the new
   behaviour is the default); prints how many rows it removed. Every script below reads the catalog through it.
2. `qc()` in `acquire_scedc_socal.py`, the only script in this repository that reads the CSV directly (it
   writes the July 2026 data-adequacy memo). It gets the same filter by calling the same helper, and a
   `memo_path` argument so the rerun memo is written here and the archived memo in `Data/SoCal/` is left alone.
   That memo's numbers appear in the paper only inside the quoted Gate 1 record (Supplement S1.3), which is a
   historical record and is not regenerated.
3. Outside this repository, `finish_2026-12/work/21_feature_importance/utils/catalog_quality.py` also reads
   the CSV directly (southern California location errors in Section 5.5). That folder must not be edited, so
   its function is called unchanged from a throwaway script on an earthquakes-only copy of the CSV in the
   session scratch folder, to get the new values for the comparison.

## Where the new outputs go, and how the old ones stay readable

The rerun overwrites the tracked result files in place, so every downstream script reads the new inputs with
no code change. The old frozen values stay readable in git at `main` (commit c366c89), for example
`git show main:results/hazard_daily/socal_ml/socal_metrics_by_model.csv`. The comparison file
`NUMBER_CHANGES.md` quotes each old value from `main` and each new value from the rerun file. The audit
scripts only print, so their new logs go to `results/socal_earthquakes_only/audit_logs/`, beside the archived
logs in `results/audit_rerun_2026-10-12/`, which are left untouched. Console logs of every run go to
`results/socal_earthquakes_only/logs/`.

## Sanity check on unchanged inputs (before the filter)

- Rebuild the southern California daily table with the unfiltered loader into the scratch folder and compare
  with `results/cache/daily_features_SoCal.parquet`.
- Rerun `run_gate2_socal.py` and `socal_etas_control.py` on the unchanged inputs and compare with the frozen
  files; restore the frozen files afterwards. Logs in `results/socal_earthquakes_only/sanity_unfiltered/`.
- If the frozen results do not reproduce, stop and report.

## Rerun order (all from the repository root, with
`<conda>\envs\eq_forecast_p2\python.exe`)

| # | Script | Reads | Writes | Paper numbers it feeds |
|---|---|---|---|---|
| 0 | `acquire_scedc_socal.py` `qc()` with `memo_path` | catalog CSV | `results/socal_earthquakes_only/SCEDC_QC_memo_earthquakes_only.md` | none directly (Gate 1 record is historical); completeness magnitude check |
| 1 | `build_and_cache("SoCal", n_jobs=12, force_recompute=True)` in `src/data/daily_features.py` | catalog (loader) | `results/cache/daily_features_SoCal.parquet` (tracked), `.csv` and `rolling41_SoCal.parquet` (not tracked) | test-day counts and positive days (Table 1, Sections 3.2, 3.3, 5.2), median window length (Table 1), everything below |
| 2 | `src/experiments/socal_etas_control.py` | catalog, daily table | `results/hazard_daily/socal_control/socal_predictions_test.parquet`, `socal_control_results.json` | original positive control (Section 5.2, Supplement S1.6 hypothesis 2 table, S2.7 table, S5.3 refit count and b range) |
| 3 | `src/experiments/socal_alpha_sweep.py` | catalog, daily table | log only | Supplement S2.5 sweep table; selects the ETAS productivity exponent 0.4 hard-coded in step 4. If the validation-selected value is no longer 0.4, stop and report before step 4 |
| 4 | `src/experiments/run_gate2_socal.py` (CatBoost seeds 0-9 and 0-2, bootstrap seeds as coded) | catalog, daily table | `results/hazard_daily/socal_ml/*` (predictions, CDFs, metrics, summary, CatBoost metadata) | Table 2b, Table 3 southern California rows, Table 4 southern California rows, Sections 5.1 to 5.4, Supplement S1.6 hypothesis 1 rows, S5.3 tables, Fig. 2 |
| 5 | `src/experiments/gate2_c3_equivalence.py` | step 4 predictions, Geysers predictions | `results/hazard_daily/gate2_c3_equivalence_bounds.csv/.json` | Table 5, the 12% upper bound (Abstract, Conclusions, cover letter), ETAS log-loss penalties (Section 5.4, Fig. 3) |
| 6 | `make_T5.py` | step 5 | `results/figures/T5_equivalence_bounds.csv/.md` | Table 5 |
| 7 | `fig2_regime_split.py`, `fig3_reliability.py`, `src/experiments/fig4_rolling_skill.py` | steps 4-5 and Geysers files | `results/figures/F2_*`, `F3_*`, `fig4_*` | Figs. 2, 3, 4 |
| 8 | `src/experiments/short_window_reference/main.py` | daily tables, step 4 predictions, Geysers predictions | `results/hazard_daily/short_window/short_window_results.csv` | rolling 7-day and 30-day comparisons (Sections 5.1, 5.3, 6.1, Conclusions). Its built-in reproduction check pins the old paper value and is expected to print FAIL |
| 9 | `src/experiments/reproduce_scoring_bug.py` | Geysers files, step 4 predictions | `results/hazard_daily/scoring_bug_reproduction.json` | Supplement S3.2 (southern California days without events) |
| 10 | `results/precursor/precursor_superposed_epoch.py` | both daily tables | `results/precursor/precursor_test_stats.json`, `precursor_composite_curves.csv`, `F6_*` | Section 5.4 precursor numbers, Supplement S4.2 record counts, Table S4.1, Fig. 5 |
| 11 | `src/experiments/audit_recent_activity.py`, `audit_etas_params.py` (after step 2), `audit_alpha_fix.py` | catalog, daily table, step 2 predictions | logs in `results/socal_earthquakes_only/audit_logs/` | Supplement S2.3 to S2.5 record tables and S2.7, Section 5.2 (the 72 log-likelihood units), Section 5.3 (14-day count 0.609 against 0.365) |
| 12 | `src/experiments/fig1_catalog_timeline.py --shared-axes --log-rate --out-dir <project>/finish_2026-12/work/20_geysers_map/output/timeline_shared_log`, and once with no options to refresh the archived copy in `results/figures/` | both catalogs, both daily tables | the new timeline folder; `results/figures/fig1_catalog_timeline.*` | Fig. 1b; prints the event count of Table 1 (178,826) |
| 13 | `catalog_quality.location_quality` (unchanged, from the scratch folder) | earthquakes-only copy of the CSV | console | Section 5.5 southern California location errors (0.71, 4.56, 0.33 km) |

Runs expected to take longer than a few minutes (steps 2, 3, 4, 11) start as detached Windows processes;
the feature build in step 1 uses 12 of the 24 cores (`n_jobs=12`). CatBoost has no thread setting in this
code, so it keeps its default; the code is not changed for it.

## Not rerun (no southern California input)

`run_gate2_geysers.py`, `eval_gate2_geysers.py`, `gate2_c1_geysers_vs_clim.py`, `results/precursor/reconcile_beff.py`
and the Geysers daily table. None of them imports `load_socal_catalog` or reads a southern California file.

## Geysers check

Steps 5 to 10 also write Geysers values. Each Geysers row or field in their outputs is compared with `main`
and must be byte-identical or numerically identical.

## Amendment, 15 December 2026, 11:00 (after the sanity check failed; Ali's decision of 10:59)

The frozen ETAS rows did not reproduce in either environment (`SENSITIVITY_ETAS_ENVIRONMENT.md`). Ali decided:
the baseline is `eq_forecast_p2`; `eq_forecast_env` stays installed and unused. This changes the layout above:

- The frozen result files in `results/` are no longer overwritten. They stay as they are on `main`.
- Each chain runs in its own temporary git worktree (scratch folder), so the frozen files in this checkout are
  never touched: `main` (unfiltered loader, frozen daily table) and `socal-earthquakes-only` (filter on,
  earthquakes-only daily table copied in from `results/socal_earthquakes_only/p2_filtered/cache/`).
- Outputs are copied back with their paths under `results/` kept:
  `results/socal_earthquakes_only/p2_unfiltered/` (eq_forecast_p2, unfiltered catalog) and
  `results/socal_earthquakes_only/p2_filtered/` (eq_forecast_p2, earthquakes only). Console and audit logs go
  to `logs/` inside each.
- Changed figures go to `results/socal_earthquakes_only/figures_v7/`; the frozen figures in `results/figures/`
  and `results/precursor/` are not overwritten. Step 12's run with no options is dropped.
- `fig3_reliability.py` hard-coded the southern California panel as quarterly ETAS. It now reads the column that
  `gate2_c3_equivalence.py` selected as ETAS-best, because ETAS-best changes to the monthly refits in
  eq_forecast_p2. With the frozen bounds file it draws the same panel as before.
- `NUMBER_CHANGES.md` is written against the v7 manuscript and supplement, with columns frozen,
  eq_forecast_p2 unfiltered and eq_forecast_p2 filtered. Its tables come from `make_number_tables.py`.
