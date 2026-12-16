# Do catalog-only earthquake forecasts beat the recent event rate?

Code and frozen results for the paper "Do Catalog-Only Earthquake Forecasts Beat the Recent Event Rate? ETAS and Machine Learning at The Geysers and in Southern California" (Ali Mehrabifard and Zahra Yousefabadi, submitted to Geoenergy Science and Engineering, 2026).

The study compares a rolling ETAS model, CatBoost classifiers and simple base rates for the chance that the largest earthquake of the next day exceeds a magnitude threshold, at The Geysers geothermal field and in southern California, 2008 to 2019. The folder layout is the one the results were produced with.

## Layout

```
acquire_scedc_socal.py      download the southern California catalog from ComCat
fig2_regime_split.py        Fig. 2
fig3_reliability.py         Fig. 3
make_T5.py                  Table 5
src/data/                   catalog loading, event-window features, daily feature table
src/analysis/               frequency-magnitude features
src/models/                 ETAS, rolling ETAS, seismogenic index
src/train/                  metrics and statistical tests
src/experiments/            model runs, evaluation, audits, Fig. 1 and Fig. 4
src/tests/                  tests for the ETAS and seismogenic index code
results/hazard_daily/       saved daily forecasts and metric tables
results/precursor/          precursor test outputs
results/figures/            figures as in the paper
results/cache/              daily feature tables used by every model
```

## Environment

```
conda env create -f environment.yml
conda activate eq_forecast_env
```

## Data

The raw catalogs are not included. Both come from the USGS ANSS Comprehensive Catalog (ComCat), https://doi.org/10.5066/F7MS3QZH.

- Southern California: `python acquire_scedc_socal.py all` writes `Data/SoCal/SCEDC_ComCat_2008_2019.csv`.
- The Geysers: ComCat events in the region given in the paper, saved as `Data/Geysers/Geysers_USGS_*.csv` (or one file `Data/Geysers/Geysers_USGS.csv`). The catalog used in the paper was retrieved on 6 November 2019. ComCat is revised over time, so a new download can differ slightly from it.

The daily feature tables built from these catalogs are included in `results/cache/`, so the models can be rerun without the raw data.

## Running

From the repository root:

```
python -m src.data.daily_features                      # daily feature tables (results/cache)
python -m src.experiments.run_gate2_geysers            # forecasts, The Geysers
python -m src.experiments.eval_gate2_geysers           # metrics, The Geysers
python -m src.experiments.run_gate2_socal              # forecasts and metrics, southern California
python -m src.experiments.socal_etas_control
python -m src.experiments.socal_alpha_sweep
python -m src.experiments.gate2_c1_geysers_vs_clim
python -m src.experiments.gate2_c3_equivalence
python -m src.experiments.fig1_catalog_timeline
python -m src.experiments.fig4_rolling_skill
python fig2_regime_split.py
python fig3_reliability.py
python make_T5.py
python results/precursor/precursor_superposed_epoch.py
python results/precursor/reconcile_beff.py
```

The audit scripts in `src/experiments/audit_*.py` are the checks reported in the supplementary material.

The exploratory comparison against rolling 7-day and 30-day rates (Section 5.3 of the paper) runs from its own folder, with its settings in `config.yaml` and its design, written before it was run, in `DESIGN_written_before_running.md`:

```
python src/experiments/short_window_reference/main.py   # writes results/hazard_daily/short_window
```

`MANIFEST.sha256` lists a SHA-256 fingerprint for every file.

## Licence

Code: MIT (`LICENSE`). Results and figures in `results/`: Creative Commons Attribution 4.0 (`LICENSE-results`).
