# Short-window rolling references: design written before any result (14 December 2026, 15:25, British Columbia time)

Question: did the models beat the 90-day rolling rate during the Ridgecrest sequence (and at The Geysers) only because
a 90-day rate is slow to catch up when seismicity bursts?

Fixed before running:
- New references: rolling 7-day and rolling 30-day rates, built exactly like the paper's 90-day rate
  (mean of the daily exceedance indicator over the previous N daily rows of the full pre-2020 daily table,
  expanding mean when fewer than N rows exist), clamped to [1e-6, 1 - 1e-6] as in the paper.
- Forecasts compared: the same frozen prediction files and the same selected columns the paper's
  equivalence script uses (ML-best = higher test PR-AUC of the distributional and CatBoost forecasts;
  ETAS-best = highest of the three rolling ETAS variants), plus the Geysers distributional forecast named in the paper.
- Subsets: southern California before Ridgecrest (4 July 2019) and with it, M>=3.0 and 3.5; The Geysers full test, M>=2.0 to 3.5.
- Statistics: the paper's paired weekly-block bootstrap (2,000 resamples, same seeds) of the PR-AUC difference and the
  log-loss difference, model minus reference. No retraining. No correction for multiple comparisons: reported as exploratory.
- Reproduction check that must pass first: the 90-day reference rebuilt here equals the stored column, and the
  southern California, before Ridgecrest, M>=3.0 ML-best difference reproduces -0.0086 [-0.0416, +0.0317].
- Expected weakness stated now: a 7-day mean of a daily indicator takes the value 0 after a quiet week, so its
  log-loss will be poor; ranking (PR-AUC) is the main reading for the short-memory question.
- Every result is reported, whichever way it goes.
- No catalog data from 2020 or later is read (all input files end 2019-12-30 or earlier, checked from file metadata).
