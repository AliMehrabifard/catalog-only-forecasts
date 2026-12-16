# SCEDC / ComCat SoCal natural catalog - QC memo (P1, Gate-1 input)
**Generated:** 2026-12-15 17:00 UTC  
**Source:** USGS ComCat FDSN event service. Box lat[32.0,37.0] lon[-122.0,-114.0], M>=1.0, 2008-01-01..2019-12-31.

## Catalog summary
- Events (clean, deduped): **169528**
- Time span: 2008-01-01 to 2019-12-31 (4383 days, 12.0 yr)
- Magnitude range: 1.00 to 7.20
- Estimated Mc (max-curvature +0.2): **1.30**
- Calendar days spanned: 4383 (days with >=1 M>=1.0 event: 4383)
- Magnitude types: ml=145113, md=21926, mh=1641, mw=500, mlr=246, mb=95, Ml=4, mwr=2

## Daily exceedance positive-day budget  (target M* >= Mc+1.5 = 2.8)
Rule: confirmatory needs >=300 total positive days AND >=45 in test; else exploratory.

| M* | total pos-days | train | val | test | status |
|----|----|----|----|----|----|
| 3.0 | 1573 | 1150 | 186 | 237 | confirmatory |
| 3.5 | 653 | 498 | 56 | 99 | confirmatory |
| 4.0 | 225 | 185 | 11 | 29 | exploratory |
| 4.5 | 64 | 49 | 2 | 13 | exploratory |
| 5.0 | 21 | 17 | 1 | 3 | exploratory |

## Ridgecrest (Jul 2019) presence in test window
- Max daily magnitude in Jul 2019: **7.10** (M7.1 mainshock expected ~2019-07-06)
- Test window covers: 2018-03-14 to 2019-12-31
- Ridgecrest falls inside chronological test split: **YES**

## Gate-1 read
- Confirmatory thresholds available: **M>=3.0, M>=3.5**
- Suggested headline threshold: **M>=3.5**
