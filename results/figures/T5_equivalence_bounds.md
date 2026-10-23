# Table T5. Equivalence bounds on load-bearing nulls (camera-ready)

| Catalog | Regime | Tier | Positive days | Model | Delta PR-AUC [95% CI] | Delta log-loss [95% CI] |
|---|---|---|---|---|---|---|
| SoCal | Quiescent (without-Ridgecrest) | M>=3.0 | 125 | ML-best (CatBoost, M>=3.0) | -0.0086 [-0.0416, +0.0317] | +0.0040 [-0.0086, +0.0157] |
| SoCal | Quiescent (without-Ridgecrest) | M>=3.0 | 125 | ETAS-best (quarterly) | +0.0146 [-0.0292, +0.0697] | **+0.0282 [+0.0044, +0.0523]** |
| SoCal | Quiescent (without-Ridgecrest) | M>=3.5 | 39 | ML-best (Distributional, M>=3.5) | +0.0114 [-0.0318, +0.0812] | +0.0038 [-0.0057, +0.0136] |
| SoCal | Quiescent (without-Ridgecrest) | M>=3.5 | 39 | ETAS-best (expanding) | +0.0227 [-0.0271, +0.0990] | **+0.0241 [+0.0047, +0.0430]** |
| Geysers | Full test | M>=2.0 | 213 | ETAS-best (expanding) | +0.0152 [-0.0263, +0.0595] | **+0.0515 [+0.0190, +0.0852]** |
| Geysers | Full test | M>=2.5 | 65 | ETAS-best (expanding) | +0.0098 [-0.0210, +0.0487] | **+0.0473 [+0.0139, +0.0795]** |

*Note.* Delta = model minus roll90-climatology reference (block-bootstrap 95% CI, n=2000). Delta>0 PR-AUC favors the model; Delta<0 log-loss favors the model (bold noted in-text where the CI excludes zero). In quiescent background, any ML advantage over climatology is bounded within +0.03 PR-AUC at the confirmatory tier (M>=3.0); +0.08 at the thinner M>=3.5 tier (39 positive days, directional only -- CI does not exclude zero). ETAS log-loss deltas are significantly positive (worse-calibrated than climatology) at all four tested nulls where ETAS is the model, i.e., temporal-only ETAS is overconfident for daily exceedance.
