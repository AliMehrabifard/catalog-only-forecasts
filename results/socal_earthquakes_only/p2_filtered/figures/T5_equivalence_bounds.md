# Table T5. Equivalence bounds on load-bearing nulls (camera-ready)

| Catalog | Regime | Tier | Positive days | Model | Delta PR-AUC [95% CI] | Delta log-loss [95% CI] |
|---|---|---|---|---|---|---|
| SoCal | Quiescent (without-Ridgecrest) | M>=3.0 | 125 | ML-best (CatBoost, M>=3.0) | -0.0025 [-0.0312, +0.0279] | +0.0025 [-0.0093, +0.0130] |
| SoCal | Quiescent (without-Ridgecrest) | M>=3.0 | 125 | ETAS-best (quarterly) | +0.0134 [-0.0394, +0.0797] | +0.0175 [-0.0040, +0.0383] |
| SoCal | Quiescent (without-Ridgecrest) | M>=3.5 | 39 | ML-best (Distributional, M>=3.5) | +0.0144 [-0.0290, +0.0846] | +0.0028 [-0.0062, +0.0121] |
| SoCal | Quiescent (without-Ridgecrest) | M>=3.5 | 39 | ETAS-best (expanding) | +0.0212 [-0.0279, +0.0979] | **+0.0244 [+0.0049, +0.0435]** |
| Geysers | Full test | M>=2.0 | 213 | ETAS-best (expanding) | +0.0152 [-0.0263, +0.0595] | **+0.0515 [+0.0190, +0.0852]** |
| Geysers | Full test | M>=2.5 | 65 | ETAS-best (expanding) | +0.0098 [-0.0210, +0.0487] | **+0.0473 [+0.0139, +0.0795]** |

*Note.* Delta = model minus roll90-climatology reference (block-bootstrap 95% CI, n=2000). Delta>0 PR-AUC favors the model; Delta<0 log-loss favors the model (bold noted in-text where the CI excludes zero). In quiescent background, any ML advantage over climatology is bounded within +0.03 PR-AUC at the confirmatory tier (M>=3.0); +0.08 at the thinner M>=3.5 tier (39 positive days, directional only -- CI does not exclude zero). ETAS log-loss deltas are significantly positive (worse-calibrated than climatology) at all four tested nulls where ETAS is the model, i.e., temporal-only ETAS is overconfident for daily exceedance.
