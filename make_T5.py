# -*- coding: utf-8 -*-
"""
Created on Sun Jul 19 07:37:09 2026

@author: Ali Mehrabifard

Table 5: equivalence bounds, reformatted from
results/hazard_daily/gate2_c3_equivalence_bounds.csv without recomputing anything.
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

SRC_CSV = os.path.join(ROOT, "results", "hazard_daily", "gate2_c3_equivalence_bounds.csv")

df = pd.read_csv(SRC_CSV)

REGIME_MAP = {
    "without_RC": "Quiescent (without-Ridgecrest)",
    "with_RC": "Clustering (with-Ridgecrest)",
    "full_test": "Full test",
}

MODEL_LABEL = {
    "cb_m3p0_mean": "ML-best (CatBoost, M>=3.0)",
    "dist_p_ge_3p5": "ML-best (Distributional, M>=3.5)",
    "etas_quarterly_p_ge_3p0": "ETAS-best (quarterly)",
    "etas_expanding_p_ge_3p5": "ETAS-best (expanding)",
    "etas_expanding_p_ge_2p0": "ETAS-best (expanding)",
    "etas_expanding_p_ge_2p5": "ETAS-best (expanding)",
}


def fmt_ci(point, ci_str):
    """CI strings in the source CSV are like '[-0.0416, 0.0317]'."""
    lo, hi = [float(x) for x in ci_str.strip("[] ").split(",")]
    return f"{point:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def logloss_is_sig_etas(r):
    """The four ETAS log-loss cells whose CI excludes zero (significantly
    worse-calibrated than climatology) -- see T5 footnote and
    GATE2_CONDITIONS_RESULTS_2026-07-19.md C3 table. All four rows where the
    model is ETAS-best are significant here; the two ML-best rows are not
    (their log-loss CIs include zero)."""
    lo, hi = [float(x) for x in r["logloss_ci"].strip("[] ").split(",")]
    ci_excludes_zero = (lo > 0) or (hi < 0)
    is_etas = str(r["model"]).startswith("ETAS-best")
    return bool(is_etas and ci_excludes_zero)


rows = []
for _, r in df.iterrows():
    rows.append({
        "Catalog": r["catalog"],
        "Regime": REGIME_MAP.get(r["subset"], r["subset"]),
        "Tier": f"M>={r['tier']:.1f}",
        "Positive days": int(r["n_pos"]),
        "Model": MODEL_LABEL.get(r["model_col"], r["model"]),
        "Delta PR-AUC [95% CI]": fmt_ci(r["d_prauc"], r["prauc_ci"]),
        "Delta log-loss [95% CI]": fmt_ci(r["d_logloss"], r["logloss_ci"]),
        "_bold_logloss": logloss_is_sig_etas(r),
    })

t5_cols = ["Catalog", "Regime", "Tier", "Positive days", "Model",
           "Delta PR-AUC [95% CI]", "Delta log-loss [95% CI]"]
t5_full = pd.DataFrame(rows, columns=t5_cols + ["_bold_logloss"])
t5 = t5_full[t5_cols]  # CSV stays plain-text, no markdown bold markers

csv_path = os.path.join(OUT_DIR, "T5_equivalence_bounds.csv")
t5.to_csv(csv_path, index=False)

FOOTNOTE = (
    "Delta = model minus roll90-climatology reference (block-bootstrap 95% CI, n=2000). "
    "Delta>0 PR-AUC favors the model; Delta<0 log-loss favors the model (bold noted in-text where "
    "the CI excludes zero). In quiescent background, any ML advantage over climatology is bounded "
    "within +0.03 PR-AUC at the confirmatory tier (M>=3.0); +0.08 at the thinner M>=3.5 tier "
    "(39 positive days, directional only -- CI does not exclude zero). ETAS log-loss deltas are "
    "significantly positive (worse-calibrated than climatology) at all four tested nulls where ETAS "
    "is the model, i.e., temporal-only ETAS is overconfident for daily exceedance."
)

md_lines = []
md_lines.append("# Table T5. Equivalence bounds on load-bearing nulls (camera-ready)")
md_lines.append("")
md_lines.append("| " + " | ".join(t5.columns) + " |")
md_lines.append("|" + "|".join(["---"] * len(t5.columns)) + "|")
for _, r in t5_full.iterrows():
    cells = [str(r[c]) for c in t5_cols]
    if r["_bold_logloss"]:
        cells[-1] = f"**{cells[-1]}**"
    md_lines.append("| " + " | ".join(cells) + " |")
md_lines.append("")
md_lines.append(f"*Note.* {FOOTNOTE}")

md_path = os.path.join(OUT_DIR, "T5_equivalence_bounds.md")
with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(md_lines) + "\n")

print("=" * 100)
print("T5 VERIFICATION -- table rows vs source CSV")
print("=" * 100)
print(t5.to_string(index=False))
print()
print("Saved:", csv_path)
print("Saved:", md_path)
