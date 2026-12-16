# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 15:37:09 2026

@author: Ali Mehrabifard

Fig. 3: reliability curves (predicted probability against observed frequency) for
the best ETAS variant and the rolling 90-day base rate.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["font.size"] = 9
plt.rcParams["axes.titlesize"] = 9.5
plt.rcParams["axes.labelsize"] = 9
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

GEYSERS_PARQUET = os.path.join(ROOT, "results", "hazard_daily", "predictions_test.parquet")
SOCAL_PARQUET = os.path.join(ROOT, "results", "hazard_daily", "socal_ml", "socal_predictions_test.parquet")
BOUNDS_CSV = os.path.join(ROOT, "results", "hazard_daily", "gate2_c3_equivalence_bounds.csv")

bounds = pd.read_csv(BOUNDS_CSV)

COL_ETAS = "#E69F00"   # orange
COL_CLIM = "#0072B2"   # blue
COL_DIAG = "#555555"

N_BINS = 10


def reliability_curve(y, p, n_bins=N_BINS):
    """Quantile-binned reliability curve. Returns bin mean predicted prob, observed
    frequency, and count per bin (bins with 0 obs are dropped)."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    y_sorted = y[order]
    p_sorted = p[order]
    edges = np.array_split(np.arange(len(p_sorted)), n_bins)
    mean_pred, obs_freq, counts = [], [], []
    for idx in edges:
        if len(idx) == 0:
            continue
        mean_pred.append(p_sorted[idx].mean())
        obs_freq.append(y_sorted[idx].mean())
        counts.append(len(idx))
    return np.array(mean_pred), np.array(obs_freq), np.array(counts)


def get_bound(catalog, subset, tier, model):
    r = bounds[(bounds["catalog"] == catalog) & (bounds["subset"] == subset)
               & (bounds["tier"] == tier) & (bounds["model"] == model)]
    assert len(r) == 1, f"expected 1 row for {catalog}/{subset}/{tier}/{model}, got {len(r)}"
    return r.iloc[0]


def parse_ci(s):
    s = s.strip("[] ")
    lo, hi = [float(x) for x in s.split(",")]
    return lo, hi


# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
geysers = pd.read_parquet(GEYSERS_PARQUET)
socal = pd.read_parquet(SOCAL_PARQUET)
socal_q = socal[socal["forecast_instant"] < "2019-07-04"].reset_index(drop=True)

assert len(socal_q) == 472, f"expected 472 quiescent rows, got {len(socal_q)}"

# southern California panel: the ETAS variant that gate2_c3_equivalence selected as ETAS-best
SOCAL_ETAS_COL = get_bound("SoCal", "without_RC", 3.0, "ETAS-best")["model_col"]
SOCAL_ETAS_NAME = {"etas_monthly": "monthly", "etas_quarterly": "quarterly",
                   "etas_expanding": "single fit"}[SOCAL_ETAS_COL.split("_p_ge_")[0]]

panels_spec = [
    dict(
        title="(a) The Geysers, M≥2.0",
        y=geysers["y_ge_2p0"], etas_p=geysers["etas_expanding_p_ge_2p0"],
        clim_p=geysers["roll90_p_ge_2p0"], etas_name="ETAS-best (single fit)",
        catalog="Geysers", subset="full_test", tier=2.0, model="ETAS-best",
    ),
    dict(
        title="(b) The Geysers, M≥2.5",
        y=geysers["y_ge_2p5"], etas_p=geysers["etas_expanding_p_ge_2p5"],
        clim_p=geysers["roll90_p_ge_2p5"], etas_name="ETAS-best (single fit)",
        catalog="Geysers", subset="full_test", tier=2.5, model="ETAS-best",
    ),
    dict(
        title="(c) Southern California,\nwithout Ridgecrest, M≥3.0",
        y=socal_q["y_ge_3p0"], etas_p=socal_q[SOCAL_ETAS_COL],
        clim_p=socal_q["roll90_p_ge_3p0"], etas_name=f"ETAS-best ({SOCAL_ETAS_NAME})",
        catalog="SoCal", subset="without_RC", tier=3.0, model="ETAS-best",
    ),
]

fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.2))

verify_log = []

for ax, spec in zip(axes, panels_spec):
    mp_e, of_e, n_e = reliability_curve(spec["y"], spec["etas_p"])
    mp_c, of_c, n_c = reliability_curve(spec["y"], spec["clim_p"])

    ax.plot([0, 1], [0, 1], "--", color=COL_DIAG, lw=1.0, label="_nolegend_")
    ax.plot(mp_e, of_e, "o-", color=COL_ETAS, ms=5, lw=1.4, label=spec["etas_name"])
    ax.plot(mp_c, of_c, "s-", color=COL_CLIM, ms=5, lw=1.4, label="roll90")

    max_val = max(mp_e.max(), mp_c.max(), of_e.max(), of_c.max()) * 1.15
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.text(0.5, 1.02, spec["title"], transform=ax.transAxes, ha="center", va="bottom", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_aspect("equal", adjustable="box")

    row = get_bound(spec["catalog"], spec["subset"], spec["tier"], spec["model"])
    lo, hi = parse_ci(row["logloss_ci"])
    dll = row["d_logloss"]
    txt = f"$\\Delta$ log-loss (ETAS − roll90) = {dll:+.3f}\n95% CI [{lo:+.3f}, {hi:+.3f}]"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, fontsize=7.8, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", lw=0.6))

    ax.legend(loc="lower right", frameon=False, fontsize=7.8)

    verify_log.append((spec["title"], "ETAS bin means", list(np.round(mp_e, 4)),
                        "obs freq", list(np.round(of_e, 4)), "n/bin", list(n_e)))
    verify_log.append((spec["title"], "Clim bin means", list(np.round(mp_c, 4)),
                        "obs freq", list(np.round(of_c, 4)), "n/bin", list(n_c)))
    verify_log.append((spec["title"], "Delta-LL (source csv)", dll, "CI", [lo, hi]))

fig.tight_layout()

png_path = os.path.join(OUT_DIR, "F3_reliability.png")
pdf_path = os.path.join(OUT_DIR, "F3_reliability.pdf")
fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(pdf_path, dpi=300, bbox_inches="tight")
plt.close(fig)

print("=" * 100)
print("F3 VERIFICATION")
print("=" * 100)
for entry in verify_log:
    print(entry)

print()
print("Saved:", png_path)
print("Saved:", pdf_path)
