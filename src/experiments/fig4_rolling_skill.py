# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 15:41:10 2026

@author: Ali Mehrabifard

Fig. 4: rolling 90-day PR-AUC through the test period for rolling ETAS and the
distributional forecast, The Geysers M>=2.5 and southern California M>=3.0, with each
tier's base rate.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HAZ = os.path.join(ROOT, "results", "hazard_daily")
FIGDIR = os.path.join(ROOT, "results", "figures")
os.makedirs(FIGDIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

C_ETAS = "#0072B2"    # blue
C_DIST = "#D55E00"    # vermillion
C_RC   = "#000000"    # ridgecrest marker
C_BAND = "#D55E00"

WINDOW_DAYS = 90
STEP_DAYS = 7


def rolling_prauc(df: pd.DataFrame, ycol: str, score_col: str,
                  window_days: int = WINDOW_DAYS, step_days: int = STEP_DAYS):
    """Sliding-window PR-AUC. Returns (centers, values, n_masked, n_windows)."""
    dates = df["date"].values
    y = df[ycol].values.astype(int)
    p = df[score_col].values.astype(float)
    start = pd.Timestamp(df["date"].min())
    end = pd.Timestamp(df["date"].max())

    centers, values = [], []
    n_masked = 0
    n_windows = 0
    cur = start
    while cur + pd.Timedelta(days=window_days) <= end + pd.Timedelta(days=1):
        lo = cur
        hi = cur + pd.Timedelta(days=window_days)
        m = (df["date"].values >= np.datetime64(lo)) & (df["date"].values < np.datetime64(hi))
        yy = y[m]
        pp = p[m]
        n_windows += 1
        center = lo + pd.Timedelta(days=window_days / 2.0)
        if yy.sum() == 0 or yy.sum() == len(yy):
            # no positives (or degenerate all-positive) -> PR-AUC undefined
            n_masked += 1
            centers.append(center)
            values.append(np.nan)
        else:
            values.append(float(average_precision_score(yy, pp)))
            centers.append(center)
        cur += pd.Timedelta(days=step_days)
    return np.array(centers), np.array(values), n_masked, n_windows


def _panel(ax, df, *, tier_label, ycol, name, mark_ridgecrest, note_post_2016,
           annotate_transient=False):
    c_etas, v_etas, nm_etas, nw = rolling_prauc(df, ycol, f"etas_monthly_p_ge_{ycol.split('_ge_')[1]}")
    c_dist, v_dist, nm_dist, _  = rolling_prauc(df, ycol, f"dist_p_ge_{ycol.split('_ge_')[1]}")

    ax.plot(c_etas, v_etas, "-", color=C_ETAS, linewidth=1.6, marker="o", markersize=2.5,
            label="Rolling ETAS (monthly refits)")
    ax.plot(c_dist, v_dist, "-", color=C_DIST, linewidth=1.6, marker="o", markersize=2.5,
            label="Distributional ML")

    n_pos_total = int(df[ycol].sum())
    base_rate = df[ycol].mean()
    ax.axhline(base_rate, color="gray", linestyle=":", linewidth=1.0,
               label=f"Test-period base rate ({base_rate:.3f})")

    if mark_ridgecrest:
        rc = pd.Timestamp("2019-07-04")
        ax.axvline(rc, color=C_RC, linestyle="-", linewidth=1.4, zorder=5,
                   label="Start of the Ridgecrest sequence, 2019-07-04")
        ax.axvspan(rc, df["date"].max() + pd.Timedelta(days=1), color=C_BAND, alpha=0.10,
                   lw=0, zorder=0, label="Ridgecrest aftershock window")

    if note_post_2016:
        ax.text(0.02, 0.96,
                "Whole test span falls after the approximate\n2016 change in injection regime",
                transform=ax.transAxes, ha="left", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.85))

    if annotate_transient:
        # Mark the brief ETAS peak: a single 90d-window excursion, not a
        # sustained recovery -- contrast with the months-long SoCal/Ridgecrest
        # elevation in the panel below.
        i_peak = int(np.nanargmax(v_etas))
        ax.annotate(
            f"Brief single-window ETAS peak\n({pd.Timestamp(c_etas[i_peak]).strftime('%Y-%m')}, PR-AUC "
            f"{v_etas[i_peak]:.2f}), not a sustained rise",
            xy=(c_etas[i_peak], v_etas[i_peak]), xytext=(0.40, 0.85),
            textcoords="axes fraction", fontsize=7.6, ha="left", va="top",
            arrowprops=dict(arrowstyle="->", color="0.3", lw=0.9),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.6", alpha=0.85))

    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("Rolling PR-AUC")
    ax.text(0.02, 0.04, f"{name}, {tier_label}", transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.5)
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    return dict(n_windows=nw, n_masked_etas=nm_etas, n_masked_dist=nm_dist,
               mean_etas=float(np.nanmean(v_etas)), mean_dist=float(np.nanmean(v_dist)),
               max_etas=float(np.nanmax(v_etas)), max_dist=float(np.nanmax(v_dist)))


def main():
    g = pd.read_parquet(os.path.join(HAZ, "predictions_test.parquet"))
    s = pd.read_parquet(os.path.join(HAZ, "socal_ml", "socal_predictions_test.parquet"))
    g["date"] = pd.to_datetime(g["date"])
    s["date"] = pd.to_datetime(s["date"])

    import json
    with open(os.path.join(HAZ, "gate2_crossover_slope.json")) as f:
        xover = json.load(f)
    print("Crossover slope check:", xover["slope"], "p_boot=", xover["p_boot"],
          "sig=", xover["slope_positive_sig"])

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.2), sharey=True)

    print("\n--- Geysers M>=2.5 rolling PR-AUC ---")
    stats_g = _panel(axes[0], g, tier_label="M≥2.5", ycol="y_ge_2p5",
                     name="The Geysers",
                     mark_ridgecrest=False, note_post_2016=True,
                     annotate_transient=True)
    print(stats_g)

    print("\n--- SoCal M>=3.0 rolling PR-AUC ---")
    stats_s = _panel(axes[1], s, tier_label="M≥3.0", ycol="y_ge_3p0",
                     name="Southern California",
                     mark_ridgecrest=True, note_post_2016=False)
    print(stats_s)

    axes[1].set_xlabel("Window center date")
    for ax in axes:
        ax.legend(loc="upper right" if ax is axes[0] else "upper left", fontsize=7.6, framealpha=0.9, ncol=1)

    fig.tight_layout()

    png_path = os.path.join(FIGDIR, "fig4_rolling_skill.png")
    pdf_path = os.path.join(FIGDIR, "fig4_rolling_skill.pdf")
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"\nSaved -> {png_path}\nSaved -> {pdf_path}")

    print("\n--- Masked-window summary ---")
    print(f"Geysers M>=2.5:  {stats_g['n_windows']} windows, "
          f"masked(ETAS)={stats_g['n_masked_etas']}, masked(dist)={stats_g['n_masked_dist']}")
    print(f"SoCal M>=3.0:    {stats_s['n_windows']} windows, "
          f"masked(ETAS)={stats_s['n_masked_etas']}, masked(dist)={stats_s['n_masked_dist']}")


if __name__ == "__main__":
    main()
