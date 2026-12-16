# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 17:37:11 2026

@author: Ali Mehrabifard

Fig. 1: magnitude against time for The Geysers and southern California, with the
feature magnitude cut m0, the train/validation/test split, the Ridgecrest window and the
monthly event rate.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.loader import load_dataset
from src.data.daily_features import load_socal_catalog

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE = os.path.join(ROOT, "results", "cache")
FIGDIR = os.path.join(ROOT, "results", "figures")
os.makedirs(FIGDIR, exist_ok=True)

# publication-quality serif defaults
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Colorblind-safe palette (Okabe-Ito subset)
C_EVENTS   = "#4C4C4C"   # gray dots
C_TRAIN    = "#88CCEE"   # light blue
C_VAL      = "#DDCC77"   # light yellow-tan
C_TEST     = "#CC6677"   # light red-pink
C_M0       = "#332288"   # indigo (feature cut line)
C_REGIME   = "#D55E00"   # vermillion (regime markers)
C_RATE     = "#000000"   # monthly-rate line (secondary axis)

SPLIT_COLORS = {"train": C_TRAIN, "val": C_VAL, "test": C_TEST, "purged": "0.85"}
SPLIT_NAMES = {"train": "training", "val": "validation", "test": "test", "purged": "purged gap"}


def _split_spans(daily: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp, str]]:
    """Contiguous [start, end, split-label] spans in chronological order."""
    d = daily[["date", "split"]].sort_values("date").reset_index(drop=True)
    spans = []
    cur_split = d["split"].iloc[0]
    cur_start = d["date"].iloc[0]
    prev_date = d["date"].iloc[0]
    for i in range(1, len(d)):
        sp = d["split"].iloc[i]
        dt = d["date"].iloc[i]
        if sp != cur_split:
            spans.append((cur_start, prev_date, cur_split))
            cur_split = sp
            cur_start = dt
        prev_date = dt
    spans.append((cur_start, prev_date, cur_split))
    return spans


def _monthly_rate(cat: pd.DataFrame) -> pd.Series:
    s = cat.set_index("datetime")["mag"].resample("MS").count()
    return s


def _panel(ax, ax2, cat: pd.DataFrame, daily: pd.DataFrame, *, name: str,
           m0: float, regime_kind: str):
    t = cat["datetime"]
    m = cat["mag"]

    ax.scatter(t, m, s=3, alpha=0.15, color=C_EVENTS, linewidths=0, rasterized=True,
               label="_nolegend_", zorder=3)

    # --- split spans (background shading) -----------------------------------
    spans = _split_spans(daily)
    seen_labels = set()
    for start, end, sp in spans:
        lbl = SPLIT_NAMES.get(sp, sp) if sp not in seen_labels else "_nolegend_"
        seen_labels.add(sp)
        ax.axvspan(start, end + pd.Timedelta(days=1), color=SPLIT_COLORS.get(sp, "0.9"),
                   alpha=0.28, lw=0, zorder=0, label=lbl)

    # --- feature cut m0 -------------------------------------------------------
    ax.axhline(m0, color=C_M0, linestyle="--", linewidth=1.3, zorder=4,
               label=f"feature cut $m_0$={m0:g}")

    # --- regime markers -------------------------------------------------------
    if regime_kind == "geysers_2016":
        ax.axvspan(pd.Timestamp("2016-01-01"), pd.Timestamp("2017-01-01"),
                   color=C_REGIME, alpha=0.18, lw=0, zorder=1,
                   label="Reported 2016 change in injection\nregime (band spans calendar 2016)")
    elif regime_kind == "ridgecrest":
        rc = pd.Timestamp("2019-07-04")
        ax.axvline(rc, color=C_REGIME, linestyle="-", linewidth=1.6, zorder=5,
                   label="Start of the Ridgecrest\nsequence, 2019-07-04")

    # --- secondary axis: monthly event rate -----------------------------------
    rate = _monthly_rate(cat)
    ax2.plot(rate.index, rate.values, color=C_RATE, linewidth=0.9, alpha=0.75,
             zorder=6, label="monthly event rate")
    ax2.set_ylabel("Events per month", fontsize=9)
    ax2.tick_params(axis="y", labelsize=8)

    ax.set_ylabel("Magnitude")
    ax2.text(0.99, 0.97, f"{name}, {len(cat):,} events", transform=ax2.transAxes, ha="right", va="top",
            fontsize=9.5, zorder=7, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
    ax.set_ylim(bottom=min(cat["mag"].min(), m0) - 0.3)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", alpha=0.25, linewidth=0.5)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--shared-axes", action="store_true", help="same magnitude and rate ranges on both panels")
    ap.add_argument("--log-rate", action="store_true", help="logarithmic monthly-rate axis (with --shared-axes)")
    ap.add_argument("--log-rate-min", type=float, default=10.0, help="lower end of the logarithmic rate axis")
    ap.add_argument("--out-dir", default=FIGDIR, help="folder for the PNG and PDF (default: the archived figures folder)")
    args = ap.parse_args()
    print("Loading Geysers full catalog ...")
    geysers = load_dataset("Geysers", data_root=os.path.join(ROOT, "Data"))
    print("Loading SoCal full catalog ...")
    socal = load_socal_catalog(os.path.join(ROOT, "Data", "SoCal", "SCEDC_ComCat_2008_2019.csv"))

    geysers_daily = pd.read_parquet(os.path.join(CACHE, "daily_features_Geysers.parquet"))
    socal_daily = pd.read_parquet(os.path.join(CACHE, "daily_features_SoCal.parquet"))

    # --- small sanity checks --------------------------------------------------
    print("\n--- Verification checks ---")
    print(f"Geysers: {len(geysers):,} events, mag range [{geysers['mag'].min():.2f}, "
          f"{geysers['mag'].max():.2f}], span {geysers['datetime'].min()} -> {geysers['datetime'].max()}")
    print(f"SoCal:   {len(socal):,} events, mag range [{socal['mag'].min():.2f}, "
          f"{socal['mag'].max():.2f}], span {socal['datetime'].min()} -> {socal['datetime'].max()}")
    for name, d in [("Geysers", geysers_daily), ("SoCal", socal_daily)]:
        print(f"{name} daily split spans:")
        for start, end, sp in _split_spans(d):
            print(f"    {sp:7s}: {start.date()} -> {end.date()}  ({(end-start).days+1} cal. days)")
    n_after_2016 = (geysers["datetime"] >= "2016-01-01").sum()
    print(f"Geysers events on/after 2016-01-01: {n_after_2016:,} / {len(geysers):,}")
    n_rc = ((socal["datetime"] >= "2019-07-04") & (socal["datetime"] < "2019-08-15")).sum()
    print(f"SoCal events in Ridgecrest window (2019-07-04 -> 2019-08-15, ~6wk): {n_rc:,}")

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 7.4), sharex=False)
    ax2_top = axes[0].twinx()
    ax2_bot = axes[1].twinx()

    _panel(axes[0], ax2_top, geysers, geysers_daily, name="The Geysers",
           m0=0.5, regime_kind="geysers_2016")
    _panel(axes[1], ax2_bot, socal, socal_daily, name="Southern California",
           m0=2.0, regime_kind="ridgecrest")
    axes[1].set_xlabel("Year")
    if args.shared_axes:   # same magnitude range and same monthly-rate range on both panels (Ali, 15 Dec 2026)
        lo = min(a.get_ylim()[0] for a in axes); hi = max(a.get_ylim()[1] for a in axes)
        r_hi = max(a.get_ylim()[1] for a in (ax2_top, ax2_bot))
        for a in axes:
            a.set_ylim(lo, hi)
        for a in (ax2_top, ax2_bot):
            if args.log_rate:   # logarithmic rate axis, same range on both panels
                a.set_yscale("log"); a.set_ylim(args.log_rate_min, r_hi * 1.5)
            else:
                a.set_ylim(0, r_hi)
        print(f"shared magnitude axis {lo:.2f} to {hi:.2f}; shared rate axis "
              f"{args.log_rate_min if args.log_rate else 0} to {r_hi:,.0f} events per month, log scale: {args.log_rate}")

    # combined legend per panel (axis handles + twin handles), drawn on the twin axis so the
    # monthly-rate line passes behind it, not through it
    for ax, ax2 in [(axes[0], ax2_top), (axes[1], ax2_bot)]:
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        leg = ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.6, ncol=2,
                         framealpha=0.95, bbox_to_anchor=(0.0, 1.0))
        leg.set_zorder(10)

    fig.tight_layout()

    os.makedirs(args.out_dir, exist_ok=True)
    png_path = os.path.join(args.out_dir, "fig1_catalog_timeline.png")
    pdf_path = os.path.join(args.out_dir, "fig1_catalog_timeline.pdf")
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"\nSaved -> {png_path}\nSaved -> {pdf_path}")


if __name__ == "__main__":
    main()
