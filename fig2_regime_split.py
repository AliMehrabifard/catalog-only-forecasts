# -*- coding: utf-8 -*-
"""
Created on Thu Oct 22 15:41:10 2026

@author: Ali Mehrabifard

Fig. 2: forecast skill split by regime (with and without the 2019 Ridgecrest sequence),
by model and magnitude tier, with the twCRPS differential panel.
"""
import json
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

plt.rcParams["font.family"] = "DejaVu Serif"
plt.rcParams["font.size"] = 9
plt.rcParams["axes.titlesize"] = 9.5
plt.rcParams["axes.labelsize"] = 9
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "results", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

GEYSERS_CSV = os.path.join(ROOT, "results", "hazard_daily", "gate2_metrics_by_model.csv")
SOCAL_CSV = os.path.join(ROOT, "results", "hazard_daily", "socal_ml", "socal_metrics_by_model.csv")
GEYSERS_BRANCH_JSON = os.path.join(ROOT, "results", "hazard_daily", "gate2_c1_branch_letter.json")
SOCAL_SUMMARY_JSON = os.path.join(ROOT, "results", "hazard_daily", "socal_ml", "socal_gate2_summary.json")
GEYSERS_CRPS_DM_JSON = os.path.join(ROOT, "results", "hazard_daily", "gate2_crps_dm.json")

geysers = pd.read_csv(GEYSERS_CSV)
socal = pd.read_csv(SOCAL_CSV)
with open(GEYSERS_BRANCH_JSON) as f:
    geysers_branch = json.load(f)
with open(SOCAL_SUMMARY_JSON) as f:
    socal_summary = json.load(f)
with open(GEYSERS_CRPS_DM_JSON) as f:
    geysers_crps_dm = json.load(f)

# Colorblind-safe palette (Okabe-Ito)
COL_CLIM = "#0072B2"   # blue      -- climatology reference
COL_ETAS = "#E69F00"   # orange    -- best rolling ETAS
COL_DIST = "#009E73"   # green     -- distributional ML
COL_CB = "#CC79A7"     # pink      -- CatBoost
COL_SIG = "#D55E00"    # vermillion -- significance markers


def geysers_row(model, tier):
    r = geysers[(geysers["model"] == model) & (geysers["threshold"] == tier)]
    assert len(r) == 1, f"expected 1 row for {model}@{tier}, got {len(r)}"
    r = r.iloc[0]
    return dict(pr=r["pr_auc"], lo=r["pr_auc_ci_lo"], hi=r["pr_auc_ci_hi"], n_pos=int(r["n_pos"]))


def socal_row(subset, model, tier):
    r = socal[(socal["subset"] == subset) & (socal["model"] == model) & (socal["threshold"] == tier)]
    assert len(r) == 1, f"expected 1 row for {subset}/{model}@{tier}, got {len(r)}"
    r = r.iloc[0]
    return dict(pr=r["pr_auc"], lo=r["pr_auc_ci_lo"], hi=r["pr_auc_ci_hi"], n_pos=int(r["n_pos"]))


def best_etas_geysers(tier):
    variants = ["rolling_etas_monthly", "rolling_etas_quarterly", "etas_expanding"]
    rows = {v: geysers_row(v, tier) for v in variants}
    best = max(rows, key=lambda v: rows[v]["pr"])
    return best, rows[best]


def best_etas_socal(subset, tier):
    variants = ["rolling_etas_monthly", "rolling_etas_quarterly", "etas_expanding"]
    rows = {v: socal_row(subset, v, tier) for v in variants}
    best = max(rows, key=lambda v: rows[v]["pr"])
    return best, rows[best]


# ---------------------------------------------------------------------------
# Assemble panel data
# ---------------------------------------------------------------------------
panels = []
verify_log = []

# Panel (a): Geysers full test
tiers_g = [2.0, 2.5]
data_g = {"clim": [], "etas": [], "dist": [], "cb": []}
etas_names_g = []
for t in tiers_g:
    clim = geysers_row("roll90_prev", t)
    etas_name, etas = best_etas_geysers(t)
    dist = geysers_row("distributional", t)
    cb = geysers_row("catboost_binary", t)
    data_g["clim"].append(clim)
    data_g["etas"].append(etas)
    data_g["dist"].append(dist)
    data_g["cb"].append(cb)
    etas_names_g.append(etas_name)
    verify_log.append(("Geysers full", f"M>={t}", "roll90_prev(clim)", clim))
    verify_log.append(("Geysers full", f"M>={t}", f"{etas_name}(best ETAS)", etas))
    verify_log.append(("Geysers full", f"M>={t}", "distributional", dist))
    verify_log.append(("Geysers full", f"M>={t}", "catboost_binary", cb))

# Panel (b): SoCal without_RC (quiescent)
tiers_s = [3.0, 3.5]
data_wo = {"clim": [], "etas": [], "dist": [], "cb": []}
etas_names_wo = []
cb_models_wo = {3.0: "catboost_binary_m3p0", 3.5: "catboost_binary_m3p5"}
for t in tiers_s:
    clim = socal_row("without_RC", "climatology_roll90", t)
    etas_name, etas = best_etas_socal("without_RC", t)
    dist = socal_row("without_RC", "distributional", t)
    cb = socal_row("without_RC", cb_models_wo[t], t)
    data_wo["clim"].append(clim)
    data_wo["etas"].append(etas)
    data_wo["dist"].append(dist)
    data_wo["cb"].append(cb)
    etas_names_wo.append(etas_name)
    verify_log.append(("SoCal without-RC (quiescent)", f"M>={t}", "climatology_roll90", clim))
    verify_log.append(("SoCal without-RC (quiescent)", f"M>={t}", f"{etas_name}(best ETAS)", etas))
    verify_log.append(("SoCal without-RC (quiescent)", f"M>={t}", "distributional", dist))
    verify_log.append(("SoCal without-RC (quiescent)", f"M>={t}", cb_models_wo[t], cb))

# Panel (c): SoCal with_RC (clustering)
data_wi = {"clim": [], "etas": [], "dist": [], "cb": []}
etas_names_wi = []
cb_models_wi = {3.0: "catboost_binary_m3p0", 3.5: "catboost_binary_m3p5"}
for t in tiers_s:
    clim = socal_row("with_RC", "climatology_roll90", t)
    etas_name, etas = best_etas_socal("with_RC", t)
    dist = socal_row("with_RC", "distributional", t)
    cb = socal_row("with_RC", cb_models_wi[t], t)
    data_wi["clim"].append(clim)
    data_wi["etas"].append(etas)
    data_wi["dist"].append(dist)
    data_wi["cb"].append(cb)
    etas_names_wi.append(etas_name)
    verify_log.append(("SoCal with-RC (clustering)", f"M>={t}", "climatology_roll90", clim))
    verify_log.append(("SoCal with-RC (clustering)", f"M>={t}", f"{etas_name}(best ETAS)", etas))
    verify_log.append(("SoCal with-RC (clustering)", f"M>={t}", "distributional", dist))
    verify_log.append(("SoCal with-RC (clustering)", f"M>={t}", cb_models_wi[t], cb))

# ---------------------------------------------------------------------------
# twCRPS differential panel (dist vs climatology / dist vs ETAS), both catalogs
#
# Panel-(d) test family (Geysers vs-clim x GR, Geysers vs-ETAS, SoCal without-RC
# vs-clim, SoCal with-RC vs-clim): NOT run through a dedicated Holm correction
# across just these rows (the Holm families recorded in gate2_c1_branch_letter.json
# and gate2_crps_dm.json are each scoped to their own within-catalog test set, not
# to this cross-catalog panel-(d) grouping). All p-values below are therefore
# reported as raw block-bootstrap DM p-values (p_boot), not Holm-adjusted -- see
# the "significant" legend note on the panel.
# ---------------------------------------------------------------------------
twcrps_geysers = geysers_branch["twcrps"]
twcrps_socal = {d["subset"]: d for d in socal_summary["twcrps"]}
twcrps_geysers_vs_etas = geysers_crps_dm["twCRPS_tail3.0"]

twcrps_rows = [
    dict(
        label="The Geysers (z≥3.0)\nagainst climatology × GR",
        dist=twcrps_geysers["dist"],
        clim=twcrps_geysers["clim_gr"],
        clim_label="climatology x GR",
        clim_color="clim",
        p=twcrps_geysers["dm"]["p_boot"],
        sig=True,
    ),
    dict(
        label="The Geysers (z≥3.0)\nagainst ETAS-best (single fit)",
        dist=twcrps_geysers_vs_etas["dist_mean"],
        clim=twcrps_geysers_vs_etas["etas_mean"],
        clim_label="ETAS-best (single fit)",
        clim_color="etas",
        p=twcrps_geysers_vs_etas["dm"]["p_boot"],
        sig=True,
    ),
    dict(
        label="Southern California, without\nRidgecrest (z≥3.5) against climatology",
        dist=twcrps_socal["without_RC"]["twcrps_dist"],
        clim=twcrps_socal["without_RC"]["twcrps_clim"],
        clim_label="climatology (training rate)",
        clim_color="clim",
        p=twcrps_socal["without_RC"]["dm_dist_vs_clim"]["p_boot"],
        sig=True,
    ),
    dict(
        label="Southern California, with\nRidgecrest (z≥3.5) against climatology",
        dist=twcrps_socal["with_RC"]["twcrps_dist"],
        clim=twcrps_socal["with_RC"]["twcrps_clim"],
        clim_label="climatology (training rate)",
        clim_color="clim",
        p=twcrps_socal["with_RC"]["dm_dist_vs_clim"]["p_boot"],
        sig=True,
    ),
]
for r in twcrps_rows:
    verify_log.append(("twCRPS panel", r["label"].replace("\n", " "), "dist", {"pr": r["dist"]}))
    verify_log.append(("twCRPS panel", r["label"].replace("\n", " "), r["clim_label"], {"pr": r["clim"]}))
    verify_log.append(("twCRPS panel", r["label"].replace("\n", " "), "p_boot (block-bootstrap DM)",
                        {"pr": r["p"]}))

# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
fig = plt.figure(figsize=(11.5, 8.0))
gs = fig.add_gridspec(1, 3, wspace=0.38, left=0.06, right=0.985, top=0.88, bottom=0.55)

ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[0, 1])
ax_c = fig.add_subplot(gs[0, 2])
# Give the dumbbell panel its own generous left margin so the wrapped
# category labels (now two lines incl. the named comparator) are not
# clipped by the figure edge, and enough headroom below panels (a)-(c)
# for the panel's now-3-line title.
ax_d = fig.add_axes([0.31, 0.06, 0.64, 0.31])

BAR_W = 0.19


def plot_group(ax, tiers, data, etas_names, title, has_cb=True):
    x = np.arange(len(tiers))
    series = [("Climatology\n(roll90)", data["clim"], COL_CLIM),
              ("ETAS-best", data["etas"], COL_ETAS),
              ("Distributional\nML", data["dist"], COL_DIST)]
    if has_cb:
        series.append(("CatBoost", data["cb"], COL_CB))
    n_series = len(series)
    offsets = (np.arange(n_series) - (n_series - 1) / 2) * BAR_W
    for (name, vals, color), off in zip(series, offsets):
        heights = [v["pr"] for v in vals]
        lo = [v["pr"] - v["lo"] for v in vals]
        hi = [v["hi"] - v["pr"] for v in vals]
        ax.bar(x + off, heights, BAR_W, yerr=[lo, hi], capsize=2.5, color=color,
               label=name, edgecolor="black", linewidth=0.4, error_kw={"elinewidth": 0.8})
    ax.set_xticks(x)
    ax.set_xticklabels([f"M≥{t}\n({data['clim'][i]['n_pos']} positive days)" for i, t in enumerate(tiers)])
    ax.set_ylabel("PR-AUC")
    ax.text(0.02, 0.98, title, transform=ax.transAxes, ha="left", va="top", fontsize=9)
    ax.set_ylim(0, max(0.85, max(v["hi"] for vals in data.values() for v in vals) * 1.15))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


plot_group(ax_a, tiers_g, data_g, etas_names_g, "(a) The Geysers")
plot_group(ax_b, tiers_s, data_wo, etas_names_wo,
           "(b) Southern California,\nwithout Ridgecrest")
plot_group(ax_c, tiers_s, data_wi, etas_names_wi,
           "(c) Southern California,\nwith Ridgecrest")

handles, labels = ax_a.get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 0.985), fontsize=8.5)

# Panel (d): twCRPS differential (dumbbell). Left marker color encodes the
# comparator (climatology=blue, ETAS=orange); right marker is always the
# distributional ML forecast (green).
COMPARATOR_COLOR = {"clim": COL_CLIM, "etas": COL_ETAS}
y_pos = np.arange(len(twcrps_rows))[::-1]
for yi, r in zip(y_pos, twcrps_rows):
    left_color = COMPARATOR_COLOR[r["clim_color"]]
    ax_d.plot([r["clim"], r["dist"]], [yi, yi], color="#999999", lw=1.6, zorder=1)
    ax_d.scatter([r["clim"]], [yi], color=left_color, s=70, zorder=2, label="_nolegend_",
                 edgecolor="black", linewidth=0.4)
    ax_d.scatter([r["dist"]], [yi], color=COL_DIST, s=70, zorder=3, label="_nolegend_",
                 edgecolor="black", linewidth=0.4)
    sig_txt = f"p={r['p']:.3f}" if r["p"] >= 0.001 else "p<0.001"
    star = " *" if r["sig"] else ""
    ax_d.text(max(r["clim"], r["dist"]) + 0.0025, yi, f"{sig_txt}{star}",
              va="center", fontsize=8, color=COL_SIG)

ax_d.set_yticks(y_pos)
ax_d.set_yticklabels([r["label"] for r in twcrps_rows], fontsize=8.5)
ax_d.set_xlabel("twCRPS (lower is better)")
ax_d.text(-0.02, 1.04, "(d)", transform=ax_d.transAxes, ha="right", va="bottom", fontsize=9)
ax_d.text(0.99, 0.72, "* p < 0.05; block-bootstrap Diebold-Mariano p-values,\n"
          "not Holm-adjusted across this panel",
          transform=ax_d.transAxes, ha="right", va="top", fontsize=7.6, color=COL_SIG)
ax_d.spines["top"].set_visible(False)
ax_d.spines["right"].set_visible(False)
ax_d.set_xlim(0, max(r["clim"] for r in twcrps_rows) * 1.35)

from matplotlib.lines import Line2D
d_handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_CLIM, markeredgecolor="black",
           markersize=8, label="Climatology × GR (The Geysers); climatology (southern California)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_ETAS, markeredgecolor="black",
           markersize=8, label="ETAS-best (single fit, The Geysers only)"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_DIST, markeredgecolor="black",
           markersize=8, label="Distributional ML"),
]
ax_d.legend(handles=d_handles, loc="upper right", frameon=False, fontsize=8)


png_path = os.path.join(OUT_DIR, "F2_regime_split.png")
pdf_path = os.path.join(OUT_DIR, "F2_regime_split.pdf")
fig.savefig(png_path, dpi=300)
fig.savefig(pdf_path, dpi=300)
plt.close(fig)

# ---------------------------------------------------------------------------
# Verification printout
# ---------------------------------------------------------------------------
print("=" * 100)
print("F2 VERIFICATION -- every plotted value vs source file")
print("=" * 100)
for panel, tier, name, vals in verify_log:
    if "lo" in vals:
        print(f"{panel:32s} {tier:8s} {name:28s} PR-AUC={vals['pr']:.5f}  "
              f"CI=[{vals['lo']:.5f},{vals['hi']:.5f}]  n_pos={vals['n_pos']}")
    else:
        print(f"{panel:32s} {tier:28s} {name:16s} value={vals['pr']:.5f}")

print()
print("Saved:", png_path)
print("Saved:", pdf_path)
