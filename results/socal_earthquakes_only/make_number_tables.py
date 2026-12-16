"""Side-by-side tables of every southern California result for NUMBER_CHANGES.md.

Reads the same result files from three result roots, each laid out like results/:
the frozen results, the eq_forecast_p2 rerun on the unfiltered catalog and the
eq_forecast_p2 rerun on the earthquakes-only catalog. Writes one markdown file of
tables. Nothing is computed beyond rounding and the relative changes the paper
quotes as percentages.

Usage:
    python make_number_tables.py --frozen <root> --unfiltered <root> --filtered <root> --out <file.md>
"""
import argparse
import json
from pathlib import Path

import pandas as pd

METRICS = "hazard_daily/socal_ml/socal_metrics_by_model.csv"
SUMMARY = "hazard_daily/socal_ml/socal_gate2_summary.json"
CONTROL = "hazard_daily/socal_control/socal_control_results.json"
BOUNDS = "hazard_daily/gate2_c3_equivalence_bounds.csv"
SHORT = "hazard_daily/short_window/short_window_results.csv"
PRECURSOR = "precursor/precursor_test_stats.json"
SCORING_BUG = "hazard_daily/scoring_bug_reproduction.json"

VERSIONS = ("frozen", "unfiltered", "filtered")

MODEL_NAMES = {
    "climatology_static": "Climatology (training rate)",
    "climatology_roll90": "Rolling 90-day climatology (roll90)",
    "poisson_gr": "Poisson-GR",
    "seismogenic_index": "Constant-rate GR",
    "rolling_etas_monthly": "ETAS (monthly)",
    "rolling_etas_quarterly": "ETAS (quarterly)",
    "etas_expanding": "ETAS (single fit)",
    "distributional": "Distributional ML",
    "catboost_binary": "CatBoost (binary)",
}


def cell(vals, fmt):
    """'a / b / c', with the cell marked when the filtered value differs from frozen."""
    txt = [("–" if v is None else format(v, fmt)) for v in vals]
    mark = "" if txt[0] == txt[2] else " **changed**"
    return " / ".join(txt) + mark


def load(roots):
    out = {}
    for v, r in roots.items():
        r = Path(r)
        out[v] = dict(
            metrics=pd.read_csv(r / METRICS),
            summary=json.loads((r / SUMMARY).read_text()),
            control=json.loads((r / CONTROL).read_text()),
            bounds=pd.read_csv(r / BOUNDS),
            short=pd.read_csv(r / SHORT),
            precursor=json.loads((r / PRECURSOR).read_text()),
            scoring_bug=json.loads((r / SCORING_BUG).read_text()),
        )
    return out


def model_label(model):
    for key, name in MODEL_NAMES.items():
        if model.startswith(key):
            return name
    return model


def table_metrics(d):
    rows = ["| Regime | Tier | Model | n positive | PR-AUC | PR-AUC 95% CI | ROC AUC | Log-loss | Brier | ECE |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    m = {v: d[v]["metrics"].set_index(["subset", "threshold", "model"]) for v in VERSIONS}
    for key in m["frozen"].index:
        g = [m[v].loc[key] if key in m[v].index else None for v in VERSIONS]
        get = lambda col: [None if x is None else float(x[col]) for x in g]
        ci = [None if x is None else f"[{x['pr_auc_ci_lo']:.3f}, {x['pr_auc_ci_hi']:.3f}]" for x in g]
        ci_cell = " / ".join(ci) + ("" if ci[0] == ci[2] else " **changed**")
        regime = "Quiescent" if key[0] == "without_RC" else "Clustering"
        rows.append(f"| {regime} | M≥{key[1]} | {model_label(key[2])} (`{key[2]}`) | "
                    f"{cell(get('n_pos'), '.0f')} | {cell(get('pr_auc'), '.3f')} | {ci_cell} | "
                    f"{cell(get('roc_auc'), '.3f')} | {cell(get('log_loss'), '.3f')} | "
                    f"{cell(get('brier'), '.4f')} | {cell(get('ece'), '.3f')} |")
    return rows


def table_control(d):
    rows = ["| Subset | Tier | Quantity | Frozen / unfiltered / filtered |", "|---|---|---|---|"]
    for subset in ("without_RC", "with_RC"):
        for tier in ("3.0", "3.5", "4.0"):
            g = [d[v]["control"].get(subset, {}).get(tier) for v in VERSIONS]
            if g[0] is None:
                continue
            q = {
                "positive days": (lambda x: x["npos"], ".0f"),
                "ROC AUC (ETAS)": (lambda x: x["auc"], ".3f"),
                "PR-AUC ETAS": (lambda x: x["prauc_etas"]["point"], ".3f"),
                "PR-AUC training rate": (lambda x: x["prauc_clim_static"]["point"], ".3f"),
                "PR-AUC roll90": (lambda x: x["prauc_clim_roll90"]["point"], ".3f"),
                "log-loss ETAS": (lambda x: x["ll_etas"], ".3f"),
                "log-loss training rate": (lambda x: x["ll_clim_static"], ".3f"),
                "log-loss roll90": (lambda x: x["ll_clim_roll90"], ".3f"),
                "DM p (bootstrap), ETAS vs training rate": (lambda x: x["dm_vs_static"]["p_boot"], ".3f"),
                "DM p (bootstrap), ETAS vs roll90": (lambda x: x["dm_vs_roll90"]["p_boot"], ".3f"),
                "ETAS log-loss higher than training rate (1 = yes)": (lambda x: float(not x["dm_vs_static"]["a_better"]), ".0f"),
                "reliability curve increasing (1 = yes)": (lambda x: float(x["reliability_monotone"]), ".0f"),
            }
            for name, (f, fmt) in q.items():
                rows.append(f"| {subset} | M≥{tier} | {name} | {cell([f(x) for x in g], fmt)} |")
    for name, f, fmt in (("number of monthly refits", lambda c: c["n_refits"], ".0f"),
                         ("lowest refit b-value", lambda c: c["b_range"][0], ".3f"),
                         ("highest refit b-value", lambda c: c["b_range"][1], ".3f"),
                         ("control passes, without Ridgecrest, M≥3.0 (1 = yes)", lambda c: float(c["PASS_without_RC_M3.0"]), ".0f")):
        rows.append(f"| – | – | {name} | {cell([f(d[v]['control']) for v in VERSIONS], fmt)} |")
    return rows


def table_head_to_head(d):
    rows = ["| Subset | Tier | Quantity | Frozen / unfiltered / filtered |", "|---|---|---|---|"]
    for i, h0 in enumerate(d["frozen"]["summary"]["head_to_head"]):
        g = [d[v]["summary"]["head_to_head"][i] for v in VERSIONS]
        assert all(x["subset"] == h0["subset"] and x["threshold"] == h0["threshold"] for x in g)
        tag = (h0["subset"], h0["threshold"])
        rows.append(f"| {tag[0]} | M≥{tag[1]} | ML model | {' / '.join(x['ml_model'] for x in g)} |")
        rows.append(f"| {tag[0]} | M≥{tag[1]} | ETAS model compared | {' / '.join(x['etas_model'] for x in g)} |")
        for name, f, fmt in (
                ("PR-AUC ML", lambda x: x["pr_auc_ml"], ".3f"),
                ("PR-AUC roll90", lambda x: x["pr_auc_clim"], ".3f"),
                ("Δ PR-AUC ML − roll90", lambda x: x["pr_diff_ml_minus_clim"], "+.3f"),
                ("Δ PR-AUC 95% CI, lower", lambda x: x["pr_diff_ci"][0], "+.3f"),
                ("Δ PR-AUC 95% CI, upper", lambda x: x["pr_diff_ci"][1], "+.3f"),
                ("log-loss ML", lambda x: x["ll_ml"], ".3f"),
                ("log-loss roll90", lambda x: x["ll_clim"], ".3f"),
                ("DM p (bootstrap), log-loss ML vs roll90", lambda x: x["dm_ll_ml_vs_clim"]["p_boot"], ".3f"),
                ("DM p (bootstrap), Brier ML vs roll90", lambda x: x["dm_brier_ml_vs_clim"]["p_boot"], ".3f"),
                ("PR-AUC ETAS", lambda x: x["pr_auc_etas"], ".3f"),
                ("DM p (bootstrap), log-loss ML vs ETAS", lambda x: x["dm_ll_ml_vs_etas"]["p_boot"], ".3f")):
            rows.append(f"| {tag[0]} | M≥{tag[1]} | {name} | {cell([f(x) for x in g], fmt)} |")
    return rows


def table_twcrps(d):
    rows = ["| Subset | Quantity | Frozen / unfiltered / filtered |", "|---|---|---|"]
    for i, t0 in enumerate(d["frozen"]["summary"]["twcrps"]):
        g = [d[v]["summary"]["twcrps"][i] for v in VERSIONS]
        s = t0["subset"]
        rows.append(f"| {s} | ETAS-best variant by twCRPS | {' / '.join(x['best_etas_variant'] for x in g)} |")
        for name, f, fmt in (
                ("twCRPS (z≥3.5) distributional", lambda x: x["twcrps_dist"], ".4f"),
                ("twCRPS (z≥3.5) climatology", lambda x: x["twcrps_clim"], ".4f"),
                ("twCRPS (z≥3.5) ETAS-best", lambda x: x["twcrps_etas"], ".4f"),
                ("Δ distributional − climatology", lambda x: x["dm_dist_vs_clim"]["mean_diff"], "+.4f"),
                ("p (bootstrap), distributional vs climatology", lambda x: x["dm_dist_vs_clim"]["p_boot"], ".3f"),
                ("Δ distributional − ETAS-best", lambda x: x["dm_dist_vs_etas"]["mean_diff"], "+.4f"),
                ("p (bootstrap), distributional vs ETAS-best", lambda x: x["dm_dist_vs_etas"]["p_boot"], ".3f"),
                ("CRPS distributional", lambda x: x["crps_dist"], ".4f"),
                ("CRPS climatology", lambda x: x["crps_clim"], ".4f")):
            rows.append(f"| {s} | {name} | {cell([f(x) for x in g], fmt)} |")
    return rows


def table_bounds(d):
    rows = ["| Catalog | Subset | Tier | Model | Column used | Δ PR-AUC | PR-AUC CI | Δ log-loss | log-loss CI |",
            "|---|---|---|---|---|---|---|---|---|"]
    b = {v: d[v]["bounds"].set_index(["catalog", "subset", "tier", "model"]) for v in VERSIONS}
    for key in b["frozen"].index:
        g = [b[v].loc[key] for v in VERSIONS]
        j = lambda col: " / ".join(str(x[col]) for x in g) + ("" if str(g[0][col]) == str(g[2][col]) else " **changed**")
        rows.append(f"| {key[0]} | {key[1]} | M≥{key[2]} | {key[3]} | {j('model_col')} | {j('d_prauc')} | "
                    f"{j('prauc_ci')} | {j('d_logloss')} | {j('logloss_ci')} |")
    return rows


def table_upper_limits(d):
    """The paper's 'gives up at most about 12%': upper PR-AUC limit over roll90 divided by roll90's PR-AUC."""
    rows = ["| Tier | Quantity | Frozen / unfiltered / filtered |", "|---|---|---|"]
    for tier, roll_model in ((3.0, "climatology_roll90"), (3.5, "climatology_roll90")):
        ups, rels = [], []
        for v in VERSIONS:
            b = d[v]["bounds"]
            r = b[(b.catalog == "SoCal") & (b.subset == "without_RC") & (b.tier == tier) & (b.model == "ML-best")].iloc[0]
            up = float(r["prauc_ci"].strip("[] ").split(",")[1])
            m = d[v]["metrics"]
            roll = float(m[(m.subset == "without_RC") & (m.threshold == tier) & (m.model == roll_model)].pr_auc.iloc[0])
            ups.append(up)
            rels.append(100 * up / roll)
        rows.append(f"| M≥{tier} | upper 95% limit of ML-best minus roll90, PR-AUC | {cell(ups, '+.4f')} |")
        rows.append(f"| M≥{tier} | that limit as a percentage of roll90's PR-AUC | {cell(rels, '.1f')} |")
    return rows


def table_short(d):
    rows = ["| Subset | Tier | Model | Column | Reference | Model PR-AUC | Reference PR-AUC | Δ | Δ CI | Relative Δ (%) | Relative CI (%) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    keycols = ["catalog", "subset", "tier", "model", "reference"]
    s = {v: d[v]["short"].set_index(keycols) for v in VERSIONS}
    cols = list(d["frozen"]["short"].columns)
    for key in s["frozen"].index:
        if key[0] != "SoCal":
            continue
        g = [s[v].loc[key] for v in VERSIONS]
        col_model = ["model_col"]
        mc = " / ".join(str(x[col_model[0]]) for x in g) if col_model else ""
        mp = cell([float(x["pr_auc_model"]) for x in g], ".3f")
        rp = cell([float(x["pr_auc_reference"]) for x in g], ".3f")
        dd = cell([float(x["d_prauc"]) for x in g], "+.4f")
        ci = [str(x["prauc_ci"]) for x in g]
        cis = " / ".join(ci) + ("" if ci[0] == ci[2] else " **changed**")
        rel = cell([100 * float(x["d_prauc"]) / float(x["pr_auc_reference"]) for x in g], "+.0f")
        relci = []
        for x in g:
            lo, hi = [float(t) for t in str(x["prauc_ci"]).strip("[] ").split(",")]
            ref = float(x["pr_auc_reference"])
            relci.append(f"[{100 * lo / ref:+.0f}, {100 * hi / ref:+.0f}]")
        relcis = " / ".join(relci) + ("" if relci[0] == relci[2] else " **changed**")
        rows.append(f"| {key[1]} | M≥{key[2]} | {key[3]} | {mc} | {key[4]} | {mp} | {rp} | {dd} | {cis} | {rel} | {relcis} |")
    return rows


def table_precursor(d):
    rows = ["| Quantity | Frozen / unfiltered / filtered |", "|---|---|"]
    g = [d[v]["precursor"]["SoCal"] for v in VERSIONS]
    for name, f, fmt in (
            ("large-event days (raw)", lambda x: x["n_events_raw"], ".0f"),
            ("events after collapsing runs", lambda x: x["n_events_collapsed"], ".0f"),
            ("epochs used in the test", lambda x: x["n_epochs_used_in_test"], ".0f"),
            ("epochs dropped (baseline undefined)", lambda x: x["n_epochs_dropped_baseline_nan"], ".0f"),
            ("mean anomaly, days −7 to −1", lambda x: x["pre_window_mean_anomaly"], "+.3f"),
            ("null mean", lambda x: x["null_mean"], "+.3f"),
            ("null standard deviation", lambda x: x["null_std"], ".3f"),
            ("one-sided p", lambda x: x["one_sided_p_observed_le_null"], ".3f"),
            ("fraction of epochs with a negative anomaly", lambda x: x["frac_epochs_dropping"], ".3f"),
            ("days in the cache", lambda x: x["nan_audit"]["n_days_total"], ".0f"),
            ("days with |proxy| > 10", lambda x: x["nan_audit"]["n_extreme_abs_gt_10_finite_but_not_dropped"], ".0f"),
            ("missing prev_max_mag", lambda x: x["nan_audit"]["other_columns_with_nan"].get("prev_max_mag", 0), ".0f"),
            ("missing prev_mean_dt", lambda x: x["nan_audit"]["other_columns_with_nan"].get("prev_mean_dt", 0), ".0f")):
        rows.append(f"| {name} | {cell([f(x) for x in g], fmt)} |")
    gb = [d[v]["scoring_bug"] for v in VERSIONS]
    rows.append(f"| southern California test days without events (scoring-bug file) | "
                f"{cell([x['socal_no_event_days'] for x in gb], '.0f')} of {cell([x['socal_test_days'] for x in gb], '.0f')} |")
    return rows


def main():
    ap = argparse.ArgumentParser()
    for v in VERSIONS:
        ap.add_argument(f"--{v}", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    roots = {v: getattr(a, v) for v in VERSIONS}
    d = load(roots)
    parts = ["# Southern California results: frozen / eq_forecast_p2 unfiltered / eq_forecast_p2 earthquakes only", "",
             "Generated by make_number_tables.py. Each cell reads frozen / unfiltered / filtered. "
             "**changed** marks a cell whose filtered value, at the precision shown, differs from the frozen value.", ""]
    parts += [f"Result roots: frozen `{roots['frozen']}`; unfiltered `{roots['unfiltered']}`; filtered `{roots['filtered']}`.", ""]
    for title, fn, src in (
            ("Metrics by model (Table 2b, Tables S5.6 to S5.11)", table_metrics, METRICS),
            ("Original positive control, alpha fitted freely (Section 5.2, S1.6, S2.7, S5.3)", table_control, CONTROL),
            ("Head-to-head tests (Table 3, Section 5.2)", table_head_to_head, SUMMARY),
            ("Distributional scores (Table 4, Section 5.4, S1.6)", table_twcrps, SUMMARY),
            ("Differences from roll90 (Table 5, Sections 5.2 to 5.4)", table_bounds, BOUNDS),
            ("Upper confidence limits (Abstract, Section 5.3, Conclusions)", table_upper_limits, f"{BOUNDS} and {METRICS}"),
            ("Rolling 7-day and 30-day references (Section 5.3, Conclusions)", table_short, SHORT),
            ("Precursor test (Section 5.4, S4.2, Table S4.1) and days without events (S3.2)", table_precursor, f"{PRECURSOR} and {SCORING_BUG}")):
        parts += [f"## {title}", "", f"Source file in each root: `{src}`", ""] + fn(d) + [""]
    Path(a.out).write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
