"""Short-window rolling references for the forecasting paper. Runs from config.yaml only."""
import argparse, json, os, sys
import numpy as np, pandas as pd, yaml
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from utils.references import attach_rolling
from utils.scoring import load_paper_scoring

ap = argparse.ArgumentParser(); ap.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
cfg_path = os.path.abspath(ap.parse_args().config)
cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
# paths in the config may be absolute or relative to the config file's folder (project_root) and to project_root (output_dir)
root = os.path.abspath(os.path.join(os.path.dirname(cfg_path), cfg["project_root"]))
cfg["output_dir"] = os.path.join(root, cfg["output_dir"]); os.makedirs(cfg["output_dir"], exist_ok=True)
S = load_paper_scoring(root)
rc = np.datetime64(cfg["ridgecrest_start"]); seal = np.datetime64(cfg["seal_last_date"])
rows = []
for cat, c in cfg["catalogs"].items():
    daily = pd.read_parquet(os.path.join(root, c["daily_table"]))
    if "split" in daily:
        daily = daily[~daily.split.isin(cfg.get("drop_splits", []))].reset_index(drop=True)
    preds = pd.read_parquet(os.path.join(root, c["predictions"]))
    for f in (daily, preds):
        assert pd.to_datetime(f["forecast_instant"]).dt.tz_localize(None).max() < seal, "seal: data after 2019"
    preds = attach_rolling(daily, preds, c["tiers"], cfg["windows"], S.tag)
    for m in c["tiers"]:   # rebuilt 90-day reference must equal the stored one
        a, b = preds[f"roll90x_p_ge_{S.tag(m)}"].values, preds[f"roll90_p_ge_{S.tag(m)}"].values
        assert np.allclose(a, b, equal_nan=True), f"{cat} {m}: rebuilt 90-day rate differs from stored"
    preds["forecast_instant"] = pd.to_datetime(preds["forecast_instant"]).dt.tz_localize(None)
    for sub in c["subsets"]:
        d = preds if sub != "without_RC" else preds[preds.forecast_instant.values.astype("datetime64[ns]") < rc]
        d = d.reset_index(drop=True); dts = d.forecast_instant.values
        for m in c["tiers"]:
            y = d[f"y_ge_{S.tag(m)}"].values.astype(int)
            if not (0 < y.sum() < len(y)):
                continue
            for lab, spec in c["models"].items():
                col = S.best_col(d, y, [t.format(t=S.tag(m)) for t in spec["select_best_of"]])
                if col is None:
                    continue
                for w in cfg["windows"]:
                    ref = S.clamp(d[f"roll{w}x_p_ge_{S.tag(m)}"].values)
                    seed = int(100 * m) + len(lab)
                    r = S.paired_boot(y, S.clamp(d[col].values), ref, dts, seed=seed)
                    from sklearn.metrics import average_precision_score as aps
                    rows.append(dict(catalog=cat, subset=sub, tier=m, n=len(y), n_pos=int(y.sum()), model=lab, model_col=col,
                                     reference=f"rolling {w}-day", pr_auc_model=round(aps(y, d[col].values), 4),
                                     pr_auc_reference=round(aps(y, ref), 4), **r))
df = pd.DataFrame(rows)
chk = cfg["reproduction_check"]
r0 = df[(df.catalog == chk["catalog"]) & (df.subset == chk["subset"]) & (df.tier == chk["tier"]) &
        (df.model == chk["model"]) & (df.reference == "rolling 90-day")].iloc[0]
ok = abs(r0.d_prauc - chk["d_prauc"]) < 1e-4 and np.allclose(r0.prauc_ci, chk["prauc_ci"], atol=1e-4)
print("REPRODUCTION CHECK", "PASS" if ok else "FAIL", r0.d_prauc, r0.prauc_ci)
df.to_csv(os.path.join(cfg["output_dir"], "short_window_results.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(df[["catalog", "subset", "tier", "n_pos", "model", "model_col", "reference", "pr_auc_model", "pr_auc_reference", "d_prauc", "prauc_ci", "d_logloss", "logloss_ci"]].to_string(index=False))
