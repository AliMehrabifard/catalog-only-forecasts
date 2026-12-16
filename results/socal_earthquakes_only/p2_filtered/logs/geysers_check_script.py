"""Throwaway: compare every Geysers value in the rerun outputs with the frozen files.
Usage: geysers_check.py <frozen results root> <rerun results root> [<rerun root> ...]"""
import json
import sys
from pathlib import Path

import pandas as pd


def geysers_rows_csv(root, rel, col="catalog"):
    df = pd.read_csv(Path(root) / rel)
    return df[df[col] == "Geysers"].reset_index(drop=True)


def main():
    frozen = sys.argv[1]
    for rerun in sys.argv[2:]:
        print(f"=== {rerun}")
        ok = True
        for rel, col in (("hazard_daily/gate2_c3_equivalence_bounds.csv", "catalog"), ("figures/T5_equivalence_bounds.csv", "Catalog"),
                    ("hazard_daily/short_window/short_window_results.csv", "catalog")):
            a, b = geysers_rows_csv(frozen, rel, col), geysers_rows_csv(rerun, rel, col)
            same = a.astype(str).equals(b.astype(str))
            ok &= same
            print(f"{rel}: {len(a)} Geysers rows frozen, {len(b)} rerun, identical as text: {same}")
            if not same:
                print(a.compare(b) if a.shape == b.shape else (a, b))
        # T5 markdown: Geysers lines
        rel = "figures/T5_equivalence_bounds.md"
        la = [l for l in (Path(frozen) / rel).read_text(encoding="utf-8").splitlines() if "Geysers" in l]
        lb = [l for l in (Path(rerun) / rel).read_text(encoding="utf-8").splitlines() if "Geysers" in l]
        print(f"{rel}: {len(la)} Geysers lines, identical: {la == lb}")
        ok &= la == lb
        # bounds JSON: Geysers entries
        rel = "hazard_daily/gate2_c3_equivalence_bounds.json"
        ja, jb = json.loads((Path(frozen) / rel).read_text()), json.loads((Path(rerun) / rel).read_text())
        def gey(j):
            return [x for x in j if x.get("catalog") == "Geysers"]
        same = gey(ja) == gey(jb)
        print(f"{rel}: Geysers entries identical: {same}")
        ok &= same
        # precursor JSON Geysers block
        rel = "precursor/precursor_test_stats.json"
        same = json.loads((Path(frozen) / rel).read_text())["Geysers"] == json.loads((Path(rerun) / rel).read_text())["Geysers"]
        print(f"{rel}: Geysers block identical: {same}")
        ok &= same
        # precursor composite curves: Geysers rows
        rel = "precursor/precursor_composite_curves.csv"
        ca, cb = pd.read_csv(Path(frozen) / rel), pd.read_csv(Path(rerun) / rel)
        catcol = [c for c in ca.columns if c.lower() in ("catalog", "cat")]
        if catcol:
            same = ca[ca[catcol[0]] == "Geysers"].reset_index(drop=True).equals(cb[cb[catcol[0]] == "Geysers"].reset_index(drop=True))
        else:
            gcols = [c for c in ca.columns if "eysers" in c]
            same = ca[gcols].equals(cb[gcols])
        print(f"{rel}: Geysers curves identical: {same}")
        ok &= same
        # scoring bug JSON: everything except the southern California fields
        rel = "hazard_daily/scoring_bug_reproduction.json"
        sa, sb = json.loads((Path(frozen) / rel).read_text()), json.loads((Path(rerun) / rel).read_text())
        for d in (sa, sb):
            d.pop("socal_test_days", None); d.pop("socal_no_event_days", None)
        print(f"{rel}: Geysers fields identical: {sa == sb}")
        ok &= sa == sb
        print("ALL GEYSERS VALUES IDENTICAL" if ok else "GEYSERS DIFFERENCES FOUND")


if __name__ == "__main__":
    main()
