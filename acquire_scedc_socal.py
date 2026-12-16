# -*- coding: utf-8 -*-
"""
Created on Sat Jul 18 12:11:30 2026

@author: Ali Mehrabifard

Download the southern California catalog (2008 to 2019, M>=1.0) from the USGS ComCat
web service, merge the pieces, remove duplicates and run basic quality checks.

    python acquire_scedc_socal.py download   (fetch, merge, remove duplicates)
    python acquire_scedc_socal.py qc         (completeness and positive-day counts)
    python acquire_scedc_socal.py all
"""
#!/usr/bin/env python
# -*- coding: utf-8 -*-

import sys, os, time, csv, io, math
from datetime import datetime, timedelta
from urllib.request import urlopen, Request
from urllib.error import URLError, HTTPError

import numpy as np
import pandas as pd

# ---------------- config ----------------
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "Data", "SoCal")
CHUNKDIR = os.path.join(OUTDIR, "_chunks")
os.makedirs(CHUNKDIR, exist_ok=True)

BASE = "https://earthquake.usgs.gov/fdsnws/event/1/"
# SoCal bounding box (SCEDC authoritative region approximation)
LATMIN, LATMAX = 32.0, 37.0
LONMIN, LONMAX = -122.0, -114.0
MINMAG = 1.0
T_START = datetime(2008, 1, 1)
T_END   = datetime(2020, 1, 1)          # exclusive upper bound
MAX_PER_QUERY = 15000                    # stay safely under ComCat's 20000 cap
TIMEOUT = 120
RETRIES = 4
RAW_CSV   = os.path.join(OUTDIR, "SCEDC_ComCat_2008_2019_raw.csv")
CLEAN_CSV = os.path.join(OUTDIR, "SCEDC_ComCat_2008_2019.csv")
FAILED_CSV = os.path.join(OUTDIR, "failed_sources_SoCal.csv")
QC_MEMO   = os.path.join(OUTDIR, "SCEDC_QC_memo.md")

FAILURES = []   # (window, url, reason)


def _iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S")


def _fetch(url):
    last = None
    for attempt in range(RETRIES):
        try:
            req = Request(url, headers={"User-Agent": "ubc-eq-forecast-research/1.0"})
            with urlopen(req, timeout=TIMEOUT) as r:
                return r.read().decode("utf-8", errors="replace")
        except HTTPError as e:
            # 204 No Content -> empty window (valid); 400 usually = too many rows
            if e.code == 204:
                return ""
            last = "HTTP %s" % e.code
            if e.code == 400:
                return "__TOO_MANY__"
        except (URLError, TimeoutError) as e:
            last = str(e)
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(last or "unknown fetch error")


def _count(a, b):
    url = (BASE + "count?format=text&starttime=%s&endtime=%s&minmagnitude=%s"
           "&minlatitude=%s&maxlatitude=%s&minlongitude=%s&maxlongitude=%s"
           % (_iso(a), _iso(b), MINMAG, LATMIN, LATMAX, LONMIN, LONMAX))
    txt = _fetch(url)
    if txt in ("", "__TOO_MANY__"):
        return MAX_PER_QUERY + 1 if txt == "__TOO_MANY__" else 0
    try:
        return int(txt.strip())
    except ValueError:
        return MAX_PER_QUERY + 1


def _query_csv(a, b):
    url = (BASE + "query?format=csv&orderby=time-asc&starttime=%s&endtime=%s&minmagnitude=%s"
           "&minlatitude=%s&maxlatitude=%s&minlongitude=%s&maxlongitude=%s"
           % (_iso(a), _iso(b), MINMAG, LATMIN, LATMAX, LONMIN, LONMAX))
    return _fetch(url), url


def _chunk_path(a, b):
    return os.path.join(CHUNKDIR, "chunk_%s__%s.csv" % (
        a.strftime("%Y%m%d%H%M%S"), b.strftime("%Y%m%d%H%M%S")))


def _download_window(a, b, depth=0):
    """Recursively fetch [a,b); bisect if the window would exceed MAX_PER_QUERY."""
    cp = _chunk_path(a, b)
    if os.path.exists(cp):
        return  # resume: already have this leaf
    n = _count(a, b)
    if n == 0:
        open(cp, "w").close()  # empty marker so we don't re-count
        return
    if n > MAX_PER_QUERY and (b - a) > timedelta(hours=1):
        mid = a + (b - a) / 2
        _download_window(a, mid, depth + 1)
        _download_window(mid, b, depth + 1)
        return
    txt, url = _query_csv(a, b)
    if txt == "__TOO_MANY__":
        if (b - a) > timedelta(minutes=1):
            mid = a + (b - a) / 2
            _download_window(a, mid, depth + 1)
            _download_window(mid, b, depth + 1)
            return
        FAILURES.append((("%s..%s" % (_iso(a), _iso(b))), url, "too many events in <1min window"))
        return
    with open(cp, "w", encoding="utf-8", newline="") as f:
        f.write(txt)
    time.sleep(0.25)  # be polite to ComCat


def download():
    print("[download] SoCal ComCat %s..%s  M>=%s  box lat[%s,%s] lon[%s,%s]"
          % (_iso(T_START), _iso(T_END), MINMAG, LATMIN, LATMAX, LONMIN, LONMAX))
    # top-level monthly windows, each recursively split as needed
    a = T_START
    months = []
    while a < T_END:
        # next month boundary
        y, m = a.year + (a.month // 12), (a.month % 12) + 1
        b = min(datetime(y, m, 1), T_END)
        months.append((a, b))
        a = b
    for i, (a, b) in enumerate(months):
        try:
            _download_window(a, b)
        except Exception as e:
            FAILURES.append((("%s..%s" % (_iso(a), _iso(b))), "month", str(e)))
        if (i + 1) % 12 == 0:
            print("  ... through %s (%d/%d months)" % (b.strftime("%Y-%m"), i + 1, len(months)))
    _merge()


def _merge():
    frames = []
    header = None
    for fn in sorted(os.listdir(CHUNKDIR)):
        p = os.path.join(CHUNKDIR, fn)
        if os.path.getsize(p) == 0:
            continue
        try:
            df = pd.read_csv(p)
            if len(df):
                frames.append(df)
        except Exception as e:
            FAILURES.append((fn, "parse", str(e)))
    if not frames:
        print("[merge] NO DATA fetched.")
        _write_failures()
        return
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(RAW_CSV, index=False)
    # dedupe by event id
    idcol = "id" if "id" in raw.columns else raw.columns[-1]
    clean = raw.drop_duplicates(subset=[idcol]).copy()
    # harmonize
    clean["time"] = pd.to_datetime(clean["time"], utc=True, errors="coerce")
    clean = clean.dropna(subset=["time", "mag"]).sort_values("time").reset_index(drop=True)
    clean.to_csv(CLEAN_CSV, index=False)
    print("[merge] raw=%d  clean/deduped=%d  -> %s" % (len(raw), len(clean), CLEAN_CSV))
    _write_failures()


def _write_failures():
    with open(FAILED_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window", "url_or_stage", "error_reason"])
        for row in FAILURES:
            w.writerow(row)
    print("[failures] %d logged -> %s" % (len(FAILURES), FAILED_CSV))


def _maxc_mc(mags, bin_w=0.1):
    """Maximum-curvature Mc + small offset (Wiemer & Wyss 2000)."""
    mags = mags[np.isfinite(mags)]
    if len(mags) < 50:
        return float("nan")
    bins = np.arange(np.floor(mags.min() * 10) / 10, np.ceil(mags.max() * 10) / 10 + bin_w, bin_w)
    hist, edges = np.histogram(mags, bins=bins)
    if hist.sum() == 0:
        return float("nan")
    mc = edges[np.argmax(hist)] + 0.2
    return round(float(mc), 2)


def qc(memo_path=QC_MEMO, earthquakes_only=True):
    """Quality memo for the clean catalog. earthquakes_only keeps ComCat type "earthquake" only,
    with the same filter as the loader (src.data.daily_features.keep_earthquakes)."""
    if not os.path.exists(CLEAN_CSV):
        print("[qc] clean catalog missing; run download first.")
        return
    df = pd.read_csv(CLEAN_CSV)
    if earthquakes_only:
        from src.data.daily_features import keep_earthquakes
        df = keep_earthquakes(df)
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time", "mag"]).sort_values("time")
    mags = df["mag"].to_numpy(dtype=float)
    n = len(df)
    span_days = (df["time"].max() - df["time"].min()).total_seconds() / 86400.0
    mc = _maxc_mc(mags)

    # daily max-magnitude series (UTC calendar day)
    day = df["time"].dt.tz_convert("UTC").dt.floor("D")
    daily_max = df.assign(day=day).groupby("day")["mag"].max()
    full_days = pd.date_range(daily_max.index.min(), daily_max.index.max(), freq="D", tz="UTC")
    daily_max = daily_max.reindex(full_days)  # NaN = day with no M>=1 event
    ndays = len(daily_max)

    # chronological 70/15/15 split on days
    i70 = int(ndays * 0.70); i85 = int(ndays * 0.85)
    splits = {"train": daily_max.iloc[:i70], "val": daily_max.iloc[i70:i85], "test": daily_max.iloc[i85:]}

    thresholds = [3.0, 3.5, 4.0, 4.5, 5.0]
    lines = []
    lines.append("# SCEDC / ComCat SoCal natural catalog - QC memo (P1, Gate-1 input)\n")
    lines.append("**Generated:** %s  \n" % datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"))
    lines.append("**Source:** USGS ComCat FDSN event service. Box lat[%s,%s] lon[%s,%s], M>=%s, %s..%s.\n"
                 % (LATMIN, LATMAX, LONMIN, LONMAX, MINMAG, T_START.date(), (T_END - timedelta(days=1)).date()))
    lines.append("\n## Catalog summary\n")
    lines.append("- Events (clean, deduped): **%d**\n" % n)
    lines.append("- Time span: %s to %s (%.0f days, %.1f yr)\n"
                 % (df["time"].min().date(), df["time"].max().date(), span_days, span_days / 365.25))
    lines.append("- Magnitude range: %.2f to %.2f\n" % (np.nanmin(mags), np.nanmax(mags)))
    lines.append("- Estimated Mc (max-curvature +0.2): **%.2f**\n" % mc)
    lines.append("- Calendar days spanned: %d (days with >=1 M>=%s event: %d)\n"
                 % (ndays, MINMAG, int(daily_max.notna().sum())))
    magtypes = df["magType"].value_counts().head(8) if "magType" in df.columns else pd.Series(dtype=int)
    if len(magtypes):
        lines.append("- Magnitude types: %s\n" % ", ".join("%s=%d" % (k, v) for k, v in magtypes.items()))

    lines.append("\n## Daily exceedance positive-day budget  (target M* >= Mc+1.5 = %.1f)\n" % (mc + 1.5))
    lines.append("Rule: confirmatory needs >=300 total positive days AND >=45 in test; else exploratory.\n\n")
    lines.append("| M* | total pos-days | train | val | test | status |\n")
    lines.append("|----|----|----|----|----|----|\n")
    for thr in thresholds:
        tot = int((daily_max >= thr).sum())
        tr = int((splits["train"] >= thr).sum())
        va = int((splits["val"] >= thr).sum())
        te = int((splits["test"] >= thr).sum())
        status = "confirmatory" if (tot >= 300 and te >= 45) else "exploratory"
        lines.append("| %.1f | %d | %d | %d | %d | %s |\n" % (thr, tot, tr, va, te, status))

    # Ridgecrest check
    rc = daily_max[(daily_max.index >= "2019-07-01") & (daily_max.index <= "2019-07-31")]
    lines.append("\n## Ridgecrest (Jul 2019) presence in test window\n")
    lines.append("- Max daily magnitude in Jul 2019: **%.2f** (M7.1 mainshock expected ~2019-07-06)\n"
                 % (rc.max() if len(rc) and rc.notna().any() else float("nan")))
    lines.append("- Test window covers: %s to %s\n"
                 % (splits["test"].index.min().date(), splits["test"].index.max().date()))
    intest = "YES" if (splits["test"].index.min() <= pd.Timestamp("2019-07-06", tz="UTC")) else "NO"
    lines.append("- Ridgecrest falls inside chronological test split: **%s**\n" % intest)

    lines.append("\n## Gate-1 read\n")
    conf = [thr for thr in thresholds if (daily_max >= thr).sum() >= 300 and (splits["test"] >= thr).sum() >= 45]
    lines.append("- Confirmatory thresholds available: **%s**\n"
                 % (", ".join("M>=%.1f" % t for t in conf) if conf else "NONE - headline must drop to the best exploratory threshold"))
    lines.append("- Suggested headline threshold: **M>=%.1f**\n"
                 % (conf[-1] if conf else (max(thresholds, key=lambda t: (daily_max >= t).sum()))))

    with open(memo_path, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print("[qc] wrote %s" % memo_path)
    print("".join(lines))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("download", "all"):
        download()
    if mode in ("qc", "all"):
        qc()
