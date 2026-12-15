"""Rolling-rate references, built the same way as the paper's 90-day rate (run_gate2_socal.py / run_gate2_geysers.py)."""
import numpy as np
import pandas as pd


def rolling_rate(y, window, min_rows=None):
    """Mean of y over the previous `window` rows; expanding mean when fewer rows exist.
    The paper's 90-day loop used min_rows=10; for shorter windows min_rows defaults to the window."""
    min_rows = min(window, 10) if min_rows is None else min_rows
    y = np.asarray(y, float); out = np.full(len(y), np.nan)
    for i in range(len(y)):
        lo = max(0, i - window)
        if i - lo >= min_rows:
            out[i] = y[lo:i].mean()
        else:
            out[i] = y[:i].mean() if i > 0 else np.nan
    return out


def attach_rolling(daily, preds, tiers, windows, tag):
    """Add roll<N>_p_ge_<t> columns to preds, computed on the full daily table and mapped by forecast_instant."""
    full = daily.sort_values("forecast_instant").reset_index(drop=True)
    full["forecast_instant"] = pd.to_datetime(full["forecast_instant"]).dt.tz_localize(None)
    keys = pd.to_datetime(preds["forecast_instant"]).dt.tz_localize(None)
    for m in tiers:
        y = full[f"y_ge_{tag(m)}"].values
        for w in windows:
            col = f"roll{w}x_p_ge_{tag(m)}"
            full[col] = rolling_rate(y, w)
            preds[col] = full.set_index("forecast_instant").loc[keys, col].values
    return preds
