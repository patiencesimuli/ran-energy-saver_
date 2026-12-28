"""How far off a forecast is."""
import numpy as np
import pandas as pd

NEAR_EMPTY = 0.05  # MAPE skips hours below 5% of that square's average hour


def scores(actual, forecast, avg_hour=None) -> dict:
    """MAE (traffic units), MAPE (% of real value, skipping near-empty hours) and WAPE (all misses as % of all traffic)."""
    a = np.asarray(actual, dtype=float)
    f = np.asarray(forecast, dtype=float)
    ok = ~(np.isnan(a) | np.isnan(f))
    a, f = a[ok], f[ok]
    err = np.abs(a - f)
    if avg_hour is None:
        keep = a > 0
    else:
        keep = a >= NEAR_EMPTY * np.asarray(avg_hour, dtype=float)[ok]
    return {
        "MAE": float(err.mean()) if len(err) else np.nan,
        "MAPE_pct": float((err[keep] / a[keep]).mean() * 100) if keep.any() else np.nan,
        "WAPE_pct": float(err.sum() / a.sum() * 100) if a.sum() > 0 else np.nan,
        "hours": int(len(a)),
    }


def per_square(df: pd.DataFrame, actual: str, forecast: str, scale: pd.Series) -> pd.DataFrame:
    rows = []
    for sq, g in df.groupby("square"):
        s = scores(g[actual], g[forecast], np.full(len(g), scale.get(sq, np.nan)))
        s["square"] = sq
        rows.append(s)
    return pd.DataFrame(rows)
