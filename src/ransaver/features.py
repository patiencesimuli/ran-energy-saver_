"""Turning the hourly traffic into model inputs.

For a forecast h hours ahead, every input uses only traffic that is at least h hours old,
so the model never peeks at the future.
"""
import numpy as np
import pandas as pd

CATEGORICAL = {"hour_of_day": list(range(24)), "weekday": list(range(7)), "group": list(range(1, 11))}


def make_frame(df: pd.DataFrame, scale: pd.Series, horizon: int, lags, rolling) -> pd.DataFrame:
    """One row per square per target hour. 'y' is the scaled traffic to predict."""
    out = []
    for sq, g in df.groupby("square", sort=False):
        g = g.set_index("hour").sort_index()
        y = g["traffic"] / scale[sq]
        f = pd.DataFrame(index=g.index)
        f["square"] = sq
        f["group"] = int(g["group"].iloc[0])
        f["hour_of_day"] = g.index.hour
        f["weekday"] = g.index.day_of_week
        f["is_weekend"] = (g.index.day_of_week >= 5).astype(int)
        for lag in sorted(set(int(l) for l in lags if l >= horizon) | {horizon}):
            f[f"lag_{lag}"] = y.shift(lag)
        for w in rolling:
            f[f"roll_mean_{w}"] = y.shift(horizon).rolling(w, min_periods=max(1, w // 2)).mean()
        f["roll_std_24"] = y.shift(horizon).rolling(24, min_periods=12).std()
        f["y"] = y
        f["is_gap"] = g["is_gap"].values
        f["traffic"] = g["traffic"].values
        out.append(f.reset_index())
    frame = pd.concat(out, ignore_index=True)
    for c, levels in CATEGORICAL.items():
        frame[c] = pd.Categorical(frame[c], categories=levels)
    return frame


def feature_columns(frame: pd.DataFrame):
    skip = {"hour", "square", "y", "is_gap", "traffic"}
    return [c for c in frame.columns if c not in skip]


def usable(frame: pd.DataFrame) -> pd.Series:
    """Rows with a real target (not a filled-in gap) and full history."""
    lag_cols = [c for c in frame.columns if c.startswith("lag_")]
    return ~frame["is_gap"] & frame["y"].notna() & frame[lag_cols].notna().all(axis=1)
