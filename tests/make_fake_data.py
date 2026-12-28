#!/usr/bin/env python3
"""Makes realistic-looking fake data in the same format as prepare_data.py, for testing only.

    python tests/make_fake_data.py --data data_fake
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def daily_shape(hours, kind):
    h = hours.hour.values + hours.minute.values / 60
    night = 0.22 + 0.10 * np.cos((h - 3) / 24 * 2 * np.pi)
    work = np.exp(-((h - 11.5) ** 2) / 8) + 0.8 * np.exp(-((h - 16) ** 2) / 6)
    evening = np.exp(-((h - 21) ** 2) / 5)
    if kind == "business":
        return night + 1.0 * work + 0.35 * evening
    return night + 0.45 * work + 0.9 * evening


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data_fake"))
    ap.add_argument("--squares", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    hours = pd.date_range("2013-11-04", "2013-12-02", freq="h", inclusive="left")
    dow = hours.day_of_week.values
    gap_hours = set(pd.to_datetime(["2013-11-10 03:00", "2013-11-10 04:00", "2013-11-21 14:00", "2013-11-28 09:00"]))
    squares = np.sort(rng.choice(np.arange(1, 10001), args.squares, replace=False))
    rows = []
    for i, sq in enumerate(squares):
        group = i * 10 // args.squares + 1
        kind = "business" if rng.random() < 0.4 else "residential"
        level = 10 ** (1.2 + 0.32 * group + rng.normal(0, 0.05))
        shape = daily_shape(hours, kind)
        weekend = np.where(dow >= 5, 0.62 if kind == "business" else 0.95, 1.0)
        trend = 1 + 0.002 * np.arange(len(hours)) / 24
        noise = rng.lognormal(0, 0.06 + 0.25 / group, len(hours))
        traffic = level * shape * weekend * trend * noise
        spikes = rng.random(len(hours)) < 0.004
        traffic[spikes] *= rng.uniform(1.5, 2.5, spikes.sum())
        is_gap = np.array([h in gap_hours for h in hours])
        s = pd.Series(traffic, index=hours)
        s[is_gap] = np.nan
        s = s.interpolate(method="time", limit_direction="both")
        rows.append(pd.DataFrame({"hour": hours, "square": sq, "traffic": s.values, "is_gap": is_gap, "group": group}))
    df = pd.concat(rows, ignore_index=True)
    out = args.data / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "hourly_100_squares.parquet", index=False)
    print(f"Fake data: {len(df):,} rows, {df['square'].nunique()} squares -> {out / 'hourly_100_squares.parquet'}")


if __name__ == "__main__":
    main()
