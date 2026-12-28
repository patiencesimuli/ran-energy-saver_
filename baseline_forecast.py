#!/usr/bin/env python3
"""
Baseline forecast: "next week will look like last week".

What it does, in plain words:
  1. Splits the hours by time: the last 2 weeks are the TEST weeks, everything before is TRAIN.
     (Later, your ML model learns only from TRAIN and is graded on TEST, the same way.)
  2. Guesses each test hour with the SAME HOUR, ONE WEEK EARLIER, in the same square.
     Example: the guess for Tuesday 26 Nov at 18:00 is what happened on Tuesday 19 Nov at 18:00.
  3. Grades the guesses for every square:
       MAE  = on average, how far off the guess is (in the dataset's traffic units)
       MAPE = on average, how far off the guess is, in % of the real value
              (skips almost-empty hours, because dividing by almost zero gives silly numbers)
       WAPE = all the misses added up, in % of all the traffic (the fairest single number)
  4. Saves a table, a chart and the split dates, so your ML model is graded on the exact same hours.

Run it from your ran-energy-saver folder, after prepare_data.py:
    python baseline_forecast.py

Needs: python -m pip install pandas pyarrow matplotlib
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

WEEK = pd.Timedelta(days=7)
TEST_DAYS = 14
NEAR_EMPTY = 0.05   # MAPE skips hours below 5% of that square's average hour


def main():
    ap = argparse.ArgumentParser(description="Same-hour-last-week baseline for the Milan squares.")
    ap.add_argument("--data", type=Path, default=Path("data"), help="data folder (default: data)")
    ap.add_argument("--out", type=Path, default=Path("results"), help="where to save results (default: results)")
    args = ap.parse_args()

    src = args.data / "processed" / "hourly_100_squares.parquet"
    if not src.exists():
        sys.exit(f"Can't find {src}.\nRun prepare_data.py first, from this same folder.")
    args.out.mkdir(parents=True, exist_ok=True)

    print("Step 1 of 4: reading the hourly traffic")
    df = pd.read_parquet(src)
    df["hour"] = pd.to_datetime(df["hour"])
    df = df.sort_values(["square", "hour"]).reset_index(drop=True)
    first, last = df["hour"].min(), df["hour"].max()
    days = (last - first) / pd.Timedelta(days=1)
    if days < TEST_DAYS + 7 - 1:
        sys.exit(f"Your data covers {days:.0f} days; this needs at least {TEST_DAYS + 7}. "
                 "Run prepare_data.py with a longer --start/--end.")
    print(f"  {df['square'].nunique()} squares, {first:%a %d %b} to {last:%a %d %b %Y}")

    print("Step 2 of 4: splitting by time (last 2 weeks = test)")
    test_start = (last + pd.Timedelta(hours=1)).normalize() - pd.Timedelta(days=TEST_DAYS)
    df["part"] = np.where(df["hour"] >= test_start, "test", "train")
    split = {
        "train_start": f"{first:%Y-%m-%d %H:%M}",
        "train_end": f"{test_start - pd.Timedelta(hours=1):%Y-%m-%d %H:%M}",
        "test_start": f"{test_start:%Y-%m-%d %H:%M}",
        "test_end": f"{last:%Y-%m-%d %H:%M}",
    }
    (args.data / "processed" / "split.json").write_text(json.dumps(split, indent=2))
    print(f"  train: {split['train_start']} to {split['train_end']}")
    print(f"  test:  {split['test_start']} to {split['test_end']}")

    print("Step 3 of 4: guessing each test hour with the same hour last week")
    last_week = df[["square", "hour", "traffic", "is_gap"]].copy()
    last_week["hour"] = last_week["hour"] + WEEK
    last_week.columns = ["square", "hour", "forecast", "forecast_is_gap"]
    test = df[df["part"] == "test"].merge(last_week, on=["square", "hour"], how="left")
    # grade only real hours: skip filled-in gaps, now or a week ago
    graded = test[~test["is_gap"] & ~test["forecast_is_gap"].fillna(True).astype(bool)].copy()
    skipped = len(test) - len(graded)
    graded["abs_err"] = (graded["traffic"] - graded["forecast"]).abs()

    print("Step 4 of 4: grading every square")
    avg_hour = df[df["part"] == "train"].groupby("square")["traffic"].mean()
    graded["avg_hour"] = graded["square"].map(avg_hour)
    ok = graded["traffic"] >= NEAR_EMPTY * graded["avg_hour"]
    graded["pct_err"] = np.where(ok, graded["abs_err"] / graded["traffic"].where(ok) * 100, np.nan)

    per_sq = graded.groupby("square").agg(
        group=("group", "first"),
        hours_graded=("abs_err", "size"),
        avg_traffic=("traffic", "mean"),
        MAE=("abs_err", "mean"),
        MAPE_pct=("pct_err", "mean"),
        abs_err_sum=("abs_err", "sum"),
        traffic_sum=("traffic", "sum"),
    )
    per_sq["WAPE_pct"] = per_sq["abs_err_sum"] / per_sq["traffic_sum"] * 100
    per_sq = per_sq.drop(columns=["abs_err_sum", "traffic_sum"]).round(2).reset_index()
    per_sq.to_csv(args.out / "baseline_per_square.csv", index=False)

    overall_wape = graded["abs_err"].sum() / graded["traffic"].sum() * 100
    by_group = per_sq.groupby("group")[["MAPE_pct", "WAPE_pct"]].median()

    # chart: one typical square up close, and the error for quiet vs busy squares
    typical = per_sq.loc[(per_sq["WAPE_pct"] - per_sq["WAPE_pct"].median()).abs().idxmin(), "square"]
    one = test[test["square"] == typical]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw={"height_ratios": [1.4, 1]})
    a1.plot(one["hour"], one["traffic"], color="#1f4e79", lw=1.6, label="what really happened")
    a1.plot(one["hour"], one["forecast"], color="#e07b39", lw=1.3, ls="--", label="guess: same hour last week")
    a1.set_title(f"Square {typical} (a typical square): the two test weeks, hour by hour", loc="left", fontsize=11, pad=22)
    a1.set_ylabel("internet traffic\n(dataset units)")
    a1.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2, frameon=False, fontsize=9)
    a1.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    a1.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    a1.grid(alpha=0.25)
    a2.bar(by_group.index, by_group["WAPE_pct"], color="#1f4e79")
    a2.set_title("How far off the guess is, by group of squares (median WAPE)", loc="left", fontsize=11)
    a2.set_xlabel("group: 1 = quietest squares, 10 = busiest")
    a2.set_ylabel("error, % of traffic")
    a2.set_xticks(by_group.index)
    a2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.out / "baseline_forecast.png", dpi=150)

    # report
    print("\nDone. Saved:")
    print(f"  {args.out / 'baseline_per_square.csv'}   one row per square: MAE, MAPE, WAPE")
    print(f"  {args.out / 'baseline_forecast.png'}     the chart")
    print(f"  {args.data / 'processed' / 'split.json'}      the train/test dates (your ML model will reuse them)")
    print(f"\nHours graded: {len(graded):,}  (skipped {skipped:,} filled-in gap hours)")
    print("\nTHE NUMBER TO BEAT")
    print(f"  Overall WAPE: {overall_wape:.1f}%   (all misses, as % of all traffic)")
    print(f"  Median MAPE per square: {per_sq['MAPE_pct'].median():.1f}%")
    print(f"  Median MAE per square: {per_sq['MAE'].median():,.1f} traffic units")
    print("\n  Median WAPE by group (1 = quietest, 10 = busiest):")
    for g, row in by_group.iterrows():
        print(f"    group {g:>2}: {row['WAPE_pct']:5.1f}%")
    worst = per_sq.nlargest(3, "WAPE_pct")[["square", "group", "WAPE_pct"]]
    print("\n  Hardest squares to guess:")
    for _, r in worst.iterrows():
        print(f"    square {int(r.square)} (group {int(r.group)}): {r.WAPE_pct:.1f}%")
    print("\nYour ML model is worth it only if it beats these numbers on the same test weeks.")


if __name__ == "__main__":
    main()
