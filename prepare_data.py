#!/usr/bin/env python3
"""
Prepare the Milan traffic data for the energy-saving project.

What it does, in plain words:
  1. Downloads one file per day (it skips days you already have).
  2. Adds up the six 10-minute numbers in each hour, so every square gets one number per hour.
  3. Picks 100 squares, spread from the quietest to the busiest.
  4. Checks for missing hours and fills them in (those rows are marked is_gap = True).
  5. Saves the results as parquet files and draws a map of Milan's squares.

Run it from your ran-energy-saver folder:
    python prepare_data.py

Want more days? (the dataset runs 1 Nov 2013 to 1 Jan 2014)
    python prepare_data.py --start 2013-11-04 --end 2013-12-29

Needs: python -m pip install pandas pyarrow matplotlib
"""
import argparse
import io
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

BASE_URL = "https://nexus3.o-ran-sc.org/repository/datasets/"
DATA_SUFFIXES = {".txt", ".csv", ".tsv", ".dat", ""}


# ---------- 1. get the files ----------
def find_or_download(day, raw_dir: Path):
    """Return the path to this day's file, downloading it if needed. None if it can't be had."""
    stem = f"sms-call-internet-mi-{day:%Y-%m-%d}"
    for folder in (raw_dir, raw_dir.parent):
        for f in sorted(folder.glob(stem + "*")):
            if f.is_file() and f.stat().st_size > 0 and not f.name.endswith(".part"):
                return f
    name = stem + "_parsed.tar.gz"
    url = BASE_URL + name
    target, part = raw_dir / name, raw_dir / (name + ".part")
    try:
        print(f"  downloading {day:%a %d %b %Y} ...", end="", flush=True)
        urllib.request.urlretrieve(url, part)
        part.rename(target)
        print(f" done ({target.stat().st_size / 1e6:.0f} MB)")
        return target
    except Exception as e:
        part.unlink(missing_ok=True)
        print(f" failed ({e}).\n    Download it in your browser from {url}\n    and put it in {raw_dir}, then run this script again.")
        return None


# ---------- reading (handles the O-RAN SC and the original Harvard formats) ----------
def iter_sources(path: Path):
    if path.name.endswith((".tar.gz", ".tgz", ".tar")):
        with tarfile.open(path) as tar:
            for m in tar.getmembers():
                name = Path(m.name).name
                if m.isfile() and not name.startswith(".") and Path(name).suffix.lower() in DATA_SUFFIXES:
                    yield m.name, tar.extractfile(m).read()
    else:
        yield path.name, path.read_bytes()


def read_one(raw: bytes) -> pd.DataFrame:
    line = next((l for l in raw[:65536].decode("utf-8", errors="replace").splitlines() if l.strip()), "")
    if not line:
        return pd.DataFrame(columns=["square", "time", "internet"])
    sep = "\t" if "\t" in line else "," if "," in line else ";" if ";" in line else r"\s+"
    tokens = [t.strip().strip('"') for t in (re.split(sep, line.strip()) if sep == r"\s+" else line.split(sep))]
    has_header = any(re.search(r"[A-Za-z]", t) for t in tokens)
    if has_header:
        low = [t.lower() for t in tokens]
        def find(*keys, default):
            return next((i for i, c in enumerate(low) if any(k in c for k in keys)), default)
        cols = (find("square", "cell", "grid", default=0), find("time", "date", "interval", default=1),
                find("internet", "traffic", default=len(tokens) - 1))
    else:
        cols = (0, 1, 7) if len(tokens) == 8 else (0, 1, len(tokens) - 1)
    df = pd.read_csv(io.BytesIO(raw), sep=sep, header=0 if has_header else None, usecols=list(cols),
                     engine="python" if sep == r"\s+" else "c")
    df = df.iloc[:, [sorted(cols).index(c) for c in cols]]
    df.columns = ["square", "time", "internet"]
    return df


def to_local_time(t: pd.Series) -> pd.Series:
    num = pd.to_numeric(t, errors="coerce")
    if num.notna().mean() > 0.95:   # Unix time (UTC) -> Milan time
        unit = "ms" if num.max() > 1e11 else "s"
        return pd.to_datetime(num, unit=unit, utc=True).dt.tz_convert("Europe/Rome").dt.tz_localize(None)
    ts = pd.to_datetime(t, errors="coerce")
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert("Europe/Rome").dt.tz_localize(None)
    return ts                        # already Milan time


# ---------- 2. one number per square per hour ----------
def hourly_from_file(path: Path):
    frames = [read_one(b) for _, b in iter_sources(path)]
    df = pd.concat(frames, ignore_index=True)
    df["square"] = pd.to_numeric(df["square"], errors="coerce")
    df["internet"] = pd.to_numeric(df["internet"], errors="coerce").fillna(0)
    df["ts"] = to_local_time(df["time"])
    df = df.dropna(subset=["square", "ts"])
    df["square"] = df["square"].astype(int)
    df["hour"] = df["ts"].dt.floor("h")
    per_square = df.groupby(["square", "hour"])["internet"].sum()   # the six 10-minute values added up
    slots = df.groupby("hour")["ts"].nunique()                       # how many 10-minute slots the city has
    return per_square, slots


# ---------- 3. pick squares from quietest to busiest ----------
def pick_squares(totals: pd.Series, n: int, groups: int = 10) -> pd.DataFrame:
    totals = totals[totals > 0].sort_values()
    group = pd.qcut(np.arange(len(totals)), groups, labels=range(1, groups + 1)).astype(int)
    per_group = n // groups
    rows = []
    for g in range(1, groups + 1):
        members = totals[group == g]
        take = np.unique(np.linspace(0, len(members) - 1, per_group).round().astype(int))
        for i in take:
            rows.append((members.index[i], g, members.iloc[i]))
    return pd.DataFrame(rows, columns=["square", "group", "total_traffic"])


def main():
    ap = argparse.ArgumentParser(description="Prepare hourly Milan traffic for 100 squares.")
    ap.add_argument("--start", default="2013-11-04", help="first day (default: Monday 4 Nov 2013)")
    ap.add_argument("--end", default="2013-12-01", help="last day (default: Sunday 1 Dec 2013, four full weeks)")
    ap.add_argument("--data", type=Path, default=Path("data"), help="data folder (default: data)")
    ap.add_argument("--squares", type=int, default=100, help="how many squares to pick (default: 100)")
    args = ap.parse_args()

    try:
        import pyarrow  # noqa: F401  (writes the parquet files)
    except ImportError:
        sys.exit("One package is missing. Run this first, then try again:\n    python -m pip install pyarrow")

    raw_dir, out_dir = args.data / "raw", args.data / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(args.start, args.end, freq="D")

    print(f"Step 1 of 5: getting {len(days)} days of data ({days[0]:%d %b} to {days[-1]:%d %b %Y})")
    files = [(d, find_or_download(d, raw_dir)) for d in days]
    missing_days = [d for d, f in files if f is None]

    print("Step 2 of 5: adding up each hour, square by square")
    per_sq, slots = [], []
    for d, f in files:
        if f is None:
            continue
        s, c = hourly_from_file(f)
        per_sq.append(s); slots.append(c)
        print(f"  {d:%a %d %b}: {s.index.get_level_values('square').nunique():,} squares")
    if not per_sq:
        sys.exit("No data could be read. Check the files in " + str(raw_dir))
    hourly = pd.concat(per_sq).groupby(level=["square", "hour"]).sum()
    slots = pd.concat(slots).groupby(level=0).sum()

    all_hours = pd.date_range(days[0], days[-1] + pd.Timedelta(days=1), freq="h", inclusive="left")
    city_slots = slots.reindex(all_hours).fillna(0).astype(int)
    complete = city_slots >= 6

    print(f"Step 3 of 5: picking {args.squares} squares, from quietest to busiest")
    totals = hourly.groupby(level="square").sum()
    chosen = pick_squares(totals, args.squares)

    print("Step 4 of 5: checking for gaps")
    table = hourly.unstack("square").reindex(index=all_hours, columns=chosen["square"])
    table[complete.values] = table[complete.values].fillna(0)        # a full hour with no record = no traffic
    table[~complete.values] = np.nan                                  # missing or partial hour = unknown
    filled = table.interpolate(method="time", limit_direction="both")  # straight line between neighbours
    long = filled.stack().rename("traffic").reset_index()
    long.columns = ["hour", "square", "traffic"]
    long["is_gap"] = long["hour"].map(~complete)
    long = long.merge(chosen[["square", "group"]], on="square").sort_values(["square", "hour"])

    print("Step 5 of 5: saving")
    hourly.rename("traffic").reset_index().to_parquet(out_dir / "hourly_all_squares.parquet", index=False)
    long.to_parquet(out_dir / "hourly_100_squares.parquet", index=False)
    chosen["row"] = (chosen["square"] - 1) // 100
    chosen["col"] = (chosen["square"] - 1) % 100
    chosen.to_csv(out_dir / "chosen_squares.csv", index=False)

    # map: Milan as a 100 x 100 grid of squares
    grid = np.full(10000, np.nan)
    idx = totals.index[(totals.index >= 1) & (totals.index <= 10000)]
    grid[idx - 1] = totals.loc[idx].values
    grid = grid.reshape(100, 100)
    fig, ax = plt.subplots(figsize=(8, 7.4))
    im = ax.imshow(np.where(grid > 0, grid, np.nan), origin="lower", cmap="Blues",
                   norm=LogNorm(vmin=np.nanpercentile(grid[grid > 0], 1), vmax=np.nanmax(grid)))
    sc = ax.scatter(chosen["col"], chosen["row"], c=chosen["group"], cmap="RdYlGn_r", s=28,
                    edgecolors="black", linewidths=0.6)
    ax.set_title("Milan as 10,000 squares: darker blue = more internet traffic\n"
                 "Dots = your 100 squares (green = quietest group, red = busiest)", fontsize=11, loc="left")
    ax.set_xlabel("grid column (100 squares across)")
    ax.set_ylabel("grid row (100 squares up)")
    fig.colorbar(im, ax=ax, shrink=0.8, label="total traffic over the period (relative units)")
    fig.tight_layout()
    fig.savefig(out_dir / "squares_map.png", dpi=150)

    # report
    gap_hours = int((~complete).sum())
    print("\nDone. Your files are in", out_dir.resolve())
    print("  hourly_100_squares.parquet  one row per square per hour: square, hour, traffic, is_gap, group")
    print("  hourly_all_squares.parquet  every square, hourly (for later)")
    print("  chosen_squares.csv          your 100 squares, group 1 (quietest) to 10 (busiest)")
    print("  squares_map.png             where they are on the map\n")
    print(f"Hours in the period: {len(all_hours)}.  Complete hours: {len(all_hours) - gap_hours}.  "
          f"Gaps filled: {gap_hours} per square.")
    if gap_hours:
        bad = city_slots[~complete]
        for h, n in bad.head(8).items():
            print(f"  gap: {h:%a %d %b %H:00}  ({n} of 6 ten-minute slots)")
        if len(bad) > 8:
            print(f"  ... and {len(bad) - 8} more")
    if missing_days:
        print("Days that could not be downloaded: " + ", ".join(f"{d:%d %b}" for d in missing_days))
    busiest = chosen.loc[chosen["total_traffic"].idxmax()]
    quietest = chosen.loc[chosen["total_traffic"].idxmin()]
    print(f"\nYour busiest square ({int(busiest.square)}) carries {busiest.total_traffic / quietest.total_traffic:,.0f}x "
          f"the traffic of your quietest ({int(quietest.square)}).")


if __name__ == "__main__":
    main()
