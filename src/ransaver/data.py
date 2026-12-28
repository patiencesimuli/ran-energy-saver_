"""Loading the hourly traffic and splitting it by time."""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path=None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def paths(cfg: dict) -> dict:
    p = {k: Path(v) for k, v in cfg["paths"].items()}
    p["results"].mkdir(parents=True, exist_ok=True)
    p["models"].mkdir(parents=True, exist_ok=True)
    return p


def load_hourly(cfg: dict) -> pd.DataFrame:
    """One row per square per hour: hour, square, traffic, is_gap, group."""
    src = Path(cfg["paths"]["data"]) / "processed" / "hourly_100_squares.parquet"
    if not src.exists():
        sys.exit(f"Can't find {src}. Run prepare_data.py first, from this same folder.")
    df = pd.read_parquet(src)
    df["hour"] = pd.to_datetime(df["hour"])
    df["is_gap"] = df["is_gap"].astype(bool)
    return df.sort_values(["square", "hour"]).reset_index(drop=True)


def test_start(df: pd.DataFrame, cfg: dict) -> pd.Timestamp:
    """First hour of the test weeks. Reuses data/processed/split.json if baseline_forecast.py wrote it."""
    split_file = Path(cfg["paths"]["data"]) / "processed" / "split.json"
    if split_file.exists():
        return pd.Timestamp(json.loads(split_file.read_text())["test_start"])
    last = df["hour"].max()
    return (last + pd.Timedelta(hours=1)).normalize() - pd.Timedelta(days=cfg["split"]["test_days"])


MIN_SCALE = 1.0   # an almost-empty square (average near 0) would turn one stray count into a huge number


def square_scale(df: pd.DataFrame, start: pd.Timestamp) -> pd.Series:
    """Average traffic per square in the training weeks. Used to put all squares on the same scale.

    Floored at MIN_SCALE: in the real Milan data one square averages 0.013, so a single count of 2
    became over 100x its average and taught the model that sudden drops are followed by huge spikes."""
    train = df[(df["hour"] < start) & ~df["is_gap"]]
    return train.groupby("square")["traffic"].mean().clip(lower=MIN_SCALE)
