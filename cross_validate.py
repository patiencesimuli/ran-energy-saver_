#!/usr/bin/env python3
"""Step: rolling-origin cross-validation, 1, 3 and 6 hours ahead.

What it does, in plain words:
  One test split can be lucky. So we cut the 2 test weeks into 4 blocks and, for each block,
  retrain on everything before it and test on that block. This is how the model would be used
  in real life: always trained on the past, tested on the next few days.
  We do this for 1, 3 and 6 hours ahead, for LightGBM and for the baseline.

Run it after train_lgbm.py (it does not need it, but uses the same settings):
    python cross_validate.py
"""
import argparse
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ransaver.data import load_config, load_hourly, paths, square_scale, test_start  # noqa: E402
from ransaver.features import feature_columns, make_frame, usable  # noqa: E402
from ransaver.metrics import scores  # noqa: E402
from ransaver.report import update_summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = paths(cfg)

    df = load_hourly(cfg).sort_values(["square", "hour"])
    start = test_start(df, cfg)
    end = df["hour"].max() + pd.Timedelta(hours=1)
    edges = pd.date_range(start, end, periods=cfg["cv"]["folds"] + 1)
    df["baseline"] = df.groupby("square")["traffic"].shift(168)
    df["baseline_is_gap"] = df.groupby("square")["is_gap"].shift(168).fillna(True).astype(bool)
    print(f"Rolling-origin CV: {cfg['cv']['folds']} folds between {start:%d %b} and {end:%d %b %Y}")

    rows = []
    for h in cfg["cv"]["horizons"]:
        for k in range(cfg["cv"]["folds"]):
            lo, hi = edges[k], edges[k + 1]
            scale = square_scale(df, lo)                 # scale from data before the fold only
            frame = make_frame(df, scale, h, cfg["features"]["lags"], cfg["features"]["rolling"])
            cols = feature_columns(frame)
            ok = usable(frame)
            train = frame[ok & (frame["hour"] < lo)]
            test = frame[ok & (frame["hour"] >= lo) & (frame["hour"] < hi)].copy()
            model = lgb.LGBMRegressor(**cfg["lightgbm"]).fit(train[cols], train["y"])
            test["lgbm"] = np.clip(model.predict(test[cols]), 0, None) * test["square"].map(scale).values
            test = test.merge(df[["square", "hour", "baseline", "baseline_is_gap"]], on=["square", "hour"])
            test = test[~test["baseline_is_gap"]]
            avg = test["square"].map(scale).values
            for name in ("lgbm", "baseline"):
                s = scores(test["traffic"], test[name], avg)
                rows.append({"model": "LightGBM" if name == "lgbm" else "Baseline (last week)",
                             "horizon_h": h, "fold": k + 1, **s})
            print(f"  {h} h ahead, fold {k + 1}: LightGBM {rows[-2]['WAPE_pct']:.1f}%  baseline {rows[-1]['WAPE_pct']:.1f}%")

    folds = pd.DataFrame(rows)
    folds.to_csv(P["results"] / "cv_folds.csv", index=False)
    table = (folds.groupby(["model", "horizon_h"])
                  .agg(WAPE_pct=("WAPE_pct", "mean"), WAPE_spread=("WAPE_pct", "std"),
                       MAPE_pct=("MAPE_pct", "mean"), MAE=("MAE", "mean"))
                  .round(2).reset_index())
    table.to_csv(P["results"] / "cv_table.csv", index=False)

    wide = table.pivot(index="model", columns="horizon_h", values="WAPE_pct")
    md = ["| Model | " + " | ".join(f"{h} h ahead" for h in wide.columns) + " |",
          "|---|" + "---|" * len(wide.columns)]
    for m, r in wide.iterrows():
        md.append(f"| {m} | " + " | ".join(f"{v:.1f}%" for v in r.values) + " |")
    (P["results"] / "cv_table.md").write_text("WAPE averaged over the folds (lower is better)\n\n" + "\n".join(md) + "\n")

    update_summary(P["results"], "cross_validation", {
        f"lgbm_wape_{h}h_pct": float(wide.loc["LightGBM", h]) for h in wide.columns} | {
        f"baseline_wape_{h}h_pct": float(wide.loc["Baseline (last week)", h]) for h in wide.columns})

    print("\nError table (WAPE, average of the folds):")
    print("\n".join(md))
    print(f"\nSaved {P['results'] / 'cv_table.csv'}, cv_table.md and cv_folds.csv")


if __name__ == "__main__":
    main()
