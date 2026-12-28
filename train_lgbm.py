#!/usr/bin/env python3
"""Step: LightGBM forecast, compared with the "same hour last week" baseline.

What it does, in plain words:
  1. Builds the inputs for each hour: hour of day, weekday, traffic 1 h / 24 h / 168 h before,
     and rolling averages.
  2. Trains one LightGBM model per horizon (1 to 6 hours ahead) on the training weeks only.
  3. Grades every model on the 2 test weeks, next to the baseline.
  4. Plots forecast vs real traffic for 3 squares (quiet, middle, busy).
  5. Saves the models, so the forecast service can use them.

Run it from your ran-energy-saver folder, after prepare_data.py:
    python train_lgbm.py
"""
import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ransaver.data import load_config, load_hourly, paths, square_scale, test_start  # noqa: E402
from ransaver.features import feature_columns, make_frame, usable  # noqa: E402
from ransaver.metrics import per_square, scores  # noqa: E402
from ransaver.report import update_summary  # noqa: E402
from ransaver.site import site_capacity  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = paths(cfg)

    print("Step 1 of 5: reading the hourly traffic")
    df = load_hourly(cfg)
    start = test_start(df, cfg)
    scale = square_scale(df, start)
    print(f"  {df['square'].nunique()} squares; test weeks start {start:%a %d %b %Y %H:%M}")

    # the baseline: same hour, one week earlier, same square
    df = df.sort_values(["square", "hour"])
    df["baseline"] = df.groupby("square")["traffic"].shift(168)
    df["baseline_is_gap"] = df.groupby("square")["is_gap"].shift(168).fillna(True).astype(bool)

    rows, test_h1 = [], None
    print("Step 2 of 5: training one model per horizon")
    for h in cfg["horizons"]:
        frame = make_frame(df, scale, h, cfg["features"]["lags"], cfg["features"]["rolling"])
        cols = feature_columns(frame)
        ok = usable(frame)
        train = frame[ok & (frame["hour"] < start)]
        test = frame[ok & (frame["hour"] >= start)].copy()
        model = lgb.LGBMRegressor(**cfg["lightgbm"])
        model.fit(train[cols], train["y"])
        model.booster_.save_model(str(P["models"] / f"lgbm_h{h}.txt"))
        test["lgbm"] = np.clip(model.predict(test[cols]), 0, None) * test["square"].map(scale).values
        test = test.merge(df[["square", "hour", "baseline", "baseline_is_gap", "group"]].rename(columns={"group": "grp"}),
                          on=["square", "hour"], how="left")
        test = test[~test["baseline_is_gap"]]
        avg = test["square"].map(scale).values
        s_l = scores(test["traffic"], test["lgbm"], avg)
        s_b = scores(test["traffic"], test["baseline"], avg)
        rows.append({"horizon_h": h, "lgbm_WAPE_pct": s_l["WAPE_pct"], "baseline_WAPE_pct": s_b["WAPE_pct"],
                     "lgbm_MAPE_pct": s_l["MAPE_pct"], "baseline_MAPE_pct": s_b["MAPE_pct"],
                     "lgbm_MAE": s_l["MAE"], "baseline_MAE": s_b["MAE"], "hours_graded": s_l["hours"]})
        print(f"  {h} h ahead: LightGBM WAPE {s_l['WAPE_pct']:.1f}%  vs baseline {s_b['WAPE_pct']:.1f}%")
        if h == 1:
            test_h1, model_h1, cols_h1 = test, model, cols

    table = pd.DataFrame(rows).round(2)
    table.to_csv(P["results"] / "lgbm_horizons.csv", index=False)
    (P["models"] / "scales.json").write_text(json.dumps({str(int(k)): float(v) for k, v in scale.items()}))
    (P["models"] / "features.json").write_text(json.dumps({"columns": cols_h1, "lags": cfg["features"]["lags"],
                                                           "rolling": cfg["features"]["rolling"]}))
    groups = df.groupby("square")["group"].first()
    cap = site_capacity(df, start, cfg)
    (P["models"] / "capacity.json").write_text(json.dumps({str(int(k)): float(v) for k, v in cap.items()}))
    (P["models"] / "groups.json").write_text(json.dumps({str(int(k)): int(v) for k, v in groups.items()}))

    print("Step 3 of 5: grading every square (1 h ahead)")
    preds = test_h1[["hour", "square", "grp", "traffic", "baseline", "lgbm"]].rename(
        columns={"grp": "group", "traffic": "actual"})
    preds.to_parquet(P["results"] / "test_predictions.parquet", index=False)
    sq_l = per_square(preds, "actual", "lgbm", scale).set_index("square")
    sq_b = per_square(preds, "actual", "baseline", scale).set_index("square")
    per_sq = pd.DataFrame({"group": groups.reindex(sq_l.index), "lgbm_WAPE_pct": sq_l["WAPE_pct"],
                           "baseline_WAPE_pct": sq_b["WAPE_pct"]}).round(2)
    per_sq.to_csv(P["results"] / "lgbm_per_square.csv")
    beats = (per_sq["lgbm_WAPE_pct"] < per_sq["baseline_WAPE_pct"]).mean() * 100

    print("Step 4 of 5: charts")
    plot_three(preds, groups, P["results"] / "lgbm_forecast_3_squares.png")
    imp = pd.Series(model_h1.booster_.feature_importance("gain"), index=cols_h1).sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    (imp / imp.sum() * 100).plot.barh(ax=ax, color="#1f4e79")
    ax.set_title("What the 1-hour model relies on (share of total gain)", loc="left", fontsize=11)
    ax.set_xlabel("% of total gain")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(P["results"] / "lgbm_feature_importance.png", dpi=150)
    plt.close(fig)

    h1 = table.iloc[0]
    gain = (1 - h1["lgbm_WAPE_pct"] / h1["baseline_WAPE_pct"]) * 100
    update_summary(P["results"], "lightgbm", {
        "wape_1h_pct": h1["lgbm_WAPE_pct"], "baseline_wape_pct": h1["baseline_WAPE_pct"],
        "error_cut_vs_baseline_pct": gain, "squares_beaten_pct": beats,
        "wape_6h_pct": float(table.iloc[-1]["lgbm_WAPE_pct"]),
        "top_feature": imp.index[-1],
    })

    print("Step 5 of 5: done. Saved:")
    for f in ["lgbm_horizons.csv", "lgbm_per_square.csv", "test_predictions.parquet",
              "lgbm_forecast_3_squares.png", "lgbm_feature_importance.png"]:
        print(f"  {P['results'] / f}")
    print(f"  {P['models']}/lgbm_h1.txt ... lgbm_h{cfg['horizons'][-1]}.txt (used by the forecast service)")
    print("\nTHE RESULT")
    print(f"  1 hour ahead: LightGBM WAPE {h1['lgbm_WAPE_pct']:.1f}% vs baseline {h1['baseline_WAPE_pct']:.1f}%"
          f"  ->  {gain:.0f}% smaller error")
    print(f"  LightGBM beats the baseline on {beats:.0f}% of squares")
    print(f"  Most useful input: {imp.index[-1]}")


def plot_three(preds, groups, out):
    picks = []
    for g in (2, 5, 9):
        members = [s for s in groups[groups == g].index if s in set(preds["square"])]
        if members:
            picks.append((g, members[len(members) // 2]))
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 2.8 * len(picks)), sharex=True)
    axes = np.atleast_1d(axes)
    first_week = preds["hour"].min() + pd.Timedelta(days=7)
    for ax, (g, sq) in zip(axes, picks):
        one = preds[(preds["square"] == sq) & (preds["hour"] < first_week)]
        ax.plot(one["hour"], one["actual"], color="#1f4e79", lw=1.6, label="what really happened")
        ax.plot(one["hour"], one["lgbm"], color="#e07b39", lw=1.3, label="LightGBM, 1 h ahead")
        ax.plot(one["hour"], one["baseline"], color="#9aa5b1", lw=1.0, ls="--", label="baseline (last week)")
        ax.set_title(f"Square {sq} (group {g})", loc="left", fontsize=10)
        ax.grid(alpha=0.25)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=3, frameon=False, fontsize=9)
    axes[-1].xaxis.set_major_locator(mdates.DayLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    fig.supylabel("internet traffic (dataset units)", fontsize=10)
    fig.suptitle("Forecast vs real traffic: first test week, three squares", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
