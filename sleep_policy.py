#!/usr/bin/env python3
"""Step: sleep policy v1, tested on 3 squares.

What it does, in plain words:
  Each square is treated as one site with two cells:
    - a coverage cell that never sleeps, and
    - a capacity cell that can sleep when the site is quiet.
  The rule: if the 1-hour forecast stays below the sleep threshold for a couple of hours in a row,
  put the capacity cell to sleep. Wake it as soon as the forecast rises again (or, as a safety net,
  as soon as real traffic gets close to what the coverage cell alone can carry).

  The script runs the rule over the 2 test weeks for 3 squares and draws what happened.
  All the numbers (threshold, hours, safety margin) are in config.yaml.

Run it after train_lgbm.py:
    python sleep_policy.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ransaver.data import load_config, load_hourly, paths, test_start  # noqa: E402
from ransaver.report import update_summary  # noqa: E402
from ransaver.site import PowerModel, run_policy, site_capacity  # noqa: E402


def load_forecasts(cfg, P):
    """Test-week forecasts from train_lgbm.py; falls back to 'same hour last week' if missing."""
    f = P["results"] / "test_predictions.parquet"
    if f.exists():
        preds = pd.read_parquet(f)
        preds["hour"] = pd.to_datetime(preds["hour"])
        return preds, "lgbm"
    print("  (no LightGBM forecasts found; using the baseline. Run train_lgbm.py for better results.)")
    df = load_hourly(cfg).sort_values(["square", "hour"])
    df["baseline"] = df.groupby("square")["traffic"].shift(168)
    start = test_start(df, cfg)
    preds = df[df["hour"] >= start].rename(columns={"traffic": "actual"})
    return preds[["hour", "square", "group", "actual", "baseline"]], "baseline"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--squares", type=int, nargs="*", help="square IDs to draw (default: one quiet, one middle, one busy)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = paths(cfg)
    power = PowerModel.from_config(cfg)

    df = load_hourly(cfg)
    start = test_start(df, cfg)
    cap = site_capacity(df, start, cfg)
    preds, col = load_forecasts(cfg, P)
    groups = preds.groupby("square")["group"].first()

    if args.squares:
        picks = args.squares
    else:
        picks = []
        for g in (2, 5, 9):
            members = list(groups[groups == g].index)
            if members:
                picks.append(members[len(members) // 2])

    print(f"Sleep threshold {cfg['policy']['sleep_threshold']:.0%} of site capacity, "
          f"{cfg['policy']['min_quiet_hours']} quiet hours in a row; power model: {power.source}")
    results, logs = [], {}
    for sq in picks:
        one = preds[preds["square"] == sq].sort_values("hour")
        res, log = run_policy(one["actual"].values, one[col].values, cap[sq], cfg, power)
        log.insert(0, "hour", one["hour"].values)
        logs[sq] = log
        results.append({"square": sq, "group": int(groups[sq]), **{k: round(v, 2) for k, v in res.items()}})
        print(f"  square {sq} (group {groups[sq]}): capacity cell asleep {res['sleep_hours_pct']:.0f}% of hours, "
              f"energy saved {res['energy_saved_pct']:.1f}%, traffic at risk {res['traffic_at_risk_pct']:.2f}%")
    pd.DataFrame(results).to_csv(P["results"] / "sleep_policy_3_squares.csv", index=False)
    pd.concat([l.assign(square=s) for s, l in logs.items()]).to_csv(P["results"] / "sleep_policy_log.csv", index=False)

    # all squares, for the headline
    allres = []
    for sq, one in preds.groupby("square"):
        one = one.sort_values("hour")
        res, _ = run_policy(one["actual"].values, one[col].values, cap[sq], cfg, power)
        allres.append({"square": sq, **res})
    allres = pd.DataFrame(allres)
    saved = (1 - allres["policy_kwh"].sum() / allres["always_on_kwh"].sum()) * 100
    update_summary(P["results"], "sleep_policy", {
        "threshold": cfg["policy"]["sleep_threshold"], "energy_saved_all_pct": saved,
        "median_sleep_hours_pct": float(allres["sleep_hours_pct"].median()),
        "squares_with_any_risk": int((allres["traffic_at_risk_pct"] > 0).sum()), "forecast": col})

    # chart: one panel per square, sleep periods shaded
    fig, axes = plt.subplots(len(picks), 1, figsize=(11, 2.9 * len(picks)), sharex=True)
    axes = np.atleast_1d(axes)
    cov = cfg["site"]["coverage_share"]
    th = cfg["policy"]["sleep_threshold"]
    for ax, sq in zip(axes, picks):
        log = logs[sq]
        week = log[log["hour"] < log["hour"].min() + pd.Timedelta(days=7)]
        ax.fill_between(week["hour"], 0, 1.05, where=week["capacity_asleep"] == 1, step="mid",
                        color="#cfe8d5", label="capacity cell asleep")
        ax.plot(week["hour"], week["load"], color="#1f4e79", lw=1.5, label="real load")
        ax.plot(week["hour"], week["forecast_load"], color="#e07b39", lw=1.1, label="forecast load")
        ax.axhline(th, color="#555", lw=0.9, ls="--", label=f"sleep threshold ({th:.0%})")
        ax.axhline(cov, color="#b03a2e", lw=0.9, ls=":", label=f"coverage cell's limit ({cov:.0%})")
        r = next(x for x in results if x["square"] == sq)
        ax.set_title(f"Square {sq} (group {r['group']}): asleep {r['sleep_hours_pct']:.0f}% of hours, "
                     f"energy saved {r['energy_saved_pct']:.1f}%, traffic at risk {r['traffic_at_risk_pct']:.2f}%",
                     loc="left", fontsize=10)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("share of site capacity")
        ax.grid(alpha=0.25)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1, 1.08), ncol=5, frameon=False, fontsize=8.5)
    axes[-1].xaxis.set_major_locator(mdates.DayLocator())
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))
    fig.suptitle("Sleep policy v1 on three squares (first test week)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(P["results"] / "sleep_policy_3_squares.png", dpi=150)
    plt.close(fig)

    print(f"\nAll {len(allres)} squares together: energy saved {saved:.1f}%")
    print(f"Saved {P['results'] / 'sleep_policy_3_squares.png'}, sleep_policy_3_squares.csv and sleep_policy_log.csv")


if __name__ == "__main__":
    main()
