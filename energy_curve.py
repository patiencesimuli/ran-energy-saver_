#!/usr/bin/env python3
"""Step: the energy curve. How much energy can we save, and how much traffic do we put at risk?

What it does, in plain words:
  1. Uses a simple power model for each cell: a fixed part plus a part that grows with load
     (EARTH model by default; your Viavi numbers instead if you ran viavi_power.py).
  2. Tries many sleep thresholds, from very careful to very aggressive.
  3. For each one, adds up the energy saved and the traffic at risk over all 100 squares.
  4. Does this three ways: with LightGBM forecasts, with the baseline, and with a perfect forecast.
  5. Picks the operating point: the most energy saved while keeping traffic at risk under the budget.
  6. Writes the results paragraph for you, with the real numbers filled in.

Run it after train_lgbm.py:
    python energy_curve.py
"""
import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ransaver.data import load_config, load_hourly, paths, test_start  # noqa: E402
from ransaver.report import update_summary  # noqa: E402
from ransaver.site import PowerModel, run_policy, site_capacity  # noqa: E402
from sleep_policy import load_forecasts  # noqa: E402


def sweep(preds, col, cap, cfg, power, thresholds):
    rows = []
    for th in thresholds:
        e_on = e_pol = risk = total = asleep = n = 0.0
        for sq, one in preds.groupby("square"):
            one = one.sort_values("hour")
            res, log = run_policy(one["actual"].values, one[col].values, cap[sq], cfg, power, sleep_threshold=th)
            e_on += log["always_on_wh"].sum()
            e_pol += log["policy_wh"].sum()
            risk += log["traffic_at_risk"].sum()
            total += log["actual"].sum()
            asleep += log["capacity_asleep"].sum()
            n += len(log)
        rows.append({"threshold": th, "energy_saved_pct": (1 - e_pol / e_on) * 100,
                     "traffic_at_risk_pct": risk / total * 100, "sleep_hours_pct": asleep / n * 100,
                     "always_on_kwh": e_on / 1000, "policy_kwh": e_pol / 1000})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = paths(cfg)
    power = PowerModel.from_config(cfg)
    limit = cfg["site"]["coverage_share"] - cfg["policy"]["wake_margin"]
    thresholds = [t for t in cfg["energy_curve"]["thresholds"] if t <= limit + 1e-9]   # wake before the coverage cell is full
    budget = cfg["energy_curve"]["risk_budget_pct"]

    df = load_hourly(cfg)
    start = test_start(df, cfg)
    cap = site_capacity(df, start, cfg)
    preds, col = load_forecasts(cfg, P)
    preds = preds.dropna(subset=["actual", "baseline"])
    print(f"Power model: {power.source} (idle {power.idle_w:.0f} W, full {power.idle_w + power.slope_w:.0f} W, "
          f"asleep {power.sleep_w:.0f} W per cell). Risk budget: {budget}% of traffic.")

    curves = {}
    sources = [("Perfect forecast", "actual"), ("Baseline (last week)", "baseline")]
    if col == "lgbm":
        sources.insert(0, ("LightGBM forecast", "lgbm"))
    for name, c in sources:
        print(f"  sweeping {len(thresholds)} thresholds with: {name}")
        curves[name] = sweep(preds, c, cap, cfg, power, thresholds).assign(forecast=name)
    allc = pd.concat(curves.values()).round(3)
    allc.to_csv(P["results"] / "energy_curve.csv", index=False)

    def best_within_budget(c):
        ok = c[c["traffic_at_risk_pct"] <= budget]
        return (ok if len(ok) else c.nsmallest(1, "traffic_at_risk_pct")).sort_values("energy_saved_pct").iloc[-1]

    main_name = sources[0][0]
    op = best_within_budget(curves[main_name])
    base_pt = best_within_budget(curves["Baseline (last week)"])
    perf_pt = best_within_budget(curves["Perfect forecast"])

    days = preds["hour"].nunique() / 24
    # chart
    colors = {"LightGBM forecast": "#e07b39", "Baseline (last week)": "#9aa5b1", "Perfect forecast": "#1f4e79"}
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for name, c in curves.items():
        ax.plot(c["traffic_at_risk_pct"], c["energy_saved_pct"], "-o", ms=3.5, lw=1.6,
                color=colors[name], label=name)
    ax.axvline(budget, color="#b03a2e", ls=":", lw=1, label=f"risk budget ({budget}% of traffic)")
    ax.scatter([op["traffic_at_risk_pct"]], [op["energy_saved_pct"]], s=120, facecolors="none",
               edgecolors="black", lw=1.5, zorder=5)
    ax.annotate(f"operating point\nthreshold {op['threshold']:.0%}: {op['energy_saved_pct']:.1f}% energy saved,\n"
                f"{op['traffic_at_risk_pct']:.2f}% traffic at risk",
                (op["traffic_at_risk_pct"], op["energy_saved_pct"]), xytext=(18, -46),
                textcoords="offset points", fontsize=9, arrowprops=dict(arrowstyle="-", lw=0.8))
    xmax = max(budget, allc["traffic_at_risk_pct"].max()) * 1.15
    ax.set_xlim(-0.02 * xmax, xmax)
    ax.set_xlabel("traffic at risk (% of all traffic)")
    ax.set_ylabel("energy saved (% of always-on)")
    ax.set_title(f"Energy saved vs traffic at risk, {preds['square'].nunique()} squares, {days:.0f} test days", loc="left", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    fig.savefig(P["results"] / "energy_curve.png", dpi=150)
    plt.close(fig)

    kwh_saved = op["always_on_kwh"] - op["policy_kwh"]
    per_site_year = kwh_saved / preds["square"].nunique() / days * 365
    paragraph = (
        f"Over the {days:.0f} test days, across {preds['square'].nunique()} Milan squares, letting the capacity cell sleep "
        f"whenever the {main_name.split()[0]} forecast stayed below {op['threshold']:.0%} of site capacity for "
        f"{cfg['policy']['min_quiet_hours']} hours saved {op['energy_saved_pct']:.1f}% of radio energy, with "
        f"{op['traffic_at_risk_pct']:.2f}% of traffic at risk. The capacity cell slept {op['sleep_hours_pct']:.0f}% of "
        f"the time. Within the same {budget}% risk budget, the 'same hour last week' baseline saved "
        f"{base_pt['energy_saved_pct']:.1f}% ({base_pt['traffic_at_risk_pct']:.2f}% at risk) and a perfect forecast "
        f"{perf_pt['energy_saved_pct']:.1f}%."
        + (" The forecast slightly under-predicts busy hours, so it sleeps a little more than a perfect forecast "
           "would, which is where its traffic at risk comes from." if op["energy_saved_pct"] > perf_pt["energy_saved_pct"] else "")
        + f" In this model that is about {per_site_year:,.0f} kWh a year per site. "
        f"Power figures come from the {power.source} model, so they show the size of the saving rather than a "
        f"measured result.")
    (P["results"] / "energy_results.md").write_text("## Energy results\n\n" + paragraph + "\n\n![Energy curve](energy_curve.png)\n")
    update_summary(P["results"], "energy", {
        "power_model": power.source, "operating_threshold": float(op["threshold"]),
        "energy_saved_pct": float(op["energy_saved_pct"]), "traffic_at_risk_pct": float(op["traffic_at_risk_pct"]),
        "sleep_hours_pct": float(op["sleep_hours_pct"]), "baseline_energy_saved_pct": float(base_pt["energy_saved_pct"]),
        "baseline_traffic_at_risk_pct": float(base_pt["traffic_at_risk_pct"]),
        "perfect_energy_saved_pct": float(perf_pt["energy_saved_pct"]), "kwh_per_site_year": float(per_site_year),
        "test_days": float(days)})

    print("\nOperating point:")
    print(f"  threshold {op['threshold']:.0%}: {op['energy_saved_pct']:.1f}% energy saved, "
          f"{op['traffic_at_risk_pct']:.2f}% traffic at risk, capacity cell asleep {op['sleep_hours_pct']:.0f}% of hours")
    print("\nYour results paragraph (also in results/energy_results.md):\n")
    print(paragraph)
    print(f"\nSaved {P['results'] / 'energy_curve.png'}, energy_curve.csv and energy_results.md")


if __name__ == "__main__":
    main()
