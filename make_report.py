#!/usr/bin/env python3
"""Fills the Results section of README.md with the numbers from results/summary.json.

    python make_report.py
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ransaver.data import load_config  # noqa: E402
from ransaver.report import read_summary  # noqa: E402

START, END = "<!-- RESULTS START -->", "<!-- RESULTS END -->"


def build(s: dict, results: str) -> str:
    out = []
    if "lightgbm" in s:
        l = s["lightgbm"]
        out.append(f"- **Forecast:** 1 hour ahead, LightGBM's error (WAPE) is **{l['wape_1h_pct']:.1f}%**, against "
                   f"{l['baseline_wape_pct']:.1f}% for 'same hour last week': **{l['error_cut_vs_baseline_pct']:.0f}% "
                   f"smaller**. It beats the baseline on {l['squares_beaten_pct']:.0f}% of squares. 6 hours ahead: "
                   f"{l['wape_6h_pct']:.1f}%.")
    if "cross_validation" in s:
        c = s["cross_validation"]
        hs = sorted(int(k.split("_")[2][:-1]) for k in c if k.startswith("lgbm_wape_"))
        cells = ", ".join(f"{h} h: {c[f'lgbm_wape_{h}h_pct']:.1f}% vs {c[f'baseline_wape_{h}h_pct']:.1f}%" for h in hs)
        out.append(f"- **Cross-validation** (rolling origin, LightGBM vs baseline, WAPE): {cells}.")
    if "lstm" in s:
        m = s["lstm"]
        out.append(f"- **LSTM vs LightGBM** (average WAPE, 1-6 h): {m['lstm_avg_wape_pct']:.1f}% vs "
                   f"{m['lgbm_avg_wape_pct']:.1f}%, so I kept **{m['winner']}**.")
    if "energy" in s:
        e = s["energy"]
        out.append(f"- **Energy:** at the operating point (threshold {e['operating_threshold']:.0%} of site capacity), "
                   f"the capacity cell sleeps {e['sleep_hours_pct']:.0f}% of hours and the site saves "
                   f"**{e['energy_saved_pct']:.1f}%** of radio energy, with **{e['traffic_at_risk_pct']:.2f}%** of traffic "
                   f"at risk. The baseline forecast saves {e['baseline_energy_saved_pct']:.1f}% and a perfect forecast "
                   f"{e['perfect_energy_saved_pct']:.1f}% within the same risk budget. Power model: {e['power_model']}.")
    if "replay_loop" in s:
        r = s["replay_loop"]
        parts = ", ".join(f"square {k}: {v['energy_saved_pct']:.1f}%" for k, v in r.items())
        out.append(f"- **Closed loop, replayed through the forecast service:** energy saved {parts}.")
    if not out:
        return "Run the steps in *How to run* and then `python make_report.py` to fill this section."
    charts = [("Forecast vs real traffic", "lgbm_forecast_3_squares.png"),
              ("Sleep policy on three squares", "sleep_policy_3_squares.png"),
              ("Energy saved vs traffic at risk", "energy_curve.png")]
    out.append("")
    for title, f in charts:
        if (Path(results) / f).exists():
            out.append(f"![{title}]({results}/{f})")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--readme", default="README.md")
    args = ap.parse_args()
    cfg = load_config(args.config)
    results = cfg["paths"]["results"]
    text = Path(args.readme).read_text()
    if START not in text:
        sys.exit(f"{args.readme} has no {START} marker")
    block = build(read_summary(results), results)
    new = text.split(START)[0] + START + "\n" + block + "\n" + END + text.split(END)[1]
    Path(args.readme).write_text(new)
    print(f"Updated the Results section of {args.readme}:\n\n{block}")


if __name__ == "__main__":
    main()
