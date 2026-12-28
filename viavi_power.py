#!/usr/bin/env python3
"""Step: calibrate the power model with Viavi's average-power counter.

What it does, in plain words:
  The energy curve uses a textbook power model (EARTH). Viavi's simulated cells report how much
  power each cell draws and how loaded it is. This script fits a straight line through those
  numbers (power = idle part + slope x load), so the energy curve uses Viavi-like numbers instead.

Run it with the path to your CellReports.csv:
    python viavi_power.py --cells path/to/CellReports.csv
If it can't find the right columns, it prints them all. Then tell it which to use:
    python viavi_power.py --cells CellReports.csv --power-col "PEE.AvgPower" --load-col "RRU.PrbUsedDl"
After this, re-run:  python energy_curve.py
"""
import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ransaver.data import load_config, paths  # noqa: E402
from ransaver.report import update_summary  # noqa: E402


def find(cols, patterns):
    for pat in patterns:
        for c in cols:
            if re.search(pat, c, flags=re.I):
                return c
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", type=Path, required=True, help="Viavi CellReports.csv")
    ap.add_argument("--power-col", help="column with average power per cell")
    ap.add_argument("--load-col", help="column with PRB use (or a ready-made load 0-1 / 0-100)")
    ap.add_argument("--avail-col", help="column with available PRBs, if load = used / available")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = paths(cfg)

    if not args.cells.exists():
        sys.exit(f"Can't find {args.cells}")
    df = pd.read_csv(args.cells)
    cols = list(df.columns)
    power_col = args.power_col or find(cols, [r"PEE\.AvgPower", r"avg.?power", r"PEE\.Energy", r"power"])
    used_col = args.load_col or find(cols, [r"RRU\.PrbUsedDl", r"PrbUsed.?Dl", r"RRU\.PrbTotDl", r"prb.*dl", r"load"])
    avail_col = args.avail_col or find(cols, [r"RRU\.PrbAvailDl", r"PrbAvail.?Dl"])
    if not power_col or not used_col:
        print("Couldn't find the power and load columns. These are the columns in your file:\n")
        print("\n".join(f"  {c}" for c in cols))
        sys.exit("\nRe-run with --power-col and --load-col set to the right names.")
    print(f"Power column: {power_col}")
    print(f"Load column:  {used_col}" + (f" / {avail_col}" if avail_col and used_col != avail_col else ""))

    power = pd.to_numeric(df[power_col], errors="coerce")
    used = pd.to_numeric(df[used_col], errors="coerce")
    if avail_col and avail_col != used_col and "Tot" not in used_col:
        load = used / pd.to_numeric(df[avail_col], errors="coerce").replace(0, np.nan)
    else:
        load = used.copy()
        if load.max() > 1.5:                       # looks like a percentage
            load = load / (100.0 if load.max() <= 100 else load.max())
    d = pd.DataFrame({"power": power, "load": load.clip(0, 1)}).dropna()
    if "Energy" in power_col and "Avg" not in power_col:
        print("  Note: this looks like an energy counter, not average power. The fit still works if every "
              "report covers the same length of time; the units will be energy per report.")
    if len(d) < 20:
        sys.exit("Fewer than 20 usable rows: check the column names.")

    med = d["power"].median()
    off = d["power"] < 0.1 * med                     # reports where the cell looks switched off or asleep
    on = d[~off]
    b, a = np.polyfit(on["load"], on["power"], 1)
    fit = a + b * on["load"]
    r2 = 1 - ((on["power"] - fit) ** 2).sum() / ((on["power"] - on["power"].mean()) ** 2).sum()
    p = cfg["power"]
    sleep_w = float(d.loc[off, "power"].median()) if off.sum() >= 5 else float(a * p["p_sleep"] / p["p0"])
    cal = {"idle_w": float(a), "slope_w": float(max(b, 0.0)), "sleep_w": sleep_w,
           "source": f"Viavi fit ({len(on):,} reports, R² {r2:.2f})", "power_col": power_col, "load_col": used_col}
    out = Path(p["calibration_file"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cal, indent=2))
    update_summary(P["results"], "viavi_power", cal)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    sample = on.sample(min(len(on), 5000), random_state=0)
    ax.scatter(sample["load"], sample["power"], s=6, alpha=0.3, color="#1f4e79", label="Viavi cell reports")
    xs = np.linspace(0, 1, 50)
    ax.plot(xs, a + b * xs, color="#e07b39", lw=2, label=f"fit: {a:.1f} + {b:.1f} x load (R² {r2:.2f})")
    ax.set_xlabel("load (share of PRBs used)")
    ax.set_ylabel(f"{power_col}")
    ax.set_title("Viavi: power vs load, used to calibrate the energy model", loc="left", fontsize=11)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(P["results"] / "viavi_power_fit.png", dpi=150)
    plt.close(fig)

    print(f"\nFit: power = {a:.1f} + {b:.1f} x load   (R² {r2:.2f}, {len(on):,} reports; {off.sum():,} looked asleep/off)")
    print(f"Asleep power used: {sleep_w:.1f}")
    print(f"Saved {out} and {P['results'] / 'viavi_power_fit.png'}")
    print("Now re-run:  python energy_curve.py   (it will use these numbers automatically)")


if __name__ == "__main__":
    main()
