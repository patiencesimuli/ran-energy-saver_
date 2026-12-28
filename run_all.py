#!/usr/bin/env python3
"""Runs every step in order. From the ran-energy-saver folder:

    python run_all.py                    # your real data (run prepare_data.py first)
    python run_all.py --viavi path/to/CellReports.csv   # also calibrate power with Viavi
    python run_all.py --lstm             # also train the LSTM (needs PyTorch; slow without a GPU)
    python run_all.py --fake             # try everything on made-up data first (nothing real is touched)
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(cmd):
    print(f"\n{'=' * 70}\n$ {' '.join(cmd)}\n{'=' * 70}", flush=True)
    t = time.time()
    r = subprocess.run([sys.executable] + cmd, cwd=HERE)
    if r.returncode != 0:
        sys.exit(f"\nStopped: '{' '.join(cmd)}' failed (see the message above).")
    print(f"({time.time() - t:.0f} s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--viavi", type=Path)
    ap.add_argument("--lstm", action="store_true")
    args = ap.parse_args()

    if args.fake:
        cfg = HERE / "config_fake.yaml"
        text = (HERE / "config.yaml").read_text()
        for k in ("data", "results", "models"):
            text = text.replace(f"  {k}: {k} ", f"  {k}: {k}_fake ")
        text = text.replace("calibration_file: results/", "calibration_file: results_fake/")
        cfg.write_text(text)
        run(["tests/make_fake_data.py", "--data", "data_fake"])
        c, data, out = ["--config", str(cfg)], "data_fake", "results_fake"
    else:
        c, data, out = [], "data", "results"
        if not (HERE / data / "processed" / "hourly_100_squares.parquet").exists():
            sys.exit("No data yet. Run:  python prepare_data.py   (or try:  python run_all.py --fake)")

    run(["baseline_forecast.py", "--data", data, "--out", out])
    run(["train_lgbm.py", *c])
    run(["cross_validate.py", *c])
    if args.lstm:
        run(["train_lstm.py", *c])
    if args.viavi:
        run(["viavi_power.py", "--cells", str(args.viavi), *c])
    run(["sleep_policy.py", *c])
    run(["energy_curve.py", *c])
    run(["replay_loop.py", "--local", *c])
    if not args.fake:
        run(["make_report.py", *c])
    run(["linkedin_kit.py", *(["--fake"] if args.fake else [])])
    print(f"\nAll done. Charts and tables are in {out}/." +
          ("" if args.fake else " README.md now has your results.") +
          f" LinkedIn images and posts are in {'linkedin_fake' if args.fake else 'linkedin'}/.")


if __name__ == "__main__":
    main()
