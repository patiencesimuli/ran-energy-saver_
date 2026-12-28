#!/usr/bin/env python3
"""Step: a small LSTM that reads the past week and forecasts the next 6 hours, compared with LightGBM.

What it does, in plain words:
  1. Cuts each square's traffic into windows: 168 hours in (one week), 6 hours out.
  2. Trains one small LSTM on the training weeks (all squares together, each on its own scale).
  3. Grades it on the 2 test weeks, 1 to 6 hours ahead, next to LightGBM's numbers.
  4. Says which model to keep.

Run it after train_lgbm.py:
    python train_lstm.py
Slow on your laptop? Use Google Colab (free GPU):
    upload this folder (with data/processed/hourly_100_squares.parquet and results/lgbm_horizons.csv),
    then run:  !pip install pyyaml lightgbm  and  !python train_lstm.py
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import torch
    from torch import nn
except ImportError:
    sys.exit("PyTorch is not installed. Run:  python -m pip install torch   (or use Google Colab, where it is ready)")

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ransaver.data import load_config, load_hourly, paths, square_scale, test_start  # noqa: E402
from ransaver.metrics import scores  # noqa: E402
from ransaver.report import update_summary  # noqa: E402

IN_HOURS, OUT_HOURS = 168, 6


class TrafficLSTM(nn.Module):
    def __init__(self, n_inputs=5, hidden=64, out=OUT_HOURS):
        super().__init__()
        self.lstm = nn.LSTM(n_inputs, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + out, hidden), nn.ReLU(), nn.Linear(hidden, out))

    def forward(self, x):
        # the first 6 hours of the window are exactly "same hour last week" for the 6 hours we forecast;
        # the LSTM learns a correction on top of them
        last_week = x[:, :OUT_HOURS, 0]
        _, (h, _) = self.lstm(x)
        return last_week + self.head(torch.cat([h[-1], last_week], dim=1))


def build_windows(df, scale, start):
    """Returns train and test arrays. Inputs per hour: scaled traffic, hour (sin, cos), weekday (sin, cos)."""
    Xtr, Ytr, Xte, Yte, meta = [], [], [], [], []
    for sq, g in df.groupby("square"):
        g = g.sort_values("hour")
        hours = pd.DatetimeIndex(g["hour"])
        y = (g["traffic"] / scale[sq]).to_numpy(np.float32)
        gap = g["is_gap"].to_numpy(bool)
        hod, dow = hours.hour.to_numpy(), hours.day_of_week.to_numpy()
        feats = np.stack([y, np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24),
                          np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)], axis=1).astype(np.float32)
        for o in range(IN_HOURS, len(y) - OUT_HOURS + 1):     # o = first hour to forecast
            target_hours = hours[o:o + OUT_HOURS]
            x, t = feats[o - IN_HOURS:o], y[o:o + OUT_HOURS]
            if target_hours[-1] < start:
                if not gap[o:o + OUT_HOURS].any():
                    Xtr.append(x); Ytr.append(t)
            elif target_hours[0] >= start:
                Xte.append(x); Yte.append(t)
                meta.append((sq, target_hours[0], gap[o:o + OUT_HOURS].copy()))
    return (np.array(Xtr), np.array(Ytr), np.array(Xte), np.array(Yte), meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=64)
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = paths(cfg)
    torch.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Step 1 of 4: building 168-hour windows")
    df = load_hourly(cfg)
    start = test_start(df, cfg)
    scale = square_scale(df, start)
    Xtr, Ytr, Xte, Yte, meta = build_windows(df, scale, start)
    print(f"  {len(Xtr):,} training windows, {len(Xte):,} test windows, on {device}")

    # last 10% of training windows (in time order per square, shuffled across squares) for early stopping
    idx = np.random.permutation(len(Xtr))
    n_val = max(1, len(idx) // 10)
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    to_t = lambda a: torch.tensor(a, device=device)  # noqa: E731
    Xt, Yt, Xv, Yv = to_t(Xtr[tr_idx]), to_t(Ytr[tr_idx]), to_t(Xtr[val_idx]), to_t(Ytr[val_idx])

    print("Step 2 of 4: training")
    model = TrafficLSTM(hidden=args.hidden).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.L1Loss()
    best, best_state, patience = np.inf, None, 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(Xt), device=device)
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = loss_fn(model(Xt[b]), Yt[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(Xv), Yv).item()
        print(f"  epoch {epoch:2d}: validation error {val:.4f}  ({time.time() - t0:.0f} s)")
        if val < best - 1e-4:
            best, best_state, patience = val, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 4:
                print("  stopped early: no improvement for 4 epochs")
                break
    model.load_state_dict(best_state)
    torch.save(model.state_dict(), P["models"] / "lstm.pt")

    print("Step 3 of 4: grading on the test weeks")
    model.eval()
    with torch.no_grad():
        pred = np.concatenate([model(to_t(Xte[i:i + 2048])).cpu().numpy() for i in range(0, len(Xte), 2048)])
    rows = []
    sq_scale = np.array([scale[m[0]] for m in meta])
    gaps = np.array([m[2] for m in meta])
    for h in range(1, OUT_HOURS + 1):
        keep = ~gaps[:, h - 1]
        actual = Yte[keep, h - 1] * sq_scale[keep]
        fc = np.clip(pred[keep, h - 1], 0, None) * sq_scale[keep]
        s = scores(actual, fc, sq_scale[keep])
        rows.append({"horizon_h": h, "lstm_WAPE_pct": s["WAPE_pct"], "lstm_MAPE_pct": s["MAPE_pct"]})
    table = pd.DataFrame(rows)
    lgbm_file = P["results"] / "lgbm_horizons.csv"
    if lgbm_file.exists():
        table = table.merge(pd.read_csv(lgbm_file)[["horizon_h", "lgbm_WAPE_pct", "baseline_WAPE_pct"]], on="horizon_h")
    table = table.round(2)
    table.to_csv(P["results"] / "lstm_vs_lgbm.csv", index=False)

    print("Step 4 of 4: which model to keep")
    print(table.to_string(index=False))
    if "lgbm_WAPE_pct" in table:
        lstm_mean, lgbm_mean = table["lstm_WAPE_pct"].mean(), table["lgbm_WAPE_pct"].mean()
        winner = "LSTM" if lstm_mean < lgbm_mean else "LightGBM"
        print(f"\nAverage WAPE over 1-6 h: LSTM {lstm_mean:.1f}%  vs  LightGBM {lgbm_mean:.1f}%  ->  keep {winner}")
        (P["results"] / "best_model.txt").write_text(winner + "\n")
        update_summary(P["results"], "lstm", {"lstm_wape_1h_pct": float(table.iloc[0]["lstm_WAPE_pct"]),
                                              "lstm_avg_wape_pct": float(lstm_mean),
                                              "lgbm_avg_wape_pct": float(lgbm_mean), "winner": winner})
    print(f"\nSaved {P['results'] / 'lstm_vs_lgbm.csv'} and {P['models'] / 'lstm.pt'}")


if __name__ == "__main__":
    main()
