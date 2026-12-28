#!/usr/bin/env python3
"""Closed loop, replayed: what the xApp will do, run against the forecast service.

What it does, in plain words:
  It replays the 2 test weeks hour by hour, as if the network were live:
    1. "measure": take the real traffic of each square up to now (in the real xApp, this comes from KPM reports)
    2. "forecast": ask the forecast service for the next hour
    3. "decide": apply the sleep rule (same code as sleep_policy.py, settings in config.yaml)
    4. "act": record the decision and the energy it saves (in the real xApp, a control message)
    5. "report": send the numbers to the service, so Grafana can draw them live

Run the service first (in another terminal):  uvicorn service.app:app --port 8000
Then:  python replay_loop.py                    (as fast as possible)
       python replay_loop.py --speed 1          (one simulated hour per second, nice to watch in Grafana)
No service running? Use --local to call the model directly.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from ransaver.data import load_config, load_hourly, paths, test_start  # noqa: E402
from ransaver.report import update_summary  # noqa: E402
from ransaver.site import PowerModel, SleepController, hour_energy, summarise  # noqa: E402


def make_client(url, local, config=None):
    if local:
        import os
        if config:
            os.environ["RANSAVER_CONFIG"] = str(config)   # the in-process service reads the same settings
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from fastapi.testclient import TestClient
        from service.app import app
        return TestClient(app), ""
    import httpx
    return httpx.Client(timeout=10), url.rstrip("/")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--local", action="store_true", help="call the model in-process instead of over HTTP")
    ap.add_argument("--squares", type=int, nargs="*", help="square IDs (default: one quiet, one middle, one busy)")
    ap.add_argument("--speed", type=float, default=0.0, help="seconds to wait per simulated hour")
    ap.add_argument("--hours", type=int, default=None, help="stop after this many hours")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P = paths(cfg)
    power = PowerModel.from_config(cfg)
    capacity = {int(k): v for k, v in json.loads((P["models"] / "capacity.json").read_text()).items()}

    df = load_hourly(cfg)
    start = test_start(df, cfg)
    groups = df.groupby("square")["group"].first()
    squares = args.squares or [list(groups[groups == g].index)[len(groups[groups == g]) // 2] for g in (2, 5, 9)
                               if (groups == g).any()]
    series = {sq: df[df["square"] == sq].set_index("hour")["traffic"].sort_index() for sq in squares}
    hours = [h for h in series[squares[0]].index if h >= start - pd.Timedelta(hours=1)][:-1]
    if args.hours:
        hours = hours[:args.hours]

    client, base = make_client(args.url, args.local, args.config)
    try:
        client.get(f"{base}/health").raise_for_status()
    except Exception as e:
        sys.exit(f"Can't reach the forecast service at {args.url} ({e}).\n"
                 "Start it with:  uvicorn service.app:app --port 8000   or run this with --local")

    ctl = {sq: SleepController(capacity[sq], cfg) for sq in squares}
    totals = {sq: [0.0, 0.0] for sq in squares}
    log = []
    print(f"Replaying {len(hours)} hours for squares {squares} (power model: {power.source})")
    for i, now in enumerate(hours):
        nxt = now + pd.Timedelta(hours=1)
        for sq in squares:
            s = series[sq]
            hist = s[:now].tail(400)
            r = client.post(f"{base}/forecast", json={"square": sq, "last_hour": now.isoformat(),
                                                       "history": hist.tolist(), "horizons": [1]})
            r.raise_for_status()
            fc = r.json()["forecasts"][0]["traffic"]
            asleep = ctl[sq].step(fc, hist.iloc[-1])
            actual = float(s[nxt])
            on_wh, pol_wh, risk = hour_energy(actual, asleep, capacity[sq], cfg, power)
            totals[sq][0] += on_wh
            totals[sq][1] += pol_wh
            saved_pct = (1 - totals[sq][1] / totals[sq][0]) * 100
            client.post(f"{base}/report", json={
                "square": sq, "load": actual / capacity[sq], "forecast_load": fc / capacity[sq],
                "capacity_asleep": asleep, "energy_saved_pct": saved_pct,
                "energy_saved_kwh": (totals[sq][0] - totals[sq][1]) / 1000})
            log.append({"hour": nxt, "square": sq, "actual": actual, "forecast": fc, "load": actual / capacity[sq],
                        "forecast_load": fc / capacity[sq], "capacity_asleep": int(asleep),
                        "always_on_wh": on_wh, "policy_wh": pol_wh, "traffic_at_risk": risk})
        if (i + 1) % 48 == 0 or i == len(hours) - 1:
            print(f"  {nxt:%a %d %b %H:00}: " + ", ".join(
                f"sq {sq} saved {(1 - totals[sq][1] / totals[sq][0]) * 100:.1f}%" for sq in squares))
        if args.speed:
            time.sleep(args.speed)

    log = pd.DataFrame(log)
    log.to_csv(P["results"] / "replay_log.csv", index=False)
    res = {int(sq): summarise(g) for sq, g in log.groupby("square")}
    update_summary(P["results"], "replay_loop", {str(k): v for k, v in res.items()})
    print("\nDone. Per square:")
    for sq, r in res.items():
        print(f"  square {sq}: energy saved {r['energy_saved_pct']:.1f}%, traffic at risk {r['traffic_at_risk_pct']:.2f}%, "
              f"capacity cell asleep {r['sleep_hours_pct']:.0f}% of hours")
    print(f"Saved {P['results'] / 'replay_log.csv'}")


if __name__ == "__main__":
    main()
