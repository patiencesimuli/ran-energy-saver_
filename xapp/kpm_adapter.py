"""Bridge from FlexRIC KPM reports to the forecast service and the sleep rule.

How it fits:
    KPM report (PRB use per cell)  ->  on_kpm()  ->  bucket into "hours"  ->  /forecast  ->  SleepController
    ->  decision (sleep / wake)  ->  log it (and, in a real network, send the control message)

In rfsim there is only one tiny cell with almost no traffic, so for the demo each bucket of
`bucket_s` seconds counts as one "hour", and the history starts with a real Milan week for the
square you choose. That way the forecast and the decision are realistic, and the KPM numbers
you see come live from your gNB.

Use it inside FlexRIC's Python KPM monitor example (see docs/xapp.md for the exact steps):

    import sys; sys.path.insert(0, "/path/to/ran-energy-saver/xapp")
    from kpm_adapter import SleepLoop
    loop = SleepLoop("http://localhost:8000", square=5077, data_dir="/path/to/ran-energy-saver/data")
    ...
    # in the KPM indication callback, once you have the PRB numbers for a cell:
    loop.on_kpm(cell_id, prb_used_dl, prb_avail_dl)
"""
import csv
import sys
import time
from pathlib import Path

import httpx
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ransaver.site import SleepController  # noqa: E402


class SleepLoop:
    def __init__(self, service_url, square, data_dir=None, bucket_s=60.0, config=None,
                 log_file="results/xapp_decisions.csv", client=None):
        self.url = service_url.rstrip("/")
        self.http = client or httpx.Client(timeout=5)
        self.square = square
        self.bucket_s = bucket_s
        cfg = yaml.safe_load(open(config or ROOT / "config.yaml"))
        health = self.http.get(f"{self.url}/health").json()
        if not health.get("horizons"):
            raise RuntimeError(f"Forecast service has no models: {health}")
        data_dir = Path(data_dir or ROOT / cfg["paths"]["data"])
        df = pd.read_parquet(data_dir / "processed" / "hourly_100_squares.parquet")
        s = df[df["square"] == square].sort_values("hour").set_index("hour")["traffic"]
        if s.empty:
            raise ValueError(f"Square {square} is not in your data")
        self.series = s                                   # real Milan hours, replayed one per bucket
        self.pos = min(len(s) - 2, max(400, len(s) - 14 * 24))   # start at the test weeks
        self.history = s.iloc[self.pos - 400:self.pos + 1].tolist()
        self.clock = s.index[self.pos]                    # simulated time of the last value
        self.capacity = self.http.post(f"{self.url}/forecast", json={
            "square": square, "last_hour": self.clock.isoformat(), "history": self.history,
            "horizons": [1]}).json()["site_capacity"]
        self.ctl = SleepController(self.capacity, cfg)
        self.bucket, self.bucket_start = [], None
        self.next_forecast = None
        self.log_file = Path(log_file)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_file.exists():
            with open(self.log_file, "w", newline="") as f:
                csv.writer(f).writerow(["wall_time", "sim_hour", "cell_id", "kpm_prb_load", "traffic_used",
                                        "forecast_next", "decision"])

    def on_kpm(self, cell_id, prb_used, prb_avail=None, now=None):
        """Call this for every KPM report. Returns the decision when a bucket closes, else None."""
        now = now or time.time()
        load = prb_used / prb_avail if prb_avail else float(prb_used)
        if load > 1.5:                                    # given as a percentage
            load /= 100.0
        if self.bucket_start is None:
            self.bucket_start = now
        self.bucket.append(load)
        if now - self.bucket_start < self.bucket_s:
            return None
        kpm_load = sum(self.bucket) / len(self.bucket)
        self.bucket, self.bucket_start = [], now
        return self._close_hour(cell_id, kpm_load)

    def _close_hour(self, cell_id, kpm_load):
        # Demo mapping: the next real Milan hour stands in for this hour's traffic (rfsim traffic is too small);
        # the live KPM load goes in the log so you can show the wiring works.
        self.pos = self.pos + 1 if self.pos + 1 < len(self.series) else 400     # loop back at the end
        actual = float(self.series.iloc[self.pos])
        self.history = self.series.iloc[self.pos - 400:self.pos + 1].tolist()
        self.clock = self.series.index[self.pos]
        r = self.http.post(f"{self.url}/forecast", json={"square": self.square, "last_hour": self.clock.isoformat(),
                                                          "history": self.history, "horizons": [1]})
        r.raise_for_status()
        self.next_forecast = r.json()["forecasts"][0]["traffic"]
        asleep = self.ctl.step(self.next_forecast, actual)
        decision = "SLEEP capacity cell" if asleep else "capacity cell ON"
        self.http.post(f"{self.url}/report", json={
            "square": self.square, "load": actual / self.capacity, "forecast_load": self.next_forecast / self.capacity,
            "capacity_asleep": asleep, "energy_saved_pct": 0.0})
        with open(self.log_file, "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%H:%M:%S"), self.clock.isoformat(), cell_id, round(kpm_load, 4),
                                    round(actual, 2), round(self.next_forecast, 2), decision])
        print(f"[xApp] {self.clock:%a %H:00}  cell {cell_id}  KPM load {kpm_load:.1%}  "
              f"forecast {self.next_forecast / self.capacity:.0%} of site  ->  {decision}")
        # In a real network, this is where the control message goes (E2SM-RC control, or an O1 change).
        return decision
