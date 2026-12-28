#!/usr/bin/env python3
"""Checks the forecast service gives the same numbers as the offline model.

    RANSAVER_CONFIG=config_fake.yaml python tests/test_service.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from service.app import CFG, app  # noqa: E402

client = TestClient(app)


def main():
    h = client.get("/health").json()
    print("health:", h)
    assert h["horizons"], "no models loaded"

    data = pd.read_parquet(Path(CFG["paths"]["data"]) / "processed" / "hourly_100_squares.parquet")
    preds = pd.read_parquet(Path(CFG["paths"]["results"]) / "test_predictions.parquet")
    row = preds.iloc[len(preds) // 2]
    sq, target = int(row["square"]), pd.Timestamp(row["hour"])
    hist = data[(data["square"] == sq) & (data["hour"] < target)].sort_values("hour")
    body = {"square": sq, "last_hour": (target - pd.Timedelta(hours=1)).isoformat(),
            "history": hist["traffic"].tail(400).tolist(), "horizons": [1, 3, 6]}
    r = client.post("/forecast", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    svc = out["forecasts"][0]["traffic"]
    print(f"square {sq}, {target}: service {svc:.3f} vs offline {row['lgbm']:.3f}; sleep advised: {out['sleep_advised']}")
    assert np.isclose(svc, row["lgbm"], rtol=1e-6), "service and offline model disagree"

    assert client.post("/forecast", json={**body, "history": body["history"][:10]}).status_code == 422
    assert client.post("/forecast", json={**body, "square": -1}).status_code == 404
    rep = {"square": sq, "load": 0.3, "forecast_load": 0.25, "capacity_asleep": True, "energy_saved_pct": 12.0}
    assert client.post("/report", json=rep).status_code == 200
    m = client.get("/metrics").text
    assert f'ran_capacity_asleep{{square="{sq}"}} 1.0' in m
    print("all service checks passed")


if __name__ == "__main__":
    main()
