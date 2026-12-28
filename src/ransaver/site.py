"""A simple site model: one coverage cell that never sleeps, one capacity cell that can sleep.

Load is the share of the whole site's capacity that the traffic needs (0 = empty, 1 = full).
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class PowerModel:
    """Watts drawn by one cell. EARTH model by default; straight-line fit from Viavi if calibrated."""
    idle_w: float          # power at zero load
    slope_w: float         # extra power at full load
    sleep_w: float         # power while asleep
    source: str = "EARTH"

    def on(self, load):
        return self.idle_w + self.slope_w * np.clip(load, 0, 1)

    @classmethod
    def from_config(cls, cfg: dict) -> "PowerModel":
        p = cfg["power"]
        cal = Path(p.get("calibration_file", ""))
        if cal.is_file():
            c = json.loads(cal.read_text())
            return cls(c["idle_w"], c["slope_w"], c["sleep_w"], source=c.get("source", "Viavi"))
        n = p["n_trx"]
        return cls(n * p["p0"], n * p["delta_p"] * p["p_max"], n * p["p_sleep"], source="EARTH")


def site_capacity(df: pd.DataFrame, start: pd.Timestamp, cfg: dict) -> pd.Series:
    """Traffic a whole site can carry, per square: busiest training hour = peak_utilisation of capacity."""
    train = df[(df["hour"] < start) & ~df["is_gap"]]
    peak = train.groupby("square")["traffic"].max().clip(lower=1e-6)
    return peak / cfg["site"]["peak_utilisation"]


class SleepController:
    """The sleep rule, one decision per hour. Used by the offline tests, the replay loop and the xApp adapter."""

    def __init__(self, capacity: float, cfg: dict, sleep_threshold=None):
        pol, site = cfg["policy"], cfg["site"]
        self.capacity = capacity
        self.threshold = pol["sleep_threshold"] if sleep_threshold is None else sleep_threshold
        self.wake = self.threshold + pol["wake_margin"]
        self.min_quiet = pol["min_quiet_hours"]
        self.guard = pol.get("guard", True)
        self.guard_traffic = pol["guard_level"] * site["coverage_share"] * capacity
        self.asleep, self.quiet = False, 0

    def step(self, forecast_next: float, actual_now: float) -> bool:
        """Decide the capacity cell's state for the next hour. True = asleep."""
        f_load = forecast_next / self.capacity
        if self.asleep:
            if f_load > self.wake or (self.guard and actual_now > self.guard_traffic):
                self.asleep, self.quiet = False, 0
        else:
            self.quiet = self.quiet + 1 if f_load < self.threshold else 0
            if self.quiet >= self.min_quiet:
                self.asleep = True
        return self.asleep


def hour_energy(demand: float, asleep: bool, capacity: float, cfg: dict, power: PowerModel):
    """Watt-hours for one hour: (always-on, with policy, traffic at risk)."""
    cov_cap = cfg["site"]["coverage_share"] * capacity
    load = demand / capacity
    always_on = 2 * power.on(load)                 # both cells on, sharing the load
    if not asleep:
        return always_on, always_on, 0.0
    carried = min(demand, cov_cap)                 # the coverage cell carries what it can
    return always_on, power.on(carried / cov_cap) + power.sleep_w, demand - carried


def run_policy(actual, forecast, capacity: float, cfg: dict, power: PowerModel,
               sleep_threshold=None) -> tuple[dict, pd.DataFrame]:
    """Run the rule over a whole series. forecast[t] is the forecast for hour t, made one hour earlier.

    The decision for hour t uses only forecasts up to t and real traffic up to t-1.
    """
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    ctl = SleepController(capacity, cfg, sleep_threshold)
    rows = []
    for t in range(len(actual)):
        asleep = ctl.step(forecast[t], actual[t - 1] if t > 0 else actual[t])
        on_wh, pol_wh, risk = hour_energy(actual[t], asleep, capacity, cfg, power)
        rows.append((actual[t], forecast[t], actual[t] / capacity, forecast[t] / capacity, int(asleep), on_wh, pol_wh, risk))
    log = pd.DataFrame(rows, columns=["actual", "forecast", "load", "forecast_load", "capacity_asleep",
                                      "always_on_wh", "policy_wh", "traffic_at_risk"])
    return summarise(log), log


def summarise(log: pd.DataFrame) -> dict:
    total = log["actual"].sum()
    return {
        "energy_saved_pct": float((1 - log["policy_wh"].sum() / log["always_on_wh"].sum()) * 100),
        "traffic_at_risk_pct": float(log["traffic_at_risk"].sum() / total * 100) if total > 0 else 0.0,
        "sleep_hours_pct": float(log["capacity_asleep"].mean() * 100),
        "always_on_kwh": float(log["always_on_wh"].sum() / 1000),
        "policy_kwh": float(log["policy_wh"].sum() / 1000),
    }
