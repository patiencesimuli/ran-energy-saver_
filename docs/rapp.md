# Running the same logic as an rApp

![Architecture](architecture.png)

## The idea in one paragraph

O-RAN has two control loops. The **near-RT RIC** runs **xApps** that react in 10 ms to 1 s. The **non-RT RIC**, inside the SMO, runs **rApps** that think in minutes to days. Saving energy needs both. The slow part is learning how quiet each cell gets and how careful it should be. The fast part is switching a cell off and on at the right moment. This project's sleep xApp is the fast part. The rApp described here is the slow part.

## What the rApp does

| Every... | The rApp... | Using... |
|---|---|---|
| week | retrains the traffic forecast on the latest counters | `train_lgbm.py` |
| week | re-runs the energy curve per cell and picks each cell's sleep threshold within a risk budget | `energy_curve.py` |
| week | sends each cell's threshold and quiet-hours rule to the xApp as an **A1 policy** | A1 interface |
| day | checks traffic at risk and energy saved per cell; tightens the threshold for any cell that went over budget | `results/summary.json` |

## The A1 policy it would send

```json
{
  "policy_type": "ran-energy-saver/sleep-threshold/v1",
  "scope": {"cell_id": "S5077/C2"},
  "statement": {
    "sleep_threshold": 0.30,
    "min_quiet_hours": 2,
    "wake_margin": 0.05,
    "risk_budget_pct": 0.5
  }
}
```

The xApp reads these four numbers instead of `config.yaml`. Everything else stays the same.

## Why split the work this way

- **Retraining is slow and needs history.** Weeks of counters live in the SMO (collected over O1), not in the near-RT RIC.
- **Switching must be fast and local.** The xApp sees load every second over E2 and can wake a cell before users notice.
- **Safety stays in the fast loop.** Even if the rApp's threshold is wrong, the xApp's guard wakes the capacity cell as soon as real load nears what the coverage cell can carry.

## How I'd build it next

1. Package `train_lgbm.py` and `energy_curve.py` as one job that reads counters from the SMO's data store.
2. Run it in the O-RAN SC non-RT RIC (rApp catalogue + A1 policy management service).
3. Add an A1 policy type for the four numbers above and make the xApp subscribe to it.
4. Show the loop on the Grafana dashboard: threshold per cell, energy saved, traffic at risk.

## Honest limits today

- Cell switching is logged, not sent. The rfsim setup has one cell and no standard cell-sleep control, so the xApp records each decision. In a real network this would be an E2SM-RC control or an O1 configuration change.
- Power numbers come from the EARTH model, or from a fit on Viavi's simulated counters. They show the size of the saving, not a measurement from live sites.
