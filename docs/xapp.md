# The sleep xApp on OAI + FlexRIC

What runs where:

```
gNB + UE (OAI, --rfsim)  --E2-->  near-RT RIC (FlexRIC)  -->  KPM monitor xApp prints PRB use
                                                                   |
                                                                   v
                                     xapp/kpm_log_bridge.py  ->  SleepLoop  ->  forecast service (Docker)
                                                                   |
                                                                   v
                                         decision logged in results/xapp_decisions.csv + Grafana
```

## Steps on the VM

1. **Start the forecast service** (from the `monitoring` folder): `docker compose up -d --build`. Check with `curl localhost:8000/health`.
2. **Start the RIC, the gNB and the UE** as in your OAI/FlexRIC setup. The UE must be attached and pinging.
3. **Run the KPM monitor through the bridge** (from your FlexRIC folder; the monitor's path depends on your version):

   ```
   ./build/examples/xApp/c/monitor/xapp_kpm_moni | python ~/ran-energy-saver/xapp/kpm_log_bridge.py --square 5077 --bucket 60 --echo
   ```

   Each 60 seconds of KPM reports counts as one "hour". You'll see lines like:

   ```
   [xApp] Mon 03:00  cell 1  KPM load 12.0%  forecast 17% of site  ->  SLEEP capacity cell
   ```

4. **Watch Grafana** at `http://<vm-ip>:3000`, dashboard "RAN energy saver" (user admin, password admin).
5. **Screenshot** the terminal and the dashboard for the README and your article.

## If the bridge says "No PRB measurements found"

Run with `--echo` and look at how the monitor prints PRB use. Check which measurements your build reports (OAI often reports `RRU.PrbTotDl`, `RRU.PrbTotUl`, `DRB.UEThpDl`). Then change the patterns at the top of `xapp/kpm_log_bridge.py` to match. The rest needs no change.

## Why the traffic comes from Milan

rfsim has one cell and a single test UE, so its load is tiny and doesn't follow a daily pattern. The bridge uses the live KPM numbers to drive the loop's clock, and keeps them in the log to show the wiring works. It replays a real Milan square's traffic for the forecast and the decision. In a real network, you'd use the KPM load itself.
