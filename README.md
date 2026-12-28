# RAN energy saver: forecast-driven cell sleep for O-RAN

Mobile sites burn power all night, even when almost nobody is using them. This project forecasts each cell's traffic with machine learning and puts **capacity cells** to sleep in quiet hours, while a **coverage cell** keeps everyone connected. The forecast runs as a service that an O-RAN **xApp** calls in a closed loop.

Built by Patience Simuli Simiyu (Machine Learning Engineer, RAN, Safaricom PLC) as an open, reproducible demo on public data.

![Architecture](docs/architecture.png)

## Results

<!-- RESULTS START -->
- **Forecast:** 1 hour ahead, LightGBM's error (WAPE) is **8.7%**, against 14.8% for 'same hour last week': **42% smaller**. It beats the baseline on 99% of squares. 6 hours ahead: 12.9%.
- **Cross-validation** (rolling origin, LightGBM vs baseline, WAPE): 1 h: 8.3% vs 14.4%, 3 h: 10.9% vs 14.4%, 6 h: 11.9% vs 14.4%.
- **Energy:** at the operating point (threshold 45% of site capacity), the capacity cell sleeps 65% of hours and the site saves **11.0%** of radio energy, with **0.13%** of traffic at risk. The baseline forecast saves 10.4% and a perfect forecast 11.0% within the same risk budget. Power model: EARTH.
- **Closed loop, replayed through the forecast service:** energy saved square 1276: 13.2%, square 3373: 4.5%, square 4569: 18.5%.

![Forecast vs real traffic](results/lgbm_forecast_3_squares.png)
![Sleep policy on three squares](results/sleep_policy_3_squares.png)
![Energy saved vs traffic at risk](results/energy_curve.png)
<!-- RESULTS END -->

## Data

- **Telecom Italia Big Data Challenge, Milan (Nov–Dec 2013):** internet activity for a 100 × 100 grid of squares (about 235 m each), every 10 minutes. I use four full weeks (4 Nov – 1 Dec) and 100 squares, 10 from each traffic decile, so quiet and busy areas are equally represented. Each square stands in for one site.
- **Viavi simulated O-RAN dataset (optional):** per-cell PRB use and average power, used to calibrate the power model.

## Method

1. **Baseline:** "same hour last week". Any model has to beat this to be worth it.
2. **LightGBM:** hour of day, weekday, traffic 1 h / 24 h / 168 h before, and rolling averages. One model per horizon, 1 to 6 hours ahead. Squares are scaled by their own average, so one model serves quiet and busy areas.
3. **Rolling-origin cross-validation:** 4 folds in the last 2 weeks, retraining on the past each time; 1, 3 and 6 hours ahead.
4. **LSTM:** reads the past 168 hours and forecasts the next 6, with a direct shortcut to "same hour last week".
5. **Sleep policy:** each site has a coverage cell (always on) and a capacity cell. The capacity cell sleeps when the forecast stays below a threshold for 2 hours, and wakes when the forecast rises or real load nears the coverage cell's limit.
6. **Energy curve:** EARTH power model per cell (or a Viavi fit). Sweeping the threshold gives energy saved against traffic at risk; the operating point is the most saving within a 0.5% risk budget.
7. **Service and loop:** FastAPI `/forecast` endpoint in Docker; a replay loop and a KPM adapter run the same rule live; Prometheus + Grafana show it.

## How to run

```bash
python -m pip install -r requirements.txt
python run_all.py --fake                 # 1. check everything works on made-up data (2 minutes)
python prepare_data.py                   # 2. download and prepare the Milan data (once)
python run_all.py                        # 3. every step on the real data; fills the Results above
python run_all.py --viavi CellReports.csv --lstm   # optional extras
```

Or one step at a time: `baseline_forecast.py`, `train_lgbm.py`, `cross_validate.py`, `train_lstm.py`, `viavi_power.py`, `sleep_policy.py`, `energy_curve.py`, `replay_loop.py`, `make_report.py`. All settings live in `config.yaml`.

**Live demo with Grafana:**

```bash
cd monitoring && docker compose up -d --build   # forecast service + Prometheus + Grafana
cd .. && python replay_loop.py --speed 1         # one simulated hour per second
# open http://localhost:3000  (admin / admin), dashboard "RAN energy saver"
```

**On OAI + FlexRIC:** see [docs/xapp.md](docs/xapp.md). **The rApp version:** see [docs/rapp.md](docs/rapp.md).

## Project layout

```
config.yaml              all settings
prepare_data.py          Milan data -> data/processed/hourly_100_squares.parquet
baseline_forecast.py     same-hour-last-week baseline
train_lgbm.py            LightGBM, 1-6 h ahead; saves models/ for the service
cross_validate.py        rolling-origin CV
train_lstm.py            LSTM (PyTorch; Colab-friendly)
viavi_power.py           power model calibration from Viavi counters
sleep_policy.py          the sleep rule on 3 squares
energy_curve.py          energy saved vs traffic at risk; writes the results paragraph
replay_loop.py           closed loop replayed through the service
make_report.py           fills the Results section above
linkedin_kit.py          LinkedIn images, carousel.pdf and posts from your results
src/ransaver/            shared code: data, features, metrics, site and power model
service/                 FastAPI forecast service
xapp/                    KPM adapter and FlexRIC log bridge
monitoring/              docker compose: service + Prometheus + Grafana
docs/                    architecture, xApp and rApp notes
tests/                   fake data generator, service test
```

## Limits

- Each Milan square is treated as one two-cell site, sized so its busiest training hour is 80% full. Real sites differ.
- Power figures come from a model (EARTH, or a fit on Viavi's simulated counters), so they show the size of the saving, not a measurement.
- In rfsim, the xApp logs its sleep decisions rather than switching a real cell.

## License

MIT
