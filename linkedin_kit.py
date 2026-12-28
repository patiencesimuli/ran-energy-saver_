#!/usr/bin/env python3
"""Make LinkedIn images and posts from YOUR results.

What it does, in plain words:
  1. Reads the results that run_all.py made (summary.json and the CSV logs).
  2. Draws six portrait images (1080 x 1350, the size LinkedIn shows biggest in the feed).
  3. Joins them into carousel.pdf, which you upload as a LinkedIn "document" post.
  4. Writes posts.md: four posts with your real numbers already filled in.

Run it after run_all.py:
    python linkedin_kit.py            # your real run  -> linkedin/
    python linkedin_kit.py --fake     # practice run   -> linkedin_fake/ (every image says PREVIEW)
"""
import argparse
import json
import sys
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from ransaver.data import load_config, paths  # noqa: E402

# Look: white cards, dark text, one blue for the AI. Colours from a colour-blind-checked palette.
INK, INK2, GRID, BG = "#191919", "#666666", "#e6e6e6", "#ffffff"
NAVY, SKY = "#0e2a3a", "#8fc1f0"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#8a8a8a"
W, H, DPI = 10.8, 13.5, 100
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter", "Segoe UI", "Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
})

AUTHOR = "Patience Simuli Simiyu"
ROLE = "ML Engineer, RAN"
FEATURE_WORDS = {
    "lag_168": "the same hour last week", "lag_24": "the same hour yesterday",
    "lag_1": "the hour just before", "lag_2": "two hours before", "lag_3": "three hours before",
    "roll_mean_3": "the last 3 hours' average", "roll_mean_24": "the last day's average",
    "roll_mean_168": "the last week's average", "roll_std_24": "how bumpy the last day was",
    "hour_of_day": "the hour of the day", "weekday": "the day of the week",
}


def period(S):
    """'12 test days' or 'two test weeks', from what energy_curve.py measured."""
    d = S["energy"].get("test_days", 14)
    return "two test weeks" if round(d) == 14 else f"{d:.0f} test days"


def pct(x, small=False):
    """14.47 -> '14.5%'; small numbers keep two decimals so 0.17% does not become 0.2%."""
    if small and abs(x) < 1:
        return f"{x:.2f}%"
    return f"{x:.1f}%"


# ---------- card frame ----------
def new_card(n, total, kicker, title, subtitle, preview, dark=False):
    fig = plt.figure(figsize=(W, H), dpi=DPI, facecolor=NAVY if dark else BG)
    ink, ink2 = ("#ffffff", "#c9d6de") if dark else (INK, INK2)
    fig.text(0.07, 0.945, f"{kicker.upper()}   {n}/{total}", fontsize=15, color=ink2, weight="bold")
    y = 0.905
    for line in textwrap.wrap(title, 30):
        fig.text(0.07, y, line, fontsize=36, color=ink, weight="bold", va="top")
        y -= 0.048
    y -= 0.012
    for line in textwrap.wrap(subtitle, 56):
        fig.text(0.07, y, line, fontsize=19, color=ink2, va="top")
        y -= 0.027
    fig.add_artist(plt.Line2D([0.07, 0.93], [0.062, 0.062], color="#2c4757" if dark else GRID, lw=1.5))
    fig.text(0.07, 0.035, f"{AUTHOR}  ·  {ROLE}", fontsize=15, color=ink2, weight="bold")
    fig.text(0.93, 0.035, "Public Milan data · simulation", fontsize=15, color=ink2, ha="right")
    if preview:
        fig.text(0.5, 0.5, "PREVIEW · PRACTICE DATA", fontsize=58, color="#d93025", alpha=0.22,
                 rotation=35, ha="center", va="center", weight="bold", zorder=100)
    return fig, y


def legend_row(fig, y, items):
    """A row of coloured line swatches with names, so colour is never the only label."""
    x = 0.07
    for name, color, style in items:
        fig.add_artist(plt.Line2D([x, x + 0.045], [y, y], color=color, lw=4, ls=style))
        fig.text(x + 0.055, y, name, fontsize=17, color=INK, va="center")
        x += 0.07 + 0.0135 * len(name)


def save(fig, path):
    fig.savefig(path, dpi=DPI, facecolor=fig.get_facecolor())
    plt.close(fig)
    return path


# ---------- the six cards ----------
def card_headline(S, out, preview, total):
    e, lg = S["energy"], S["lightgbm"]
    fig, _ = new_card(1, total, "RAN energy saver", "I taught a mobile network when to sleep.",
                      "AI traffic forecasts decide when a cell site's extra capacity can switch off. "
                      f"Simulated on real hourly traffic from 100 areas of Milan; results are from {period(S)} the model never saw.", preview, dark=True)
    stats = [(pct(e["energy_saved_pct"]), "less radio energy"),
             (pct(e["traffic_at_risk_pct"], small=True), "of traffic at risk"),
             (pct(lg["wape_1h_pct"]), "forecast error, 1 hour ahead")]
    y = 0.66
    for big, label in stats:
        fig.text(0.07, y, big, fontsize=92, color="#ffffff", weight="bold", va="top")
        fig.text(0.075, y - 0.105, label, fontsize=24, color=SKY, va="top")
        y -= 0.175
    return save(fig, out / "1_headline.png")


def typical_square(preds):
    """The square with the median forecast error: a fair example, not the best one."""
    g = preds.groupby("square").apply(lambda d: (d.lgbm - d.actual).abs().sum() / (d.actual.abs().sum() or float("nan")),
                                      include_groups=False).dropna()
    return int(g.sort_values().index[len(g) // 2])


def card_forecast(S, R, out, preview, total):
    preds = pd.read_parquet(R / "test_predictions.parquet")
    sq = typical_square(preds)
    one = preds[preds.square == sq].sort_values("hour")
    one = one[one.hour < one.hour.min() + pd.Timedelta(days=7)]
    lg = S["lightgbm"]
    if lg["wape_1h_pct"] < lg["baseline_wape_pct"]:
        title = f"My model predicts next-hour traffic within {pct(lg['wape_1h_pct'])} error"
        sub = (f"A simple 'same hour last week' rule gets {pct(lg['baseline_wape_pct'])}. "
               f"The model wins in {lg['squares_beaten_pct']:.0f} of 100 areas. One typical area, one test week:")
    else:
        title = "The simple rule was hard to beat"
        sub = (f"Model {pct(lg['wape_1h_pct'])} error vs 'same hour last week' {pct(lg['baseline_wape_pct'])}. "
               "One typical area, one test week:")
    fig, y = new_card(2, total, "The forecast", title, sub, preview)
    legend_row(fig, y - 0.02, [("Real traffic", GREY, "-"), ("AI forecast", BLUE, "-")])
    ax = fig.add_axes([0.1, 0.14, 0.83, y - 0.21])
    ax.plot(one.hour, one.actual, color=GREY, lw=3)
    ax.plot(one.hour, one.lgbm, color=BLUE, lw=2.5)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a"))
    ax.tick_params(labelsize=16, length=0)
    ax.set_ylabel("Internet traffic per hour (dataset units)", fontsize=15)
    return save(fig, out / "2_forecast.png"), sq


def card_sleep(S, R, out, preview, total, cfg):
    log = pd.read_csv(R / "sleep_policy_log.csv", parse_dates=["hour"])
    per = pd.read_csv(R / "sleep_policy_3_squares.csv")
    row = per.iloc[len(per) // 2]
    sq = int(row.square)
    one = log[log.square == sq].sort_values("hour")
    one = one[one.hour < one.hour.min() + pd.Timedelta(days=3)]
    th = cfg["policy"]["sleep_threshold"]
    title = f"The extra capacity sleeps {row.sleep_hours_pct:.0f}% of the time, mostly at night"
    sub = (f"It switches off only when the forecast stays under {th:.0%} of the site's capacity for "
           f"{cfg['policy']['min_quiet_hours']} hours, and wakes as traffic climbs. One area, three days:")
    fig, y = new_card(3, total, "The sleep policy", title, sub, preview)
    ax = fig.add_axes([0.1, 0.14, 0.83, y - 0.21])
    asleep = one.capacity_asleep.values.astype(bool)
    hours = one.hour.values
    start = None
    for i, a in enumerate(list(asleep) + [False]):
        if a and start is None:
            start = i
        if not a and start is not None:
            ax.axvspan(hours[start], hours[i - 1] + pd.Timedelta(hours=1), color=BLUE, alpha=0.14, lw=0)
            start = None
    ax.plot(one.hour, one.load * 100, color=INK, lw=2.5)
    ax.axhline(th * 100, color=INK2, lw=1.5, ls="--")
    load = one.load.values * 100
    spot = 0
    for i in range(len(load) - 14):            # first 14-hour stretch where the line stays well above the dashed line
        if (load[i:i + 14] >= th * 100 + 6).all():
            spot = i
            break
    ax.text(one.hour.iloc[spot], th * 100 - 2, f"  sleep below {th:.0%}", fontsize=15, color=INK2, ha="left", va="top")
    ax.set_xlim(one.hour.iloc[0], one.hour.iloc[-1])
    ax.set_ylim(0, max(100, one.load.max() * 110))
    ax.grid(axis="y", color=GRID, lw=1)
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M"))
    ax.tick_params(labelsize=15, length=0)
    ax.set_ylabel("Traffic as % of site capacity", fontsize=15)
    fig.text(0.07, y - 0.02, "Blue bands: extra capacity asleep.   Line: traffic.", fontsize=17, color=INK,
             va="center")
    return save(fig, out / "3_sleep.png")


def card_curve(S, R, out, preview, total):
    e = S["energy"]
    curve = pd.read_csv(R / "energy_curve.csv")
    power = "the EARTH power model" if e.get("power_model", "EARTH") == "EARTH" else "power fitted on Viavi data"
    title = f"{pct(e['energy_saved_pct'])} less radio energy, with {pct(e['traffic_at_risk_pct'], small=True)} of traffic at risk"
    sub = (f"Each dot is one sleep setting, from careful to bold. 100 areas, {period(S)}, "
           f"energy from {power}.")
    fig, y = new_card(4, total, "The trade-off", title, sub, preview)
    legend_row(fig, y - 0.02, [("AI forecast", BLUE, "-"), ("Last-week rule", ORANGE, "-"),
                               ("Perfect forecast", INK2, "--")])
    ax = fig.add_axes([0.1, 0.14, 0.83, y - 0.21])
    for name, color in (("LightGBM forecast", BLUE), ("Baseline (last week)", ORANGE)):
        d = curve[curve.forecast == name].sort_values("threshold")
        ax.plot(d.traffic_at_risk_pct, d.energy_saved_pct, color=color, lw=2.5, marker="o", ms=8,
                markeredgecolor=BG, markeredgewidth=2)
    best_perfect = curve[curve.forecast == "Perfect forecast"].energy_saved_pct.max()
    ax.axhline(best_perfect, color=INK2, lw=2, ls="--")
    ax.text(0.01, best_perfect + 0.25, f"perfect forecast: {pct(best_perfect)} with no risk", fontsize=15,
            color=INK2, transform=ax.get_yaxis_transform(), va="bottom")
    ax.plot([e["traffic_at_risk_pct"]], [e["energy_saved_pct"]], "o", ms=20, mfc="none", mec=INK, mew=2.5)
    ax.annotate(f"chosen: {pct(e['energy_saved_pct'])} saved,\n{pct(e['traffic_at_risk_pct'], small=True)} at risk",
                (e["traffic_at_risk_pct"], e["energy_saved_pct"]), xytext=(0.58, 0.3),
                textcoords="axes fraction", fontsize=17, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, lw=1.2))
    ax.set_ylim(0, max(best_perfect, curve.energy_saved_pct.max()) * 1.15)
    ax.set_xlim(left=-0.005)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.grid(color=GRID, lw=1)
    ax.tick_params(labelsize=15, length=0)
    ax.set_xlabel("Traffic at risk (%)", fontsize=15)
    ax.set_ylabel("Radio energy saved (%)", fontsize=15)
    return save(fig, out / "4_tradeoff.png")


def card_system(out, preview, total):
    fig, y = new_card(5, total, "The system", "A model in a notebook saves zero watts",
                      "So the forecast runs as a service that a network controller can ask: "
                      "should this cell sleep now?", preview)
    steps = [
        ("Data", "Hourly mobile traffic, 100 areas of Milan (public)"),
        ("Forecast", "LightGBM predicts each area 1 to 6 hours ahead"),
        ("Decide", "Sleep when the forecast stays low; wake before traffic returns"),
        ("Serve", "FastAPI forecast service, live metrics in Grafana"),
        ("Act", "O-RAN xApp reads E2 KPM counters and sends sleep / wake"),
    ]
    top, bottom = y - 0.03, 0.10
    gap = 0.022
    box_h = (top - bottom - gap * (len(steps) - 1)) / len(steps)
    for i, (head, body) in enumerate(steps):
        y0 = top - i * (box_h + gap) - box_h
        fig.add_artist(matplotlib.patches.FancyBboxPatch(
            (0.07, y0), 0.86, box_h, boxstyle="round,pad=0,rounding_size=0.012",
            transform=fig.transFigure, facecolor="#f2f7fd" if head in ("Forecast", "Decide") else "#f5f5f5",
            edgecolor="none"))
        fig.add_artist(plt.Rectangle((0.07, y0), 0.012, box_h, transform=fig.transFigure, color=BLUE, lw=0))
        fig.text(0.11, y0 + box_h * 0.64, head, fontsize=26, color=INK, weight="bold", va="center")
        fig.text(0.11, y0 + box_h * 0.30, body, fontsize=18, color=INK2, va="center")
        if i < len(steps) - 1:
            fig.text(0.5, y0 - gap / 2, "▼", fontsize=14, color=INK2, ha="center", va="center")
    fig.text(0.93, bottom - 0.015, "xApp adapter built; live O-RAN testbed is next", fontsize=14, color=INK2,
             ha="right", va="top")
    return save(fig, out / "5_system.png")


def card_lessons(S, out, preview, total):
    top = FEATURE_WORDS.get(S["lightgbm"].get("top_feature", ""), S["lightgbm"].get("top_feature", "?"))
    fig, y = new_card(6, total, "What I learned", "Three lessons from building it",
                      "Code, data steps and results are open. Link in the comments.", preview)
    lessons = [
        ("1", f"The strongest clue was {top}.",
         "Traffic changes smoothly, so the last hour says most about the next."
         if S["lightgbm"].get("top_feature", "") in ("lag_1", "lag_2", "lag_3", "roll_mean_3")
         else "Networks follow people, and people follow habits."),
        ("2", "Saving energy is easy. Not hurting users is the hard part.",
         "Every setting trades watts against traffic at risk, so you pick the point on purpose."),
        ("3", "Watts are only saved inside the network.",
         "A forecast has to be served, watched and trusted before it switches anything off."),
    ]
    y -= 0.06
    for num, head, body in lessons:
        fig.text(0.07, y, num, fontsize=60, color=BLUE, weight="bold", va="top")
        yy = y - 0.005
        for line in textwrap.wrap(head, 32):
            fig.text(0.18, yy, line, fontsize=27, color=INK, weight="bold", va="top")
            yy -= 0.037
        for line in textwrap.wrap(body, 46):
            fig.text(0.18, yy - 0.005, line, fontsize=19, color=INK2, va="top")
            yy -= 0.028
        y = yy - 0.05
    return save(fig, out / "6_lessons.png")


# ---------- posts ----------
def posts_text(S, sq_note=""):
    e, lg = S["energy"], S["lightgbm"]
    saved, risk = pct(e["energy_saved_pct"]), pct(e["traffic_at_risk_pct"], small=True)
    err, base = pct(lg["wape_1h_pct"]), pct(lg["baseline_wape_pct"])
    top = FEATURE_WORDS.get(lg.get("top_feature", ""), lg.get("top_feature", "?"))
    beat = lg["wape_1h_pct"] < lg["baseline_wape_pct"]
    perfect = e.get("perfect_energy_saved_pct")
    power = ("the EARTH power model" if e.get("power_model", "EARTH") == "EARTH"
             else "a power model fitted on Viavi's open O-RAN data")
    cv = S.get("cross_validation", {})
    cv_line = (f" Across four rolling test blocks it stayed ahead: {pct(cv['lgbm_wape_1h_pct'])} against {pct(cv['baseline_wape_1h_pct'])}."
               if cv.get("lgbm_wape_1h_pct") and cv["lgbm_wape_1h_pct"] < cv["baseline_wape_1h_pct"] else "")
    cut = lg.get("error_cut_vs_baseline_pct", 0)
    forecast_line = (f"It predicts next-hour traffic with {err} error, against {base} for a simple 'same hour last week' rule: "
                     f"{cut:.0f}% less error, and better in {lg['squares_beaten_pct']:.0f} of 100 areas.{cv_line}"
                     if beat else f"Honest result: the simple 'same hour last week' rule ({base} error) ran my model ({err}) close.")
    under = (perfect is not None and e["energy_saved_pct"] > perfect)
    base_cmp = (f"\n\nFor comparison, the simple 'same hour last week' rule saved {pct(e['baseline_energy_saved_pct'])} "
                f"while putting {pct(e['baseline_traffic_at_risk_pct'], small=True)} of traffic at risk"
                + (f", and even a perfect forecast would save only {pct(perfect)}." if perfect is not None
                   and abs(perfect - e['energy_saved_pct']) < 0.5 and not under else ".")
                if "baseline_energy_saved_pct" in e else "")
    p3_extra = base_cmp + (f"\n\nOne surprise: my model saves slightly more than a perfect forecast would ({pct(perfect)}). "
                "That sounds great, but it means it under-predicts busy hours, which is exactly where the risk comes from."
                if under else "")

    return f"""# LinkedIn posts: RAN energy saver

Post one a week, Tuesday to Thursday morning. Put links in the first comment, not in the post.

## Post 1: the launch (upload carousel.pdf as a document; title it "I taught a mobile network when to sleep")

At 3am, a cell site near you is fully powered for almost nobody.

So I built an AI that predicts mobile traffic and puts a site's extra capacity to sleep when it isn't needed.

In simulation on real traffic from 100 areas of Milan ({period(S)} the model never saw):
→ {saved} less radio energy
→ {risk} of traffic at risk
→ {err} forecast error one hour ahead ({cut:.0f}% less than a simple rule)

Why it matters: the radio network uses roughly 80% of a mobile network's energy (GSMA Intelligence). In many African countries, sites run on diesel power that can cost three to four times more than grid electricity (GSMA). Every hour a radio sleeps saves money and carbon.

How it works, in three steps:
1. LightGBM forecasts each area's traffic 1 to 6 hours ahead
2. A sleep policy switches the capacity cell off only when the forecast stays low, and wakes it early
3. A service and an O-RAN xApp adapter let a network controller use it

The full walkthrough is in the slides. Code is open, link in the comments.

If you run a network: what would make you trust a model to switch cells off?

Personal project on public data; views are my own.

#AIRAN #MachineLearning #Telecom #EnergyEfficiency #ORAN

First comment: Code and results: [your GitHub link]. Data: Telecom Italia Big Data Challenge (Milan), public.

## Post 2: the forecast (image 2_forecast.png)

The most useful clue in my traffic model was boring: {top}.

I trained LightGBM to forecast mobile traffic for 100 areas of Milan, 1 to 6 hours ahead. {forecast_line}

What I did:
→ Lags at 1 hour, 1 day and 1 week, so the model sees habits
→ Separate models for each horizon, instead of feeding forecasts back in
→ Testing on later weeks only (rolling-origin cross-validation), so the model never sees the future

The chart shows one typical area for one test week: grey is real traffic, blue is the forecast.

Next post: how a good forecast becomes energy saved without hurting users.

What features would you add: weather, events, holidays?

#MachineLearning #TimeSeries #Telecom #RAN #LightGBM

## Post 3: the trade-off (image 4_tradeoff.png)

Saving energy in a mobile network is easy: switch everything off. Saving energy without hurting users is the real problem.

So I measured both. For every sleep setting, from careful to bold, I counted radio energy saved and traffic put at risk across 100 areas over {period(S)}.

The point I chose: {saved} less radio energy with {risk} of traffic at risk.{p3_extra}

Energy figures come from {power}, so they show the size of the saving, not a measured bill.

Where would you set the line: more savings, or zero risk?

#EnergyEfficiency #Sustainability #Telecom #AIRAN #NetZero

## Post 4: the system (image 5_system.png)

A model in a notebook saves zero watts.

To make my traffic forecasts usable by a network, I wrapped them in:
→ A forecast service (FastAPI) that answers "should this cell sleep?" for any area
→ Live metrics in Prometheus and Grafana: load, forecast, energy saved
→ An adapter that turns O-RAN E2 KPM measurements into forecasts, so an xApp on the near-real-time RIC can act on them

Next step: running it live in an OAI + FlexRIC testbed.

If you have deployed xApps or rApps: what broke first?

#ORAN #xApp #MLOps #Telecom #5G
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="use the practice run (results_fake/)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg_path = args.config or (HERE / "config_fake.yaml" if args.fake else HERE / "config.yaml")
    cfg = load_config(cfg_path)
    R = paths(cfg)["results"]
    if not (R / "summary.json").exists():
        sys.exit(f"No results in {R}/ yet. Run:  python run_all.py" + (" --fake" if args.fake else ""))
    S = json.loads((R / "summary.json").read_text())
    preview = args.fake or "fake" in str(R)
    out = HERE / ("linkedin_fake" if preview else "linkedin")
    out.mkdir(exist_ok=True)
    total = 6
    files = [card_headline(S, out, preview, total)]
    f2, sq = card_forecast(S, R, out, preview, total)
    files += [f2, card_sleep(S, R, out, preview, total, cfg), card_curve(S, R, out, preview, total),
              card_system(out, preview, total), card_lessons(S, out, preview, total)]
    pages = [Image.open(f).convert("RGB") for f in files]
    pages[0].save(out / "carousel.pdf", save_all=True, append_images=pages[1:], resolution=DPI)
    (out / "posts.md").write_text(posts_text(S), encoding="utf-8")
    print(f"Saved to {out}/:")
    for f in files:
        print("  ", f.name)
    print("   carousel.pdf  (post 1: upload as a document)")
    print("   posts.md      (four posts, your numbers filled in)")
    if preview:
        print("These are PREVIEWS from practice data. Run on your real data before posting.")


if __name__ == "__main__":
    main()
