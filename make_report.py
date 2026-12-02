"""
Step: turn the prediction into a short 2-page PDF report.
 
This is a separate step. It does NOT change f1_predictor.py, it just borrows
its functions (same folder), runs the same prediction, and then draws:
 
  Page 1  who wins: the winner, the podium, everyone's win chance
  Page 2  how it worked it out: the steps, what matters most, how accurate it is
 
The PDF is saved to outputs/, e.g. outputs/2026_yas_marina_report.pdf
 
Run it:
    python make_report.py                          next race on the calendar
    python make_report.py --season 2027 --round 1  a specific race
 
Only needs matplotlib, which you already have.
"""
 
import argparse
from datetime import date
 
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from fastf1.ergast import Ergast
 
import f1_predictor as f1
 
RED, GREY, BLUE, DARK, LIGHT = "#E10600", "#B0B0B0", "#1F77B4", "#15151E", "#F3F3F5"
A4 = (8.27, 11.69)
 
# Plain-English names for the features, so the PDF reads like English
NICE_NAMES = {
    "driver_form_pos": "Avg finish, last 5 races",
    "driver_form_pts": "Avg points, last 5 races",
    "driver_dnf_rate": "Retirement rate, last 10",
    "season_pts_before": "Points this season",
    "team_form_pts": "Team points, last 5 races",
    "track_avg_pos": "Past results at this track",
    "grid": "Starting position",
    "from_pole": "Starts on pole",
    "pole_edge": "Pole sitter win rate here",
}
 
 
# ---------------------------------------------------------------------------
# Run the prediction (same steps as f1_predictor.py, just collecting results)
# ---------------------------------------------------------------------------
 
def run_prediction(season=None, rnd=None):
    ergast = Ergast()
    race = f1.find_race(ergast, season, rnd)
    print(f"Target: {race['season']} {race['name']}")
 
    print("Loading race results...")
    races = f1.load_races(ergast, race["season"])
    df = f1.clean(races)
    target_id = race["season"] * 100 + race["round"]
    df = df[df["race_id"] < target_id].reset_index(drop=True)
 
    print("Building features...")
    df = f1.add_form_features(df)
    df, poles = f1.add_pole_features(df)
 
    print("Backtesting...")
    test_season = f1.pick_test_season(df)
    pre_hits, n, pre_weights = f1.backtest(df, f1.BEFORE_QUALI, test_season)
    post_hits, _, post_weights = f1.backtest(df, f1.AFTER_QUALI, test_season)
    test = df[df["season"] == test_season]
    pole_hits = int(test[test["from_pole"] == 1]["won"].sum())
 
    print("Predicting...")
    drivers = f1.build_driver_rows(df, race)
    pole_rate, track_races = f1.pole_rate_at(poles, race["circuit"])
    quali = f1.get_quali(ergast, race)
    ranked, mode = f1.predict(df, drivers, quali, pole_rate)
    after = mode.startswith("POST")
 
    # Full names for the podium (VER -> Max Verstappen)
    names = (races.sort_values(["season", "round"])
             .drop_duplicates("driverCode", keep="last")
             .set_index("driverCode"))
    ranked["name"] = [f"{names.at[c, 'givenName']} {names.at[c, 'familyName']}"
                      if c in names.index else c for c in ranked["driverCode"]]
 
    return {
        "race": race, "ranked": ranked, "mode": mode, "after": after,
        "hits": post_hits if after else pre_hits, "pre_hits": pre_hits,
        "post_hits": post_hits, "pole_hits": pole_hits, "n": n,
        "test_season": test_season,
        "weights": post_weights if after else pre_weights,
        "pole_rate": pole_rate, "track_races": track_races,
        "pole_overall": poles["pole_won"].mean(),
        "n_races": df["race_id"].nunique(), "n_rows": len(df),
        "first_season": int(df["season"].min()),
    }
 
 
# ---------------------------------------------------------------------------
# Drawing helpers
# ---------------------------------------------------------------------------
 
def header(fig, title, subtitle):
    band = fig.add_axes([0, 0.92, 1, 0.08])
    band.set_facecolor(DARK)
    band.set_xticks([])
    band.set_yticks([])
    for s in band.spines.values():
        s.set_visible(False)
    band.add_patch(plt.Rectangle((0, 0), 0.012, 1, color=RED, transform=band.transAxes))
    fig.text(0.05, 0.965, title, color="white", fontsize=19, fontweight="bold", va="center")
    fig.text(0.05, 0.935, subtitle, color="#C8C8D0", fontsize=10, va="center")
 
 
def footer(fig, page):
    fig.text(0.05, 0.02, f"F1 Race Winner Predictor  ·  made {date.today():%b %d, %Y}  ·  "
             "data: FastF1 / Jolpica (Ergast)", fontsize=7.5, color="#888")
    fig.text(0.95, 0.02, f"{page}/2", fontsize=7.5, color="#888", ha="right")
 
 
def tile(fig, x, y, w, h, big, small, color=DARK):
    ax = fig.add_axes([x, y, w, h])
    ax.set_facecolor(LIGHT)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.5, 0.62, big, ha="center", va="center", fontsize=20, fontweight="bold",
            color=color, transform=ax.transAxes)
    ax.text(0.5, 0.25, small, ha="center", va="center", fontsize=8.5, color="#555",
            transform=ax.transAxes)
 
 
def clean_axes(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#999")
    ax.tick_params(colors="#333", labelsize=9)
 
 
# ---------------------------------------------------------------------------
# Page 1: who wins
# ---------------------------------------------------------------------------
 
def page_winner(pdf, r):
    race, ranked = r["race"], r["ranked"]
    fig = plt.figure(figsize=A4)
    header(fig, f"{race['name']} {race['season']}",
           f"Round {race['round']}  ·  {race['date']:%A, %B %d, %Y}  ·  "
           f"{'after' if r['after'] else 'before'} qualifying")
 
    # Big winner card
    fav = ranked.iloc[0]
    card = fig.add_axes([0.05, 0.74, 0.9, 0.15])
    card.set_facecolor(RED)
    card.set_xticks([])
    card.set_yticks([])
    for s in card.spines.values():
        s.set_visible(False)
    card.text(0.04, 0.78, "PREDICTED WINNER", color="white", fontsize=10,
              fontweight="bold", transform=card.transAxes, alpha=0.85)
    card.text(0.04, 0.42, fav["name"], color="white", fontsize=26,
              fontweight="bold", transform=card.transAxes, va="center")
    card.text(0.04, 0.14, fav["constructorName"], color="white", fontsize=12,
              transform=card.transAxes, va="center")
    card.text(0.96, 0.48, f"{fav['win_chance']:.0%}", color="white", fontsize=40,
              fontweight="bold", transform=card.transAxes, ha="right", va="center")
    card.text(0.96, 0.14, "win chance", color="white", fontsize=10,
              transform=card.transAxes, ha="right", va="center")
 
    # Podium blocks: P2 left, P1 middle, P3 right
    pod = fig.add_axes([0.05, 0.50, 0.9, 0.21])
    pod.set_xlim(0, 3)
    pod.set_ylim(0, 1.25)
    pod.axis("off")
    for slot, pos, height in [(0, 2, 0.45), (1, 1, 0.65), (2, 3, 0.32)]:
        d = ranked.iloc[pos - 1]
        color = RED if pos == 1 else ("#8A8A95" if pos == 2 else "#B07A4A")
        pod.add_patch(plt.Rectangle((slot + 0.08, 0), 0.84, height, color=color))
        pod.text(slot + 0.5, height / 2, f"P{pos}", ha="center", va="center",
                 color="white", fontsize=20, fontweight="bold")
        pod.text(slot + 0.5, height + 0.24, d["name"], ha="center", fontsize=10.5,
                 fontweight="bold", color=DARK)
        pod.text(slot + 0.5, height + 0.08, f"{d['constructorName']}  ·  {d['win_chance']:.0%}",
                 ha="center", fontsize=9, color="#555")
 
    # Top 10 win chances
    ax = fig.add_axes([0.2, 0.17, 0.72, 0.28])
    top10 = ranked.head(10).iloc[::-1]
    colors = [RED if i == 9 else GREY for i in range(10)]
    bars = ax.barh(top10["name"], top10["win_chance"] * 100, color=colors, height=0.65)
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in top10["win_chance"]],
                 padding=4, fontsize=9)
    ax.set_title("Win chance, top 10 drivers", loc="left", fontsize=12,
                 fontweight="bold", color=DARK, pad=10)
    ax.set_xlabel("Win chance (%)", fontsize=9)
    ax.set_xlim(0, top10["win_chance"].max() * 100 * 1.18)
    clean_axes(ax)
 
    # Quick stat tiles
    w, gap, y = 0.205, 0.027, 0.055
    tile(fig, 0.05, y, w, 0.075, f"{r['pole_rate']:.0%}",
         f"pole sitter wins here ({r['track_races']} races)", RED)
    tile(fig, 0.05 + (w + gap), y, w, 0.075, f"{r['hits']}/{r['n']}",
         f"winners picked in {r['test_season']}")
    tile(fig, 0.05 + 2 * (w + gap), y, w, 0.075, f"{r['n_races']}",
         f"races learned from ({r['first_season']}+)")
    tile(fig, 0.05 + 3 * (w + gap), y, w, 0.075, "AFTER" if r["after"] else "BEFORE",
         "qualifying", BLUE)
 
    footer(fig, 1)
    pdf.savefig(fig)
    plt.close(fig)
 
 
# ---------------------------------------------------------------------------
# Page 2: how it worked it out
# ---------------------------------------------------------------------------
 
def page_method(pdf, r):
    fig = plt.figure(figsize=A4)
    header(fig, "How the prediction works", "Four steps, from raw results to a win chance")
 
    steps = [
        ("1  Collect", f"Every race result since {r['first_season']} ({r['n_rows']:,} results, "
                       f"{r['n_races']} races) from the free Ergast/Jolpica API via FastF1."),
        ("2  Clean", "Pit-lane starts set to the back of the grid, retirements flagged, "
                     "each race given an ID so it's in time order."),
        ("3  Features", "Recent form, reliability, season points, team pace, track history, "
                        "and the pole sitter's win rate at this track. Only past races are used."),
        ("4  Model", "A logistic regression learns how much each feature matters, then "
                     "every driver's chances are scaled so they add up to 100%."),
    ]
    y = 0.865
    for title, body in steps:
        fig.text(0.06, y, title, fontsize=11.5, fontweight="bold", color=RED, va="top")
        fig.text(0.24, y, body, fontsize=9.5, color=DARK, wrap=True, va="top",
                 linespacing=1.4)
        y -= 0.062
 
    # What matters most
    ax = fig.add_axes([0.33, 0.37, 0.6, 0.2])
    w = r["weights"].rename(NICE_NAMES).sort_values()
    ax.barh(w.index, w.values, color=[RED if v > 0 else BLUE for v in w], height=0.6)
    ax.axvline(0, color="#333", linewidth=0.8)
    ax.set_title("What pushes the win chance up (red) or down (blue)", loc="left",
                 fontsize=12, fontweight="bold", color=DARK, pad=10)
    ax.set_xlabel("Effect on win chance (bigger bar = matters more). Points and finishing "
                  "position move together,\nso read those bars as one group.", fontsize=8)
    clean_axes(ax)
 
    # How accurate is it
    ax2 = fig.add_axes([0.33, 0.14, 0.6, 0.14])
    labels = ["Model, before qualifying", "Model, after qualifying", "Just pick the pole sitter"]
    vals = [r["pre_hits"], r["post_hits"], r["pole_hits"]]
    used = 1 if r["after"] else 0
    colors = [RED if i == used else GREY for i in range(3)]
    bars = ax2.barh(labels[::-1], vals[::-1], color=colors[::-1], height=0.55)
    ax2.bar_label(bars, labels=[f"{v}/{r['n']}  ({v / r['n']:.0%})" for v in vals[::-1]],
                  padding=4, fontsize=9)
    ax2.set_xlim(0, r["n"] * 1.25)
    ax2.set_title(f"Accuracy: winners picked in the {r['test_season']} season",
                  loc="left", fontsize=12, fontweight="bold", color=DARK, pad=10)
    clean_axes(ax2)
 
    fig.text(0.06, 0.095,
             f"Tested fairly: trained only on seasons before {r['test_season']}, then checked "
             f"race by race. Overall, the pole sitter won {r['pole_overall']:.0%} of races. "
             "Weather, grid penalties, race pace and pit stops were also tested and didn't "
             "improve it.\nThis is a fun model, not betting advice: crashes, rain and "
             "safety cars can flip any race.",
             fontsize=8, color="#555", wrap=True, va="top", linespacing=1.4)
 
    footer(fig, 2)
    pdf.savefig(fig)
    plt.close(fig)
 
 
def make_pdf(r):
    f1.OUT_DIR.mkdir(exist_ok=True)
    race = r["race"]
    path = f1.OUT_DIR / f"{race['season']}_{race['circuit']}_report.pdf"
    with PdfPages(path) as pdf:
        page_winner(pdf, r)
        page_method(pdf, r)
    return path
 
 
def main():
    parser = argparse.ArgumentParser(description="Make a 2-page PDF of the race prediction")
    parser.add_argument("--season", type=int)
    parser.add_argument("--round", type=int)
    args = parser.parse_args()
    if args.round and not args.season:
        parser.error("--round needs --season too")
 
    r = make_pdf(run_prediction(args.season, args.round))
    print(f"\nSaved {r}")
 
 
if __name__ == "__main__":
    main()
 