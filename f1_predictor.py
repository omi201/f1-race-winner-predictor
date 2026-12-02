"""
Who wins the next F1 race?
 
Started as "who wins the 2026 Abu Dhabi GP", now works for any race.
It uses every race result since 2022, pulled through FastF1's Ergast
interface (the free Jolpica API; the full FastF1 timing data now needs an
F1TV subscription, so I stuck with race results).
 
The idea is simple: look at how drivers and teams have been doing lately,
add how often the pole sitter actually wins at that track, and let a
logistic regression put a number on each driver.
 
Before qualifying it only knows about form. After qualifying it also gets
the starting grid, and rerunning the script picks that up on its own.
 
At the end it also makes a short 2-page PDF report in outputs/: who wins,
the podium, everyone's win chance, and how the prediction was worked out.
 
Run it:
    python f1_predictor.py                          next race on the calendar
    python f1_predictor.py --season 2027 --round 1  a specific race
    python f1_predictor.py --refresh                download all the data again
    python f1_predictor.py --no-show                save charts without popping them up
"""
 
import argparse
import time
from datetime import date
from pathlib import Path
 
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
from fastf1.ergast import Ergast
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
 
# Settings I might want to tweak later
FIRST_SEASON = 2022           # how far back the history goes
MIN_TEST_RACES = 5            # a season needs this many races to be used as the test set
 
DATA_DIR = Path("data")
OUT_DIR = Path("outputs")
 
FORM_RACES = 5                # "recent form" = last 5 races
DNF_RACES = 10                # reliability looks a bit further back
POLE_K = 3                    # how hard to lean on the overall pole rate when a track has few races
 
BEFORE_QUALI = [
    "driver_form_pos", "driver_form_pts", "driver_dnf_rate",
    "season_pts_before", "team_form_pts", "track_avg_pos",
]
AFTER_QUALI = BEFORE_QUALI + ["grid", "from_pole", "pole_edge"]
 
RED, GREY, BLUE = "#E10600", "#B0B0B0", "#1F77B4"
DARK, LIGHT = "#15151E", "#F3F3F5"   # PDF report colours
A4 = (8.27, 11.69)                   # PDF page size in inches
 
 
# ---------------------------------------------------------------------------
# Talking to the API
# ---------------------------------------------------------------------------
 
def ask_api(call, tries=5, wait=60):
    # The free API blocks you if you ask too fast (learned that the hard way),
    # so if it says "Too Many Requests" I just wait a minute and try again.
    for _ in range(tries):
        try:
            return call()
        except Exception as e:
            if "Too Many Requests" not in str(e):
                raise
            print(f"  API says slow down, waiting {wait}s...")
            time.sleep(wait)
    raise RuntimeError(f"API still blocking after {tries} tries")
 
 
# ---------------------------------------------------------------------------
# Which race are we predicting?
# ---------------------------------------------------------------------------
 
def find_race(ergast, season=None, rnd=None):
    # No season/round given = the next race on the calendar from today.
    today = pd.Timestamp.today().normalize()
    if season is None:
        season = today.year
 
    calendar = ask_api(lambda: ergast.get_race_schedule(season=season))
    if len(calendar) == 0:
        raise SystemExit(f"The {season} calendar isn't published yet.")
 
    if rnd is None:
        upcoming = calendar[pd.to_datetime(calendar["raceDate"]) >= today]
        if upcoming.empty:
            # This season is done, so look at round 1 of next year
            return find_race(ergast, season + 1, 1)
        row = upcoming.iloc[0]
    else:
        match = calendar[calendar["round"] == rnd]
        if match.empty:
            raise SystemExit(f"There's no round {rnd} in the {season} calendar.")
        row = match.iloc[0]
 
    return {
        "season": int(row["season"]),
        "round": int(row["round"]),
        "name": row["raceName"],
        "short": row["raceName"].replace(" Grand Prix", ""),
        "circuit": row["circuitId"],
        "date": pd.to_datetime(row["raceDate"]).date(),
    }
 
 
# ---------------------------------------------------------------------------
# Getting the results
# ---------------------------------------------------------------------------
 
def download_season(ergast, season):
    # Results come back 100 rows at a time, so keep asking for the next page
    # until there isn't one.
    pages = []
    res = ask_api(lambda: ergast.get_race_results(season=season, limit=100))
    while True:
        for i, race in enumerate(res.content):
            info = res.description.iloc[i]
            race = race.copy()
            race["season"] = season
            race["round"] = info["round"]
            race["raceName"] = info["raceName"]
            race["circuitId"] = info["circuitId"]
            pages.append(race)
        time.sleep(2)
        try:
            res = ask_api(res.get_next_result_page)
        except ValueError:
            break
    return pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()
 
 
def load_races(ergast, up_to_season, refresh=False):
    # Old seasons never change, so they're saved to CSV and reused.
    # The last two seasons are always re-downloaded so new results show up.
    DATA_DIR.mkdir(exist_ok=True)
    seasons = []
    for season in range(FIRST_SEASON, up_to_season + 1):
        path = DATA_DIR / f"season_{season}.csv"
        recent = season >= up_to_season - 1
        if path.exists() and not refresh and not recent:
            seasons.append(pd.read_csv(path))
            continue
 
        print(f"  downloading {season}...")
        df = download_season(ergast, season)
        if df.empty:
            print(f"  no results for {season} yet")
            continue
        df.to_csv(path, index=False)
        seasons.append(df)
 
    races = pd.concat(seasons, ignore_index=True)
    races.to_csv(DATA_DIR / "races.csv", index=False)
    return races
 
 
# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
 
def clean(races):
    keep = ["season", "round", "raceName", "circuitId",
            "driverCode", "constructorName",
            "grid", "position", "positionText", "points", "status"]
    df = races[keep].drop_duplicates().copy()
 
    # grid = 0 means they started from the pit lane, so really last on the grid
    last_slot = df.groupby(["season", "round"])["grid"].transform("max") + 1
    df.loc[df["grid"] == 0, "grid"] = last_slot
 
    # positionText is a number if they were classified, R/D/W/etc if not
    df["finished"] = df["positionText"].astype(str).str.isdigit().astype(int)
    df["won"] = (df["position"] == 1).astype(int)
    df["from_pole"] = (df["grid"] == 1).astype(int)
    df["race_id"] = df["season"] * 100 + df["round"]   # e.g. 202423 = 2024 round 23
 
    return df.sort_values(["race_id", "position"]).reset_index(drop=True)
 
 
# ---------------------------------------------------------------------------
# Features
#
# Big rule here: a feature for a race can only use races BEFORE it.
# shift(1) is what makes that happen. Without it the model would be
# peeking at the result it's supposed to predict.
# ---------------------------------------------------------------------------
 
def add_form_features(df):
    df = df.sort_values("race_id").reset_index(drop=True)
 
    def last_n(col, n):
        return df.groupby("driverCode")[col].transform(
            lambda s: s.shift(1).rolling(n, min_periods=1).mean())
 
    df["driver_form_pos"] = last_n("position", FORM_RACES)
    df["driver_form_pts"] = last_n("points", FORM_RACES)
    df["driver_dnf_rate"] = 1 - last_n("finished", DNF_RACES)
    df["season_pts_before"] = df.groupby(["season", "driverCode"])["points"] \
        .transform(lambda s: s.shift(1).cumsum())
 
    # Team pace = how many points the whole team has been scoring per race
    team = (df.groupby(["constructorName", "race_id"], as_index=False)["points"]
            .sum().sort_values("race_id"))
    team["team_form_pts"] = team.groupby("constructorName")["points"] \
        .transform(lambda s: s.shift(1).rolling(FORM_RACES, min_periods=1).mean())
    df = df.merge(team[["constructorName", "race_id", "team_form_pts"]],
                  on=["constructorName", "race_id"], how="left")
 
    # How has this driver done at this track before?
    df["track_avg_pos"] = df.groupby(["driverCode", "circuitId"])["position"] \
        .transform(lambda s: s.shift(1).expanding().mean())
 
    # Rookies and first-time tracks have no history yet, so give them
    # something sensible instead of leaving blanks.
    df["driver_form_pos"] = df["driver_form_pos"].fillna(15)
    df["track_avg_pos"] = df["track_avg_pos"].fillna(df["driver_form_pos"])
    df["driver_form_pts"] = df["driver_form_pts"].fillna(0)
    df["season_pts_before"] = df["season_pts_before"].fillna(0)
    df["team_form_pts"] = df["team_form_pts"].fillna(0)
    df["driver_dnf_rate"] = df["driver_dnf_rate"].fillna(df["driver_dnf_rate"].mean())
    return df
 
 
# ---------------------------------------------------------------------------
# The pole sitter feature
#
# Everyone says "whoever's on pole usually wins". I wanted to actually
# measure that, per track. Most tracks only have a handful of races in the
# data though, so the track rate gets blended with the overall rate. One
# lucky year shouldn't count as 100%.
# ---------------------------------------------------------------------------
 
def blend(track_wins, track_races, overall):
    return (track_wins + POLE_K * overall) / (track_races + POLE_K)
 
 
def add_pole_features(df):
    # One row per race: who was on pole, and did they win?
    poles = (df[df["from_pole"] == 1]
             .groupby("race_id")
             .agg(circuitId=("circuitId", "first"),
                  pole_driver=("driverCode", "first"),
                  pole_won=("won", "max"))
             .reset_index().sort_values("race_id"))
 
    poles["pole_rate_overall"] = poles["pole_won"].shift(1).expanding().mean().fillna(0.5)
    by_track = poles.groupby("circuitId")["pole_won"]
    wins_here = by_track.transform(lambda s: s.shift(1).cumsum()).fillna(0)
    poles["pole_rate_track"] = blend(wins_here, by_track.cumcount(), poles["pole_rate_overall"])
 
    df = df.merge(poles[["race_id", "pole_rate_overall", "pole_rate_track"]],
                  on="race_id", how="left")
    # Only the driver on pole gets the boost, everyone else gets 0
    df["pole_edge"] = df["from_pole"] * df["pole_rate_track"]
    return df, poles
 
 
# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
 
def new_model():
    # Scale first so points (0-25) and rates (0-1) are on equal footing
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
 
 
def pick_test_season(df):
    # Hold back the latest season that has enough races to be a fair test
    races_per_season = df.groupby("season")["race_id"].nunique()
    return int(races_per_season[races_per_season >= MIN_TEST_RACES].index.max())
 
 
def backtest(df, features, test_season):
    # Train on the older seasons, then go race by race through the test season
    # and check if the driver the model liked most actually won.
    train = df[df["season"] < test_season]
    test = df[df["season"] == test_season].copy()
 
    model = new_model().fit(train[features], train["won"])
    test["win_prob"] = model.predict_proba(test[features])[:, 1]
    picks = test.loc[test.groupby("race_id")["win_prob"].idxmax()]
 
    weights = pd.Series(model[-1].coef_[0], index=features)
    return int(picks["won"].sum()), len(picks), weights
 
 
# ---------------------------------------------------------------------------
# Predicting the race
# ---------------------------------------------------------------------------
 
def build_driver_rows(df, race):
    # Same features as above, but calculated from everything up to now for
    # the drivers who raced last time out.
    lineup = df[df["race_id"] == df["race_id"].max()][["driverCode", "constructorName"]]
    team_pts = (df.groupby(["constructorName", "race_id"])["points"].sum()
                .reset_index().sort_values("race_id"))
 
    rows = []
    for _, r in lineup.iterrows():
        mine = df[df["driverCode"] == r["driverCode"]].sort_values("race_id")
        team = team_pts[team_pts["constructorName"] == r["constructorName"]]
        here = mine[mine["circuitId"] == race["circuit"]]
        form_pos = mine["position"].tail(FORM_RACES).mean()
        rows.append({
            "driverCode": r["driverCode"],
            "constructorName": r["constructorName"],
            "driver_form_pos": form_pos,
            "driver_form_pts": mine["points"].tail(FORM_RACES).mean(),
            "driver_dnf_rate": 1 - mine["finished"].tail(DNF_RACES).mean(),
            "season_pts_before": mine[mine["season"] == race["season"]]["points"].sum(),
            "team_form_pts": team["points"].tail(FORM_RACES).mean(),
            "track_avg_pos": here["position"].mean() if len(here) else form_pos,
        })
    return pd.DataFrame(rows)
 
 
def pole_rate_at(poles, circuit):
    here = poles[poles["circuitId"] == circuit]
    return blend(here["pole_won"].sum(), len(here), poles["pole_won"].mean()), len(here)
 
 
def get_quali(ergast, race):
    # Returns None until qualifying has happened and the API has the results
    try:
        q = ergast.get_qualifying_results(season=race["season"], round=race["round"])
    except Exception as e:
        print(f"  no qualifying results yet ({e})")
        return None
    if not q.content or q.description.iloc[0]["raceName"] != race["name"]:
        return None
    return q.content[0][["driverCode", "position"]].rename(columns={"position": "grid"})
 
 
def predict(df, drivers, quali, pole_rate):
    if quali is not None:
        drivers = drivers.merge(quali, on="driverCode", how="left")
        drivers["grid"] = drivers["grid"].fillna(drivers["grid"].max() + 1)
        drivers["from_pole"] = (drivers["grid"] == 1).astype(int)
        drivers["pole_edge"] = drivers["from_pole"] * pole_rate
        features, mode = AFTER_QUALI, "POST-qualifying"
    else:
        features, mode = BEFORE_QUALI, "PRE-qualifying"
 
    # For the real prediction, train on every race we've got
    model = new_model().fit(df[features], df["won"])
    p = model.predict_proba(drivers[features])[:, 1]
    drivers["win_chance"] = p / p.sum()   # so all the chances add up to 100%
    ranked = drivers.sort_values("win_chance", ascending=False).reset_index(drop=True)
    return ranked, mode
 
 
# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
 
def chart_prediction(ranked, mode, race, show):
    top10 = ranked.head(10).iloc[::-1]   # flipped so the favourite ends up on top
    fav = ranked.iloc[0]["driverCode"]
    colors = [RED if d == fav else GREY for d in top10["driverCode"]]
 
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(top10["driverCode"], top10["win_chance"] * 100, color=colors)
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in top10["win_chance"]], padding=4)
    ax.set_title(f"{race['short']} GP {race['season']}: win chance ({mode})",
                 loc="left", fontweight="bold")
    ax.set_xlabel("Win chance (%)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
 
    tag = mode.split("-")[0].lower()
    path = OUT_DIR / f"{race['season']}_{race['circuit']}_prediction_{tag}.png"
    fig.savefig(path, dpi=150)
    print(f"🖼️  Saved {path}")
    if show:
        plt.show()
    plt.close(fig)
 
 
def chart_features(weights, show):
    w = weights.sort_values()
    colors = [RED if v > 0 else BLUE for v in w]
 
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(w.index, w.values, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("What drives a win? (red = helps, blue = hurts)",
                 loc="left", fontweight="bold")
    ax.set_xlabel("Effect on win chance per 1 standard deviation")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
 
    path = OUT_DIR / "feature_importance.png"
    fig.savefig(path, dpi=150)
    print(f"🖼️  Saved {path}")
    if show:
        plt.show()
    plt.close(fig)
 
 
# ---------------------------------------------------------------------------
# PDF report (2 pages: who wins, and how it was worked out)
# ---------------------------------------------------------------------------
 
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
    OUT_DIR.mkdir(exist_ok=True)
    race = r["race"]
    path = OUT_DIR / f"{race['season']}_{race['circuit']}_report.pdf"
    with PdfPages(path) as pdf:
        page_winner(pdf, r)
        page_method(pdf, r)
    return path
 
 
# ---------------------------------------------------------------------------
 
def main():
    parser = argparse.ArgumentParser(description="Predict the winner of an F1 race")
    parser.add_argument("--season", type=int, help="season of the race (default: next race)")
    parser.add_argument("--round", type=int, help="round number of the race")
    parser.add_argument("--refresh", action="store_true", help="download all the data again")
    parser.add_argument("--no-show", action="store_true", help="save charts without opening them")
    args = parser.parse_args()
    if args.round and not args.season:
        parser.error("--round needs --season too")
 
    show = not args.no_show
    OUT_DIR.mkdir(exist_ok=True)
    ergast = Ergast()
 
    race = find_race(ergast, args.season, args.round)
    print(f"🏎️  Target: {race['season']} {race['name']} (round {race['round']}, {race['date']})\n")
 
    print("Loading race results...")
    races = load_races(ergast, race["season"], refresh=args.refresh)
 
    print("Cleaning...")
    df = clean(races)
 
    # Only learn from races that happened before the one we're predicting,
    # so you can also "predict" a past race fairly.
    target_id = race["season"] * 100 + race["round"]
    df = df[df["race_id"] < target_id].reset_index(drop=True)
    df.to_csv(DATA_DIR / "clean.csv", index=False)
 
    print("Building features...")
    df = add_form_features(df)
    df, poles = add_pole_features(df)
    df.to_csv(DATA_DIR / "features.csv", index=False)
    print(f"  {len(df)} results from {df['race_id'].nunique()} races, "
          f"pole sitter won {poles['pole_won'].mean():.0%} of them")
 
    test_season = pick_test_season(df)
    print(f"Checking how it would have done in {test_season}...")
    pre_hits, n, pre_weights = backtest(df, BEFORE_QUALI, test_season)
    post_hits, _, weights = backtest(df, AFTER_QUALI, test_season)
    test = df[df["season"] == test_season]
    pole_hits = int(test[test["from_pole"] == 1]["won"].sum())
    print(f"  before quali model:  {pre_hits}/{n} winners ({pre_hits / n:.0%})")
    print(f"  after quali model:   {post_hits}/{n} winners ({post_hits / n:.0%})")
    print(f"  just picking pole:   {pole_hits}/{n} winners ({pole_hits / n:.0%})")
    chart_features(weights, show)
 
    print(f"Predicting {race['name']}...")
    drivers = build_driver_rows(df, race)
    pole_rate, track_races = pole_rate_at(poles, race["circuit"])
    quali = get_quali(ergast, race)
    ranked, mode = predict(df, drivers, quali, pole_rate)
 
    hits = post_hits if mode.startswith("POST") else pre_hits
    fav = ranked.iloc[0]
    medals = ["🥇", "🥈", "🥉"]
 
    print("\n" + "=" * 50)
    print(f"🏁  {race['name'].upper()} {race['season']}  |  {mode}")
    print("=" * 50)
    print(f"\n🏆 Predicted winner: {fav['driverCode']} ({fav['constructorName']}) "
          f"with {fav['win_chance']:.0%} win chance\n")
    print("Predicted podium")
    for i in range(3):
        r = ranked.iloc[i]
        print(f"  {medals[i]} P{i + 1}: {r['driverCode']:<4} "
              f"{r['constructorName']:<16} {r['win_chance']:.0%}")
    print(f"\n⭐ Pole win rate at this track: {pole_rate:.0%} "
          f"(from {track_races} past races here)")
    print(f"📊 {test_season} backtest: picked {hits}/{n} winners ({hits / n:.0%})")
    if race["round"] == 1:
        print("⚠️  Season opener: driver lineups use last season's grid, "
              "so new signings and rookies won't show up yet.")
    print()
 
    chart_prediction(ranked, mode, race, show)
 
    # Full names for the PDF (VER -> Max Verstappen)
    people = (races.sort_values(["season", "round"])
              .drop_duplicates("driverCode", keep="last")
              .set_index("driverCode"))
    ranked["name"] = [f"{people.at[c, 'givenName']} {people.at[c, 'familyName']}"
                      if c in people.index else c for c in ranked["driverCode"]]
 
    after = mode.startswith("POST")
    report = make_pdf({
        "race": race, "ranked": ranked, "after": after, "hits": hits,
        "pre_hits": pre_hits, "post_hits": post_hits, "pole_hits": pole_hits, "n": n,
        "test_season": test_season, "weights": weights if after else pre_weights,
        "pole_rate": pole_rate, "track_races": track_races,
        "pole_overall": poles["pole_won"].mean(),
        "n_races": df["race_id"].nunique(), "n_rows": len(df),
        "first_season": int(df["season"].min()),
    })
    print(f"📄  Saved {report}")
 
 
if __name__ == "__main__":
    main()
 