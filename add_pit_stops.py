"""
Step: add pit stop speed features, and see if they help.
 
This is a test step only. It does NOT touch f1_predictor.py.
 
The idea: a slow pit crew can throw away a win, and a team that keeps
fumbling stops is a team you shouldn't bet on. It's the closest free
thing we have to "strategy".
 
How pit stop time is measured: the API gives the time from pit entry to
pit exit. Pit lanes are different lengths at every track, so each stop is
compared with the middle (median) stop of that race. -0.5 = half a second
quicker than a normal stop that day.
 
What it does:
  1. Reads data/features.csv (made by add_pole_feature.py) and data/races.csv
  2. Downloads every pit stop since 2022 (saved to data/pitstops.csv, only once)
  3. Works out each team's recent pit stop speed and how often they botch one
  4. Saves data/features_pit_stops.csv
  5. Trains old vs new features and prints which one picks more winners
 
Run it:
    python add_pit_stops.py
"""
 
import time
from pathlib import Path
 
import fastf1
import pandas as pd
from fastf1.ergast import Ergast
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
DATA_DIR = Path("data")
PIT_RACES = 5        # "recent pit stops" = team's last 5 races
SLOW_STOP = 3.0      # 3+ seconds slower than a normal stop = botched stop
IGNORE_OVER = 15.0   # 15+ seconds off = penalty, damage or red flag, not the crew's fault
 
# Keep FastF1's download cache in this project instead of Windows Temp
Path("cache").mkdir(exist_ok=True)
fastf1.Cache.configure(cache_dir="cache")
 
# Old features (same as train_model.py)
OLD_BEFORE = ["driver_form_pos", "driver_form_pts", "driver_dnf_rate",
              "season_pts_before", "team_form_pts", "track_avg_pos"]
OLD_AFTER = OLD_BEFORE + ["grid", "from_pole", "pole_edge"]
 
# New: add the team's recent pit stop speed and botched-stop rate
NEW_BEFORE = OLD_BEFORE + ["team_pit_loss", "team_slow_stop_rate"]
NEW_AFTER = NEW_BEFORE + ["grid", "from_pole", "pole_edge"]
 
 
def ask_api(call, tries=5):
    # The free API sometimes says "Too Many Requests" (going too fast) or
    # "Bad Gateway" (server hiccup). Both go away if you wait, so wait and retry.
    for _ in range(tries):
        try:
            return call()
        except Exception as e:
            msg = str(e)
            if "Too Many Requests" in msg:
                wait = 60
            elif "Gateway" in msg or "Service Unavailable" in msg or "timed out" in msg:
                wait = 20
            else:
                raise
            print(f"  API hiccup ({msg.splitlines()[-1][:40]}), waiting {wait}s...")
            time.sleep(wait)
    raise RuntimeError("API still not answering, try again in a few minutes")
 
 
def to_seconds(col):
    # Durations come as "24.205" or "1:14.773" (or already as time objects)
    if pd.api.types.is_timedelta64_dtype(col):
        return col.dt.total_seconds()
 
    def one(x):
        parts = str(x).split(":")
        try:
            return sum(float(p) * 60 ** i for i, p in enumerate(reversed(parts)))
        except ValueError:
            return float("nan")
    return col.map(one)
 
 
def load_pit_stops(ergast, races):
    # One API call per race, so it's slow the first time (about 2-3 minutes).
    # Everything is saved to data/pitstops.csv and only new races are fetched next time.
    path = DATA_DIR / "pitstops.csv"
    cache = pd.read_csv(path) if path.exists() else pd.DataFrame(
        columns=["season", "round", "driverId", "stop", "duration_s"])
    have = set(zip(cache["season"], cache["round"]))
    todo = [(s, r) for s, r in races if (s, r) not in have]
    if todo:
        print(f"  downloading pit stops for {len(todo)} races (a few minutes)...")
 
    for i, (season, rnd) in enumerate(todo, 1):
        res = ask_api(lambda: ergast.get_pit_stops(season=int(season), round=int(rnd), limit=100))
        if res.content:
            stops = res.content[0][["driverId", "stop", "duration"]].copy()
            stops["duration_s"] = to_seconds(stops.pop("duration"))
            stops["season"], stops["round"] = season, rnd
            # Save after every race, so if it crashes halfway nothing is lost
            cache = pd.concat([cache, stops], ignore_index=True)
            cache.to_csv(path, index=False)
        if i % 20 == 0:
            print(f"  {i}/{len(todo)} races done")
        time.sleep(1)
    return cache
 
 
def add_pit_features(df, races, stops):
    # Which driver drove for which team in each race
    who = races[["season", "round", "driverId", "driverCode", "constructorName"]].drop_duplicates()
    stops = stops.merge(who, on=["season", "round", "driverId"], how="inner")
 
    # Compare every stop with the normal stop of that race
    normal = stops.groupby(["season", "round"])["duration_s"].transform("median")
    stops["pit_loss"] = stops["duration_s"] - normal
    stops = stops[stops["pit_loss"] < IGNORE_OVER]
    stops["slow_stop"] = (stops["pit_loss"] >= SLOW_STOP).astype(int)
 
    # One row per team per race
    team = (stops.groupby(["season", "round", "constructorName"], as_index=False)
            .agg(pit_loss=("pit_loss", "median"), slow=("slow_stop", "mean")))
    team["race_id"] = team["season"] * 100 + team["round"]
    team = team.sort_values("race_id")
 
    # Only past races count, that's what shift(1) does
    by_team = team.groupby("constructorName")
    team["team_pit_loss"] = by_team["pit_loss"].transform(
        lambda s: s.shift(1).rolling(PIT_RACES, min_periods=1).mean())
    team["team_slow_stop_rate"] = by_team["slow"].transform(
        lambda s: s.shift(1).rolling(PIT_RACES, min_periods=1).mean())
 
    df = df.merge(team[["race_id", "constructorName", "team_pit_loss", "team_slow_stop_rate"]],
                  on=["race_id", "constructorName"], how="left")
 
    # Teams can skip stops in a race (or be new), so carry their last known value forward
    df = df.sort_values("race_id").reset_index(drop=True)
    for col in ["team_pit_loss", "team_slow_stop_rate"]:
        df[col] = df.groupby("constructorName")[col].ffill().fillna(df[col].median())
    return df
 
 
def score(df, features, test_season):
    # Train on older seasons, test race by race on the latest one
    train = df[df["season"] < test_season]
    test = df[df["season"] == test_season].copy()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[features], train["won"])
    test["prob"] = model.predict_proba(test[features])[:, 1]
    picks = test.loc[test.groupby("race_id")["prob"].idxmax()]
    top3 = sum(g.nlargest(3, "prob")["won"].sum() for _, g in test.groupby("race_id"))
    return int(picks["won"].sum()), int(top3), len(picks)
 
 
def main():
    df = pd.read_csv(DATA_DIR / "features.csv")
    races = pd.read_csv(DATA_DIR / "races.csv")
    print(f"Loaded features.csv: {len(df)} rows, {df['race_id'].nunique()} races")
 
    ergast = Ergast(result_type="pandas", auto_cast=True)
    print("Getting pit stops...")
    race_list = sorted(set(zip(df["season"], df["round"])))
    stops = load_pit_stops(ergast, race_list)
    print(f"  {len(stops)} pit stops from {stops[['season', 'round']].drop_duplicates().shape[0]} races")
 
    df = add_pit_features(df, races, stops)
    df.to_csv(DATA_DIR / "features_pit_stops.csv", index=False)
    print("Saved data/features_pit_stops.csv")
 
    # Best pit crews lately
    latest = df[df["race_id"] == df["race_id"].max()]
    crews = (latest.groupby("constructorName")[["team_pit_loss", "team_slow_stop_rate"]]
             .first().sort_values("team_pit_loss"))
    print("\nPit crews lately (seconds vs a normal stop, lower = quicker):")
    for team, row in crews.iterrows():
        print(f"  {team:<16} {row['team_pit_loss']:+.2f}s   botched {row['team_slow_stop_rate']:.0%}")
 
    test_season = int(df["season"].max())
    print(f"\nOld vs new features, tested on {test_season}:")
    result = {}
    for name, feats in [("old before quali", OLD_BEFORE), ("new before quali", NEW_BEFORE),
                        ("old after quali", OLD_AFTER), ("new after quali", NEW_AFTER)]:
        hits, top3, n = score(df, feats, test_season)
        result[name] = (hits, top3)
        print(f"  {name:<17} winners {hits:>2}/{n}   in top 3 {top3:>2}/{n}")
 
    print()
    for mode in ["before quali", "after quali"]:
        old, new = result[f"old {mode}"], result[f"new {mode}"]
        if new[0] > old[0] and new[1] >= old[1]:
            verdict = "NEW is better, worth adding"
        elif new == old:
            verdict = "tie, keep the old one"
        elif new[0] >= old[0] and new[1] >= old[1]:
            verdict = "slightly better, but tiny"
        else:
            verdict = "no real gain, keep the old one"
        print(f"  {mode}: {verdict}")
 
 
if __name__ == "__main__":
    main()
 