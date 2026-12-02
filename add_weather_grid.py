"""
Step: add weather + grid (qualifying) features, and see if they help.
 
This is a test step only. It does NOT touch f1_predictor.py.
If the new features score better here, we add them to the full file later.
 
What it does:
  1. Reads data/features.csv (made by add_pole_feature.py)
  2. Downloads qualifying results (saved as data/quali_2022.csv etc.)
  3. Downloads the race calendar for track locations (data/calendar.csv)
  4. Looks up race-day rain for every past race on Open-Meteo (data/weather.csv)
  5. Adds the new features and saves data/features_weather_grid.csv
  6. Trains old vs new features and prints which one picks more winners
 
Run it:
    python add_weather_grid.py
"""
 
import time
from pathlib import Path
 
import pandas as pd
import fastf1
import requests
from fastf1.ergast import Ergast
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
DATA_DIR = Path("data")
 
# Keep FastF1's download cache in this project instead of Windows Temp
Path("cache").mkdir(exist_ok=True)
fastf1.Cache.enable_cache("cache")
PENALTY_PLACES = 3     # starting 3+ places behind your quali spot = penalty
PENALTY_RACES = 10     # penalty rate looks at the last 10 races
WET_MM = 1.0           # 1 mm of rain or more on race day = wet race
 
# Old features (same as train_model.py)
OLD_BEFORE = ["driver_form_pos", "driver_form_pts", "driver_dnf_rate",
              "season_pts_before", "team_form_pts", "track_avg_pos"]
OLD_AFTER = OLD_BEFORE + ["grid", "from_pole", "pole_edge"]
 
# New features: penalty history + rain skill, and qualifying position instead of grid
NEW_BEFORE = OLD_BEFORE + ["driver_penalty_rate", "wet_edge"]
NEW_AFTER = NEW_BEFORE + ["quali_pos", "quali_pole", "quali_pole_edge"]
 
 
def ask_api(call, tries=5, wait=60):
    # Free API blocks you if you go too fast, so wait a minute and retry
    for _ in range(tries):
        try:
            return call()
        except Exception as e:
            if "Too Many Requests" not in str(e):
                raise
            print(f"  API says slow down, waiting {wait}s...")
            time.sleep(wait)
    raise RuntimeError("API still blocking, try again later")
 
 
def download_quali(ergast, season):
    pages = []
    res = ask_api(lambda: ergast.get_qualifying_results(season=season, limit=100))
    while True:
        for i, race in enumerate(res.content):
            race = race.copy()
            race["season"] = season
            race["round"] = res.description.iloc[i]["round"]
            pages.append(race)
        time.sleep(2)
        try:
            res = ask_api(res.get_next_result_page)
        except ValueError:
            break
    return pd.concat(pages, ignore_index=True) if pages else pd.DataFrame()
 
 
def load_quali(ergast, seasons):
    # Old seasons are saved once. The latest season is always downloaded again.
    frames = []
    for season in seasons:
        path = DATA_DIR / f"quali_{season}.csv"
        if path.exists() and season != max(seasons):
            frames.append(pd.read_csv(path))
            continue
        print(f"  downloading qualifying {season}...")
        df = download_quali(ergast, season)
        if not df.empty:
            df.to_csv(path, index=False)
            frames.append(df)
    return pd.concat(frames, ignore_index=True)
 
 
def load_calendar(ergast, seasons):
    path = DATA_DIR / "calendar.csv"
    if path.exists():
        cal = pd.read_csv(path)
        if cal["season"].max() >= max(seasons):
            return cal
    frames = []
    for season in seasons:
        print(f"  downloading calendar {season}...")
        frames.append(ask_api(lambda: ergast.get_race_schedule(season=season)))
        time.sleep(2)
    cal = pd.concat(frames, ignore_index=True)[["season", "round", "raceDate", "lat", "long"]]
    cal.to_csv(path, index=False)
    return cal
 
 
def race_day_rain(lat, long, day):
    r = requests.get("https://archive-api.open-meteo.com/v1/archive",
                     params={"latitude": lat, "longitude": long,
                             "start_date": day, "end_date": day,
                             "daily": "precipitation_sum,temperature_2m_max",
                             "timezone": "auto"},
                     timeout=30)
    r.raise_for_status()
    daily = r.json()["daily"]
    return daily["precipitation_sum"][0], daily["temperature_2m_max"][0]
 
 
def load_weather(calendar, races):
    # One lookup per race, saved to data/weather.csv so it only happens once
    path = DATA_DIR / "weather.csv"
    if path.exists():
        cache = pd.read_csv(path)
    else:
        cache = pd.DataFrame(columns=["season", "round", "rain_mm", "temp_c"])
    have = set(zip(cache["season"], cache["round"]))
 
    todo = calendar.merge(races, on=["season", "round"])
    todo = todo[[(s, r) not in have for s, r in zip(todo["season"], todo["round"])]]
    if len(todo):
        print(f"  looking up weather for {len(todo)} races (takes a minute)...")
 
    new_rows = []
    for _, r in todo.iterrows():
        day = str(pd.to_datetime(r["raceDate"]).date())
        try:
            rain, temp = race_day_rain(r["lat"], r["long"], day)
        except Exception as e:
            print(f"  weather failed for {r['season']} round {r['round']} ({e})")
            continue
        new_rows.append({"season": r["season"], "round": r["round"],
                         "rain_mm": rain, "temp_c": temp})
        time.sleep(0.3)
 
    if new_rows:
        cache = pd.concat([cache, pd.DataFrame(new_rows)], ignore_index=True)
        cache.to_csv(path, index=False)
    return cache
 
 
def add_new_features(df, quali, weather):
    # Qualifying position (if missing, fall back to grid)
    q = (quali[["season", "round", "driverCode", "position"]]
         .rename(columns={"position": "quali_pos"})
         .drop_duplicates(["season", "round", "driverCode"]))
    df = df.merge(q, on=["season", "round", "driverCode"], how="left")
    df["quali_pos"] = df["quali_pos"].fillna(df["grid"])
 
    # Pole = fastest in qualifying (not where they started after penalties)
    df["quali_pole"] = (df["quali_pos"] == 1).astype(int)
    df["quali_pole_edge"] = df["quali_pole"] * df["pole_rate_track"]
 
    # Started further back than qualified = grid penalty
    df["grid_drop"] = (df["grid"] - df["quali_pos"]).clip(lower=0)
 
    # Rain on race day (no data = assume dry)
    df = df.merge(weather[["season", "round", "rain_mm", "temp_c"]],
                  on=["season", "round"], how="left")
    df["rain_mm"] = df["rain_mm"].fillna(0)
    df["wet_race"] = (df["rain_mm"] >= WET_MM).astype(int)
 
    # Only past races count, that's what shift(1) does
    df = df.sort_values(["race_id", "position"]).reset_index(drop=True)
    by_driver = df.groupby("driverCode")
 
    # How often this driver got a grid penalty in their last 10 races
    df["penalised"] = (df["grid_drop"] >= PENALTY_PLACES).astype(int)
    df["driver_penalty_rate"] = by_driver["penalised"].transform(
        lambda s: s.shift(1).rolling(PENALTY_RACES, min_periods=1).mean()).fillna(0)
 
    # Rain skill: past wet-race finish minus past normal finish
    # Negative = better than usual in the rain
    df["wet_pos"] = df["position"].where(df["wet_race"] == 1)
    past_wet = df.groupby("driverCode")["wet_pos"].transform(lambda s: s.shift(1).expanding().mean())
    past_all = by_driver["position"].transform(lambda s: s.shift(1).expanding().mean())
    df["driver_wet_delta"] = (past_wet - past_all).fillna(0)
 
    # Only switched on when it rains. Positive = good news for that driver.
    df["wet_edge"] = df["wet_race"] * -df["driver_wet_delta"]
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
    seasons = sorted(df["season"].unique())
    print(f"Loaded features.csv: {len(df)} rows, {df['race_id'].nunique()} races")
 
    ergast = Ergast(result_type="pandas", auto_cast=True)
    print("Getting qualifying...")
    quali = load_quali(ergast, seasons)
    print("Getting calendar...")
    calendar = load_calendar(ergast, seasons)
    print("Getting weather...")
    races = df[["season", "round"]].drop_duplicates()
    weather = load_weather(calendar, races)
 
    df = add_new_features(df, quali, weather)
    df.to_csv(DATA_DIR / "features_weather_grid.csv", index=False)
 
    per_race = df.drop_duplicates("race_id")
    print(f"\nWet races found: {per_race['wet_race'].sum()} of {len(per_race)}")
    print(f"Grid penalties found (3+ places): {df['penalised'].sum()}")
    print("Saved data/features_weather_grid.csv")
 
    test_season = int(df["season"].max())
    print(f"\nOld vs new features, tested on {test_season}:")
    rows = [("old before quali", OLD_BEFORE), ("new before quali", NEW_BEFORE),
            ("old after quali", OLD_AFTER), ("new after quali", NEW_AFTER)]
    result = {}
    for name, feats in rows:
        hits, top3, n = score(df, feats, test_season)
        result[name] = (hits, top3)
        print(f"  {name:<17} winners {hits:>2}/{n}   in top 3 {top3:>2}/{n}")
 
    test = df[df["season"] == test_season]
    print(f"  {'just pick pole':<17} winners {int(test[test['quali_pole'] == 1]['won'].sum()):>2}/{n}")
 
    print()
    for mode in ["before quali", "after quali"]:
        old, new = result[f"old {mode}"], result[f"new {mode}"]
        verdict = "NEW is better, worth adding" if new > old else "no gain, keep the old one"
        print(f"  {mode}: {verdict}")
 
 
if __name__ == "__main__":
    main()
 