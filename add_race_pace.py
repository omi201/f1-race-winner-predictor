"""
Step: add race pace features, and see if they help.
 
This is a test step only. It does NOT touch f1_predictor.py.
No downloads needed, it uses the fastest lap times already in data/races.csv.
 
The idea: finishing position can hide how fast a car really is (crashes,
bad pit stops, safety cars). The fastest lap each driver set in a race is a
cleaner look at raw speed, so it's the closest free thing to "who brought
the best upgrades".
 
What it does:
  1. Reads data/features.csv (made by add_pole_feature.py) and data/races.csv
  2. Works out how far each driver's fastest lap was off the best lap of that race, in %
  3. Averages that over the last 5 races, for the driver and for the team
  4. Saves data/features_race_pace.csv
  5. Trains old vs new features and prints which one picks more winners
 
Run it:
    python add_race_pace.py
"""
 
from pathlib import Path
 
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
 
DATA_DIR = Path("data")
PACE_RACES = 5      # "recent pace" = last 5 races
MAX_GAP = 5.0       # laps more than 5% off are cut down to 5% (in-laps, damage, etc.)
 
# Old features (same as train_model.py)
OLD_BEFORE = ["driver_form_pos", "driver_form_pts", "driver_dnf_rate",
              "season_pts_before", "team_form_pts", "track_avg_pos"]
OLD_AFTER = OLD_BEFORE + ["grid", "from_pole", "pole_edge"]
 
# New: add recent race pace for the driver and the team
NEW_BEFORE = OLD_BEFORE + ["driver_pace_gap", "team_pace_gap"]
NEW_AFTER = NEW_BEFORE + ["grid", "from_pole", "pole_edge"]
 
 
def lap_gaps(races):
    # Fastest lap comes as text like "0 days 00:01:34.570000", turn it into seconds
    laps = races[["season", "round", "driverCode", "constructorName", "fastestLapTime"]].copy()
    laps["lap_s"] = pd.to_timedelta(laps["fastestLapTime"], errors="coerce").dt.total_seconds()
 
    # How far off the best lap of that race, in %. 0 = set the fastest lap.
    best = laps.groupby(["season", "round"])["lap_s"].transform("min")
    laps["pace_gap"] = ((laps["lap_s"] / best - 1) * 100).clip(upper=MAX_GAP)
    return laps[["season", "round", "driverCode", "constructorName", "pace_gap"]]
 
 
def add_pace_features(df, races):
    df = df.merge(lap_gaps(races).drop_duplicates(["season", "round", "driverCode"]),
                  on=["season", "round", "driverCode", "constructorName"], how="left")
    df = df.sort_values(["race_id", "position"]).reset_index(drop=True)
 
    # Driver: average gap over their last 5 races (shift(1) = only past races)
    # No lap time (crashed on lap 1 etc.) just gets skipped by the average
    df["driver_pace_gap"] = df.groupby("driverCode")["pace_gap"].transform(
        lambda s: s.shift(1).rolling(PACE_RACES, min_periods=1).mean())
 
    # Team: the faster of the two cars each race, averaged over the last 5 races
    team = (df.groupby(["constructorName", "race_id"], as_index=False)["pace_gap"]
            .min().sort_values("race_id"))
    team["team_pace_gap"] = team.groupby("constructorName")["pace_gap"].transform(
        lambda s: s.shift(1).rolling(PACE_RACES, min_periods=1).mean())
    df = df.merge(team[["constructorName", "race_id", "team_pace_gap"]],
                  on=["constructorName", "race_id"], how="left")
 
    # Rookies / new teams have no history yet, give them an average-ish value
    df["driver_pace_gap"] = df["driver_pace_gap"].fillna(df["driver_pace_gap"].median())
    df["team_pace_gap"] = df["team_pace_gap"].fillna(df["team_pace_gap"].median())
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
 
    df = add_pace_features(df, races)
    df.to_csv(DATA_DIR / "features_race_pace.csv", index=False)
    print(f"Lap times found for {df['pace_gap'].notna().mean():.0%} of results")
    print("Saved data/features_race_pace.csv")
 
    # Who looks fastest right now? (last 5 races, team's best car)
    latest = df[df["race_id"] == df["race_id"].max()]
    teams = (latest.groupby("constructorName")["team_pace_gap"].first()
             .sort_values().head(5))
    print("\nFastest teams lately (avg % off the best lap, lower = faster):")
    for team, gap in teams.items():
        print(f"  {team:<16} {gap:.2f}%")
 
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
        verdict = "NEW is better, worth adding" if new > old else "no gain, keep the old one"
        print(f"  {mode}: {verdict}")
 
 
if __name__ == "__main__":
    main()
 