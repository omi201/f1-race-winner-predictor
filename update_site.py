"""
Step: save the latest prediction for the website (GitHub Pages).
 
This is a separate step. It does NOT change f1_predictor.py, it borrows its
functions (same folder), runs the same prediction, and writes:
 
"""
 
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
 
from fastf1.ergast import Ergast
 
import f1_predictor as f1
 
DOCS_DIR = Path("docs")
 
 
def race_start(ergast, race):
    # Lights-out time in UTC, for the countdown on the website.
    # Returns None if the calendar doesn't have a start time yet.
    try:
        cal = ergast.get_race_schedule(season=race["season"])
        row = cal[cal["round"] == race["round"]].iloc[0]
        hhmm = str(row["raceTime"])[:5]          # e.g. "13:00"
        if len(hhmm) < 5 or hhmm[2] != ":":
            return None
        return f"{race['date']}T{hhmm}:00+00:00"
    except Exception as e:
        print(f"  no race start time ({e})")
        return None
 
 
def race_result(ergast, race):
    # Top 3 from the official results, or None if the race isn't published yet.
    try:
        res = ergast.get_race_results(season=race["season"], round=race["round"]).content
        if not res or res[0].empty:
            return None
        podium = res[0].sort_values("position")["driverCode"].head(3).tolist()
        return {"winner": podium[0], "podium": podium}
    except Exception as e:
        print(f"  no race result yet ({e})")
        return None


def load_saved():
    # The prediction already on the website, as a dict (None if there isn't one).
    path = DOCS_DIR / "prediction.js"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";")
    return json.loads(text)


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
    pre_hits, n, _ = f1.backtest(df, f1.BEFORE_QUALI, test_season)
    post_hits, _, _ = f1.backtest(df, f1.AFTER_QUALI, test_season)
    test = df[df["season"] == test_season]
    pole_hits = int(test[test["from_pole"] == 1]["won"].sum())
 
    print("Predicting...")
    drivers = f1.build_driver_rows(df, race)
    pole_rate, track_races = f1.pole_rate_at(poles, race["circuit"])
    quali = f1.get_quali(ergast, race)
    ranked, mode = f1.predict(df, drivers, quali, pole_rate)
    after = mode.startswith("POST")
 
    # The website's grid simulator runs the after-qualifying model in the
    # browser, so save that model's numbers too (scaler + weights).
    model = f1.new_model().fit(df[f1.AFTER_QUALI], df["won"])
    scaler, logreg = model[0], model[-1]
 
    # Full names (VER -> Max Verstappen)
    people = (races.sort_values(["season", "round"])
              .drop_duplicates("driverCode", keep="last")
              .set_index("driverCode"))
    names = {c: f"{people.at[c, 'givenName']} {people.at[c, 'familyName']}"
             for c in drivers["driverCode"] if c in people.index}
 
    grid = None
    if after:
        grid = ranked.sort_values("grid")["driverCode"].tolist()
 
    return {
        "race": {"name": race["name"], "season": race["season"], "round": race["round"],
                 "date": str(race["date"]), "circuit": race["circuit"],
                 "start": race_start(ergast, race)},
        "mode": "post" if after else "pre",
        # Saved in UTC; the website shows it in each visitor's own time zone
        "updated": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "ranked": [[r["driverCode"], r["constructorName"], round(float(r["win_chance"]), 4)]
                   for _, r in ranked.iterrows()],
        "grid": grid,
        "names": names,
        "backtest": {"season": test_season, "n": n, "pre": pre_hits,
                     "post": post_hits, "pole": pole_hits},
        "pole_rate": round(float(pole_rate), 4),
        "track_races": int(track_races),
        "model": {"mean": [round(float(v), 4) for v in scaler.mean_],
                  "scale": [round(float(v), 4) for v in scaler.scale_],
                  "coef": [round(float(v), 4) for v in logreg.coef_[0]],
                  "b": round(float(logreg.intercept_[0]), 4)},
        "drivers": [[r["driverCode"], r["constructorName"]] +
                    [round(float(r[c]), 3) for c in f1.BEFORE_QUALI]
                    for _, r in drivers.iterrows()],
    }
 
 
def save_for_site(pred):
    DOCS_DIR.mkdir(exist_ok=True)
    path = DOCS_DIR / "prediction.js"
    text = json.dumps(pred, ensure_ascii=False)
    # A .js file (not .json) so the page also works when you double-click it locally
    path.write_text("window.PREDICTION = " + text + ";\n", encoding="utf-8")
    return path
 
 
def main():
    parser = argparse.ArgumentParser(description="Save the latest prediction for the website")
    parser.add_argument("--season", type=int)
    parser.add_argument("--round", type=int)
    args = parser.parse_args()
    if args.round and not args.season:
        parser.error("--round needs --season too")
 
    try:
        pred = run_prediction(args.season, args.round)
    except SystemExit as e:
        # Off-season: next year's calendar isn't out yet. Keep the last
        # prediction on the site and add how that race actually finished.
        pred = None if args.season else load_saved()
        if pred is None:
            raise
        print(f"{e} Keeping the last prediction and adding its result.")

    result = race_result(Ergast(), pred["race"])
    saved = load_saved()
    same_race = saved and [saved["race"]["season"], saved["race"]["round"]] == \
        [pred["race"]["season"], pred["race"]["round"]]
    if not result and same_race:
        # API hasn't published the result yet, so keep the one already on the site
        result = saved.get("result")
    if result:
        pred["result"] = result
        print(f"Race result: {pred['names'].get(result['winner'], result['winner'])} won")
    path = save_for_site(pred)
    top = pred["ranked"][0]
    print(f"\nPredicted winner: {pred['names'].get(top[0], top[0])} ({top[2]:.0%}), "
          f"{'after' if pred['mode'] == 'post' else 'before'} qualifying")
    print(f"Saved {path}")
    print("Now push it: git add docs, git commit -m \"Update prediction\", git push")
 
 
if __name__ == "__main__":
    main()
 