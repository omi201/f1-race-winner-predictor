import os
import time
import pandas as pd
from fastf1.ergast import Ergast

ergast = Ergast()


def with_retry(call):
    # If the API says "Too Many Requests", wait a minute and try again
    for attempt in range(5):
        try:
            return call()
        except Exception as e:
            if "Too Many Requests" in str(e):
                print("  rate limited, waiting 60s...")
                time.sleep(60)
            else:
                raise
    raise RuntimeError("Gave up after 5 tries")


all_rows = []
for season in range(2022, 2027):
    path = f"data/season_{season}.csv"
    if os.path.exists(path):
        print(season, "already saved, skipping")
        all_rows.append(pd.read_csv(path))
        continue

    season_rows = []
    res = with_retry(lambda: ergast.get_race_results(season=season, limit=100))
    while True:
        for i, df in enumerate(res.content):
            info = res.description.iloc[i]
            df = df.copy()
            df["season"] = season
            df["round"] = info["round"]
            df["raceName"] = info["raceName"]
            df["circuitId"] = info["circuitId"]
            season_rows.append(df)
        time.sleep(2)
        try:
            res = with_retry(res.get_next_result_page)
        except ValueError:
            break  # no more pages, season done

    season_df = pd.concat(season_rows, ignore_index=True)
    season_df.to_csv(path, index=False)
    print(season, "saved", season_df["round"].nunique(), "races")
    all_rows.append(season_df)
    time.sleep(2)

races = pd.concat(all_rows, ignore_index=True)
races.to_csv("data/races.csv", index=False)
print("Saved", races.shape)