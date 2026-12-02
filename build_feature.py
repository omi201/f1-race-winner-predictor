import pandas as pd

df = pd.read_csv("data/clean.csv")
df = df.sort_values(["season", "round"]).reset_index(drop=True)
df["race_id"] = df["season"] * 100 + df["round"]


def past_rolling(col, window, by="driverCode"):
    # average of the last `window` races, NOT including this one
    return df.groupby(by)[col].transform(
        lambda s: s.shift(1).rolling(window, min_periods=1).mean())


# Driver recent form (last 5 races)
df["driver_form_pos"] = past_rolling("position", 5)
df["driver_form_pts"] = past_rolling("points", 5)

# Reliability: DNF rate over last 10 races
df["driver_dnf_rate"] = 1 - past_rolling("finished", 10)

# Championship points so far this season
df["season_pts_before"] = df.groupby(["season", "driverCode"])["points"] \
    .transform(lambda s: s.shift(1).cumsum())

# Team pace: team's total points per race, averaged over last 5
team = df.groupby(["constructorName", "race_id"], as_index=False)["points"].sum()
team = team.sort_values("race_id")
team["team_form_pts"] = team.groupby("constructorName")["points"] \
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
df = df.merge(team[["constructorName", "race_id", "team_form_pts"]],
              on=["constructorName", "race_id"], how="left")

# Track history: driver's average finish at this circuit before
df["track_avg_pos"] = df.groupby(["driverCode", "circuitId"])["position"] \
    .transform(lambda s: s.shift(1).expanding().mean())

# Fill gaps (rookies, first races, new tracks)
df["driver_form_pos"] = df["driver_form_pos"].fillna(15)
df["track_avg_pos"] = df["track_avg_pos"].fillna(df["driver_form_pos"])
df["driver_form_pts"] = df["driver_form_pts"].fillna(0)
df["season_pts_before"] = df["season_pts_before"].fillna(0)
df["team_form_pts"] = df["team_form_pts"].fillna(0)
df["driver_dnf_rate"] = df["driver_dnf_rate"].fillna(df["driver_dnf_rate"].mean())

df.to_csv("data/features.csv", index=False)

# Sanity check: who was in form going into Qatar 2026?
last = df[df["race_id"] == df["race_id"].max()]
print(last.sort_values("driver_form_pts", ascending=False)
      [["driverCode", "constructorName", "driver_form_pts",
        "team_form_pts", "season_pts_before"]].head(5))