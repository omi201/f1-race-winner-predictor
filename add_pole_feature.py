import pandas as pd

df = pd.read_csv("data/features.csv")

# One row per race: did the pole sitter win?
race = (df[df["from_pole"] == 1]
        .groupby("race_id")
        .agg(circuitId=("circuitId", "first"),
             pole_driver=("driverCode", "first"),
             pole_won=("won", "max"))
        .reset_index()
        .sort_values("race_id"))

# Overall pole win rate BEFORE each race
race["pole_rate_overall"] = race["pole_won"].shift(1).expanding().mean().fillna(0.5)

# Same rate at this track, from earlier races there
g = race.groupby("circuitId")["pole_won"]
track_wins = g.transform(lambda s: s.shift(1).cumsum()).fillna(0)
track_races = g.cumcount()  # how many earlier races at this track

# Blend track and overall (small samples lean on the overall rate)
K = 3
race["pole_rate_track"] = (track_wins + K * race["pole_rate_overall"]) / (track_races + K)

df = df.merge(race[["race_id", "pole_rate_overall", "pole_rate_track"]],
              on="race_id", how="left")
df["pole_edge"] = df["from_pole"] * df["pole_rate_track"]

df.to_csv("data/features.csv", index=False)

# Yas Marina history
yas = race[race["circuitId"] == "yas_marina"].merge(
    df[df["won"] == 1][["race_id", "driverCode"]], on="race_id")
yas = yas.rename(columns={"driverCode": "winner"})
print(yas[["race_id", "pole_driver", "winner", "pole_won", "pole_rate_track"]])