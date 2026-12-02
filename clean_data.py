import pandas as pd

races = pd.read_csv("data/races.csv")

# 1. Keep only useful columns
cols = ["season", "round", "raceName", "circuitId",
        "driverCode", "constructorName",
        "grid", "position", "positionText", "points", "status"]
df = races[cols].copy()

# 2. Remove exact duplicate rows
df = df.drop_duplicates()

# 3. Pit lane starts (grid 0) -> back of the grid
back_of_grid = df.groupby(["season", "round"])["grid"].transform("max") + 1
df.loc[df["grid"] == 0, "grid"] = back_of_grid

# 4. Finished = classified with a number (not R/D/W)
df["finished"] = df["positionText"].astype(str).str.isdigit().astype(int)

# 5. Target and special columns
df["won"] = (df["position"] == 1).astype(int)
df["from_pole"] = (df["grid"] == 1).astype(int)

# 6. Sort by time
df = df.sort_values(["season", "round", "position"]).reset_index(drop=True)

df.to_csv("data/clean.csv", index=False)
print("Clean rows:", len(df))
print("Missing values:\n", df.isna().sum()[df.isna().sum() > 0])

# Sneak peek at our special feature
poles = df[df["from_pole"] == 1]
print(f"\nPole sitter won {poles['won'].mean():.0%} of {len(poles)} races")