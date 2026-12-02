import pandas as pd

races = pd.read_csv("data/races.csv")

print("Columns:", list(races.columns))
print()
print(races.groupby("season").agg(
    races=("round", "nunique"),
    rows=("round", "size"),
))