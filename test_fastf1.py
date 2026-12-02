from fastf1.ergast import Ergast

ergast = Ergast()

# 2025 Abu Dhabi GP was round 24
res = ergast.get_race_results(season=2025, round=24)
df = res.content[0]

print(df[["driverCode", "constructorName", "grid", "position"]])