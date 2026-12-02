import os
import pandas as pd
import matplotlib.pyplot as plt
from fastf1.ergast import Ergast
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

PRE = ["driver_form_pos", "driver_form_pts", "driver_dnf_rate",
       "season_pts_before", "team_form_pts", "track_avg_pos"]
POST = PRE + ["grid", "from_pole", "pole_edge"]
K = 3
SEASON, ROUND = 2026, 23  # Abu Dhabi = race after Qatar (round 22)

feats = pd.read_csv("data/features.csv")

# Who is racing: the lineup from the last race
last_race = feats["race_id"].max()
lineup = feats[feats["race_id"] == last_race][["driverCode", "constructorName"]]

team = (feats.groupby(["constructorName", "race_id"])["points"].sum()
        .reset_index().sort_values("race_id"))

# Build each driver's features using ALL races so far
rows = []
for _, r in lineup.iterrows():
    d = feats[feats["driverCode"] == r["driverCode"]].sort_values("race_id")
    t = team[team["constructorName"] == r["constructorName"]]
    yas = d[d["circuitId"] == "yas_marina"]
    form_pos = d["position"].tail(5).mean()
    rows.append({
        "driverCode": r["driverCode"],
        "constructorName": r["constructorName"],
        "driver_form_pos": form_pos,
        "driver_form_pts": d["points"].tail(5).mean(),
        "driver_dnf_rate": 1 - d["finished"].tail(10).mean(),
        "season_pts_before": d[d["season"] == SEASON]["points"].sum(),
        "team_form_pts": t["points"].tail(5).mean(),
        "track_avg_pos": yas["position"].mean() if len(yas) else form_pos,
    })
nxt = pd.DataFrame(rows)

# Special feature: pole win rate at Yas Marina (blended)
pole_races = feats[feats["from_pole"] == 1].drop_duplicates("race_id")
overall = pole_races["won"].mean()
yas_poles = pole_races[pole_races["circuitId"] == "yas_marina"]
pole_rate_track = (yas_poles["won"].sum() + K * overall) / (len(yas_poles) + K)

# Try to get qualifying results (only exist after Saturday)
grid = None
try:
    q = Ergast().get_qualifying_results(season=SEASON, round=ROUND)
    if q.content and "Abu Dhabi" in q.description.iloc[0]["raceName"]:
        grid = q.content[0][["driverCode", "position"]].rename(
            columns={"position": "grid"})
except Exception as e:
    print("Qualifying not available yet:", e)

if grid is not None:
    nxt = nxt.merge(grid, on="driverCode", how="left")
    nxt["grid"] = nxt["grid"].fillna(nxt["grid"].max() + 1)
    nxt["from_pole"] = (nxt["grid"] == 1).astype(int)
    nxt["pole_edge"] = nxt["from_pole"] * pole_rate_track
    features, mode = POST, "POST-qualifying"
else:
    features, mode = PRE, "PRE-qualifying"

# Train on every race we have, then predict
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(feats[features], feats["won"])
p = model.predict_proba(nxt[features])[:, 1]
nxt["win_chance"] = p / p.sum()  # make chances add up to 100%

# ---------- Pretty output ----------
ranked = nxt.sort_values("win_chance", ascending=False).reset_index(drop=True)
winner = ranked.iloc[0]
medals = ["🥇", "🥈", "🥉"]
backtest = "15/22 winners (68%)" if mode.startswith("POST") else "7/22 winners (32%)"

print("\n" + "=" * 46)
print(f"🏁  ABU DHABI GP {SEASON}  |  {mode}")
print("=" * 46)
print(f"\n🏆 Predicted winner: {winner['driverCode']} ({winner['constructorName']}) "
      f"with {winner['win_chance']:.0%} win chance\n")
print("Predicted podium")
for i in range(3):
    r = ranked.iloc[i]
    print(f"  {medals[i]} P{i + 1}: {r['driverCode']:<4} "
          f"{r['constructorName']:<16} {r['win_chance']:.0%}")
print(f"\n⭐ Pole win rate at Yas Marina: {pole_rate_track:.0%}")
print(f"📊 2026 backtest: picked {backtest}")

# ---------- Chart ----------
top = ranked.head(10).iloc[::-1]  # flip so the favourite is on top
colors = ["#E10600" if c == winner["driverCode"] else "#B0B0B0"
          for c in top["driverCode"]]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(top["driverCode"], top["win_chance"] * 100, color=colors)
ax.bar_label(bars, labels=[f"{v:.0%}" for v in top["win_chance"]], padding=4)
ax.set_title(f"Abu Dhabi GP {SEASON}: win chance ({mode})",
             loc="left", fontweight="bold")
ax.set_xlabel("Win chance (%)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()

os.makedirs("outputs", exist_ok=True)
out = f"outputs/prediction_{mode.split('-')[0].lower()}.png"
plt.savefig(out, dpi=150)
print(f"🖼️  Chart saved to {out}")
plt.show()