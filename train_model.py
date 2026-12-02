import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data/features.csv")

PRE = ["driver_form_pos", "driver_form_pts", "driver_dnf_rate",
       "season_pts_before", "team_form_pts", "track_avg_pos"]
POST = PRE + ["grid", "from_pole", "pole_edge"]

train = df[df["season"] < 2026]
test = df[df["season"] == 2026]


def evaluate(features, name):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[features], train["won"])

    t = test.copy()
    t["win_prob"] = model.predict_proba(t[features])[:, 1]
    picks = t.loc[t.groupby("race_id")["win_prob"].idxmax()]
    print(f"{name}: picked the winner in {picks['won'].sum()}/{len(picks)} "
          f"races ({picks['won'].mean():.0%})")

    coefs = pd.Series(model[-1].coef_[0], index=features)
    print(coefs.sort_values(key=abs, ascending=False).round(2).to_string(), "\n")
    return coefs


evaluate(PRE, "Pre-qualifying model")
post_coefs = evaluate(POST, "Post-qualifying model")

baseline = test[test["from_pole"] == 1]["won"].mean()
print(f"Baseline 'just pick the pole sitter': {baseline:.0%}")

# ---------- Feature chart ----------
c = post_coefs.sort_values()
colors = ["#E10600" if v > 0 else "#1F77B4" for v in c]

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(c.index, c.values, color=colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("What drives a win? (red = helps, blue = hurts)",
             loc="left", fontweight="bold")
ax.set_xlabel("Effect on win chance per 1 standard deviation")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()

os.makedirs("outputs", exist_ok=True)
plt.savefig("outputs/feature_importance.png", dpi=150)
print("🖼️  Chart saved to outputs/feature_importance.png")
plt.show()