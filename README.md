# 🏁 F1 Abu Dhabi GP 2026 Winner Predictor

Predicting the winner of the 2026 Abu Dhabi Grand Prix at Yas Marina with machine learning, using every race result since 2022.

![Prediction](outputs/prediction_pre.png)

## The idea

Recent form tells you who is fast. Qualifying tells you where they start. At a track where overtaking is hard, where you start matters a lot, so this project measures one specific question as its own feature:

> **How often does the pole sitter actually win?**

- Across 114 races (2022 to Qatar 2026), the pole sitter won **58%** of the time
- At Yas Marina, the pole sitter won **4 out of 4** times (2022–2025)

## How it works

1. **Fetch:** race results via [FastF1](https://docs.fastf1.dev/)'s free Jolpica (Ergast) interface, cached per season
2. **Clean:** pit-lane starts moved to the back of the grid, finishes vs DNFs flagged
3. **Features:** each one uses only races *before* the one being predicted (no data leakage)
   - `driver_form_pts` / `driver_form_pos`: average over the last 5 races
   - `driver_dnf_rate`: reliability over the last 10 races
   - `season_pts_before`: championship points so far
   - `team_form_pts`: team points per race over the last 5
   - `track_avg_pos`: driver's past results at this circuit
4. **Special feature, the pole effect:**
   - `pole_rate_track`: pole win rate at this circuit, blended with the overall rate so a few races don't overreact
   - `pole_edge`: that rate, given only to the driver on pole
5. **Model:** `StandardScaler` + `LogisticRegression` (scikit-learn)
6. **Two modes:** before qualifying (form only) and after qualifying (adds grid + pole). The script switches automatically once qualifying results are published.

## Results

Trained on 2022–2025 and tested on the 22 races of 2026 the model had never seen:

| Model | Winners picked | Accuracy |
|---|---|---|
| Before qualifying | 7 / 22 | 32% |
| After qualifying | 15 / 22 | 68% |
| Baseline: always pick pole | 15 / 22 | 68% |

Random guessing among 22 drivers would be about 5%.

![Feature importance](outputs/feature_importance.png)

**What I learned**
- Grid position is by far the strongest predictor
- The after-qualifying model ties the "just pick pole" baseline, so most of its power comes from the grid. The real value is the pre-qualifying model and the win chances for every driver
- `driver_form_pos` shows a positive weight even though a higher number means worse results. It overlaps heavily with `driver_form_pts` (collinearity), so the model splits credit between them oddly

## Prediction: Abu Dhabi GP 2026

**Before qualifying:** 🥇 VER (Red Bull) 32% · 🥈 ANT (Mercedes) 29% · 🥉 NOR (McLaren) 13%

**After qualifying:** _to be updated on Saturday, Dec 5_

**Actual result:** _Sunday, Dec 6_

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python f1_predictor.py
```

Options: `--refresh` re-downloads all data, `--no-show` saves charts without opening windows.

The step-by-step scripts (`fetch_data.py`, `clean_data.py`, `build_feature.py`, `add_pole_feature.py`, `train_model.py`, `predict.py`) show how the project was built one piece at a time.

## Security 🔒

- `pip-audit -r requirements.txt`: no known vulnerabilities
- `bandit -r . -x ./.venv`: no issues
- No credentials in code. FastF1's full timing data now needs an F1TV login, so this project uses the free results API instead of storing a password

## Tech

Python · FastF1 · pandas · scikit-learn · matplotlib · pip-audit · bandit
