# 🏁 F1 Race Winner Predictor

Predicts the winner of any F1 race with machine learning, using every race result since 2022. First target: the 2026 Abu Dhabi Grand Prix at Yas Marina.

![Prediction](outputs/2026_yas_marina_prediction_pre.png)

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
7. **PDF report:** every run also saves a short 2-page PDF to `outputs/` (who wins, the podium, everyone's win chance, and how it was worked out)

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

## Things I tested that didn't help

Each idea got its own step script and was compared with the original model on the 2026 season. None of them beat it, so `f1_predictor.py` stays simple.

| Step script | Idea | Result |
|---|---|---|
| `add_weather_grid.py` | Race-day rain, wet-weather skill, grid penalties | Tie before quali, worse after |
| `add_race_pace.py` | Fastest-lap pace for drivers and teams | Tie |
| `add_pit_stops.py` | Pit crew speed and botched stops | Tie before quali, worse after |

Qualifying already captures most of what these add.

## Prediction: Abu Dhabi GP 2026

**Before qualifying:** 🥇 VER (Red Bull) 32% · 🥈 ANT (Mercedes) 29% · 🥉 NOR (McLaren) 13%

**After qualifying:** 🥇 HAD (Red Bull) 33% · 🥈 ANT (Mercedes) 26% · 🥉 VER (Red Bull) 21%

**Actual result:** 🏁 **Max Verstappen (Red Bull) won**, passing Piastri on the second-to-last lap. Piastri was 2nd and Antonelli 3rd. The before-qualifying pick was right. After qualifying, the model went with pole sitter Hadjar, who didn't win, and had Verstappen 3rd at 21%.

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python f1_predictor.py                           # next race on the calendar
python f1_predictor.py --season 2027 --round 1   # any specific race
```

Output: the prediction in the terminal, charts in `outputs/`, and a PDF report like `outputs/2026_yas_marina_report.pdf`.

Options: `--refresh` re-downloads all data, `--no-show` saves charts without opening windows.

It works out the next race by itself, re-downloads the latest results each run, and only learns from races *before* the target, so you can also test it on past races fairly.

## Project files

**`f1_predictor.py` is the only file you need.** It runs the whole thing for any race, past or future: download, clean, features, model, prediction, charts and the PDF report.

Everything else is how I learned and built it, one piece at a time, to practise and keep the model clean:

| Files | What they were for |
|---|---|
| `test_fastf1.py`, `fetch_data.py`, `check_data.py`, `clean_data.py` | Getting and cleaning the data |
| `build_feature.py`, `add_pole_feature.py` | Building the features and the pole effect |
| `train_model.py`, `predict.py` | First model and prediction (Abu Dhabi 2026 only) |
| `add_weather_grid.py`, `add_race_pace.py`, `add_pit_stops.py` | Testing extra ideas before adding them (none made the cut) |
| `make_report.py` | Building the PDF report before it went into `f1_predictor.py` |

## Security 🔒

- `pip-audit -r requirements.txt`: no known vulnerabilities
- `bandit -r . -x ./.venv`: no issues
- No credentials in code. FastF1's full timing data now needs an F1TV login, so this project uses the free results API instead of storing a password

## Tech

Python · FastF1 · pandas · scikit-learn · matplotlib · pip-audit · bandit
