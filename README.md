# Edmonton Weather Forecaster

![tests](https://github.com/mehtar25/edmonton-weather-forecaster/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)

Predicting **tomorrow's high temperature in Edmonton** from 16 years of real daily weather, and finding out what actually makes a forecast better.

**Headline result:** on 2024–2026 data the models never saw, the final model forecasts tomorrow's high with an average error of **2.31 °C**. That is **27% better** than the "tomorrow will be like today" baseline, and 55% of forecasts land within 2 °C. The biggest gain came from looking **upwind**: adding yesterday's weather from Jasper, Grande Prairie and Calgary cut the error from 2.77 °C to 2.31 °C, more than any change of model did.

![Upwind effect](docs/figures/upwind_effect.png)

## The data

* **6,178 days** of daily weather for Edmonton, Jan 2010 to Nov 2026, from the [Open-Meteo](https://open-meteo.com) historical archive (ERA5 reanalysis), no API key needed
* 9 variables per day: high, low and mean temperature, precipitation, snowfall, peak wind, sea-level pressure, humidity, cloud cover
* The same period for three **upwind** locations: Jasper and Grande Prairie (west and northwest, where most weather systems come from) and Calgary (south)
* Validated on load: no gaps, no duplicates, no day with a low above its high

![Edmonton climate](docs/figures/climate_overview.png)

Edmonton's range is huge: record highs near 36 °C and lows near −41 °C in this data. That swing is why winter forecasts are hardest (see below).

## Approach

**1. Features, with no peeking at the future.** Each row describes day *t* using only what is known by the end of day *t*: today's weather, lags (1, 2, 3 and 7 days), 7- and 30-day rolling averages, pressure tendency, and the season encoded as a point on a circle (so 31 December sits next to 1 January). The target is the high on day *t + 1*. A test scrambles every value after day *t* and checks that no feature for day *t* changes. I confirmed the test fails if a leaky feature is planted.

**2. Baselines first.** A model only matters if it beats the obvious guesses:
* **Persistence**: tomorrow's high = today's high
* **Climatology**: tomorrow's high = the 2010–2023 average for that date

**3. Models.** Ridge regression, random forest and histogram gradient boosting (scikit-learn).

**4. Honest evaluation for time series.** A random train/test split would let a model learn from the days around the ones it is tested on. Instead:
* **Model selection** uses expanding-window cross-validation on 2010–2023: train on all earlier years, score on the next year, for 2019 through 2023
* The chosen model is refit on 2010–2023 and scored **once** on Jan 2024 to Nov 2026 (1,064 days)

## Results

Test set: 2024-01-01 to 2026-11-29, next-day maximum temperature.

| Model | MAE (°C) | RMSE (°C) | R² | Within ±2 °C | vs persistence |
|---|---|---|---|---|---|
| **Ridge regression** (chosen by CV) | **2.31** | **3.05** | **0.946** | **55.4%** | **−26.7% error** |
| Gradient boosting | 2.39 | 3.17 | 0.941 | 53.1% | −24.1% |
| Random forest | 2.43 | 3.24 | 0.939 | 53.3% | −22.9% |
| Persistence (baseline) | 3.15 | 4.21 | 0.897 | 43.3% | — |
| Climatology (baseline) | 4.94 | 6.30 | 0.768 | 27.6% | +56.6% |

![Model comparison](docs/figures/model_comparison.png)

![Forecast vs actual](docs/figures/forecast_vs_actual.png)

### What I learned

* **Better features beat bigger models.** With Edmonton's data alone, random forest was best (2.77 °C). Adding upwind cities helped every model, and the simple **ridge regression** became the most accurate. Once the inputs carry the signal, the relationship is mostly linear.
* **Pressure upwind is the strongest signal.** Permutation importance ranks Grande Prairie's pressure and Jasper's 24-hour pressure change at the top. A falling barometer to the northwest is an early sign of a system heading for Edmonton.
* **Winter is hardest.** Error rises from about 1.7 °C in August to 3.0 °C in December, when Arctic air masses can move in or out and change the temperature sharply from one day to the next.
* **Climatology alone is poor** (4.94 °C): Edmonton's day-to-day weather wanders far from its seasonal average, so recent conditions matter more than the calendar.

![Error by month](docs/figures/error_by_month.png)

![Feature importance](docs/figures/feature_importance.png)

*Correlated features (such as pressure in nearby cities) share credit in permutation importance, so read the ranking as "this kind of information matters" rather than exact weights.*

## Quick start

```bash
git clone https://github.com/mehtar25/edmonton-weather-forecaster.git
cd edmonton-weather-forecaster
pip install -r requirements.txt

python -m forecaster train      # cross-validate, test, write results/ and charts (~1 min)
python -m forecaster predict    # forecast the day after the latest data
python -m forecaster update     # download new days from Open-Meteo, then train again
```

```
Test-set results (next-day maximum temperature)
                         MAE  RMSE    R2  within_2C  MAE_vs_persistence
Ridge regression       2.312 3.047 0.946      0.554               0.267
...
Chosen by cross-validation: Ridge regression
Upwind cities cut the best model's error from 2.77 °C (local data only) to 2.31 °C
```

Options: `train --local-only` uses Edmonton's data alone, `--fast` skips permutation importance, `--no-charts` skips the PNGs.

## Project structure

```
forecaster/
├── data.py       download from Open-Meteo, validate, append new days
├── features.py   leak-free feature engineering (lags, rolling stats, pressure, season, upwind)
├── models.py     persistence and climatology baselines, ridge, random forest, gradient boosting
├── evaluate.py   expanding-window CV, single held-out test, metrics, permutation importance
├── plots.py      the charts in this README
└── cli.py        update / train / predict
data/             bundled CSVs (Edmonton + 3 upwind locations, 2010-2026)
tests/            21 pytest tests on synthetic data, including the leakage check
```

## Tests

```bash
pytest
```

21 tests cover parsing the API response, data validation, the leakage check, the season encoding, both baselines, cross-validation and train/predict through the CLI. They run on synthetic weather, so they need no network. GitHub Actions runs them on Python 3.10 to 3.13 for every push.

## Limitations and next steps

* ERA5 reanalysis is a gridded model of past weather, not a single airport thermometer, so values can differ from Environment Canada station readings by a degree or two.
* Professional forecasts use numerical weather models with global data. This project shows how far careful feature engineering on public history can go, not a replacement for them.
* Next: forecast 2–3 days ahead, predict precipitation, add more upwind stations (Prince George, Fort St. John), and quantify uncertainty with quantile regression.

## Data credit

Weather data by [Open-Meteo.com](https://open-meteo.com), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), based on ERA5 reanalysis from the Copernicus Climate Change Service.

## License

Code: MIT
