# F1 Analytics Platform

An end-to-end Big Data project on Formula 1: ingest race data from a public API,
process it at scale with PySpark, explore it in a dashboard, and predict race outcomes.

> Work in progress. Status below is updated as the project grows.

## Architecture

```
OpenF1 REST API  ->  Ingestion (Python)  ->  data/raw (Parquet, partitioned by year)
        ->  PySpark transforms  ->  data/processed (Parquet)
        ->  Streamlit dashboard  +  ML prediction module (XGBoost, MLflow)
```

## Status

- [x] Project setup
- [x] Ingestion from OpenF1 to Parquet (laps, tyre stints, pit stops, drivers, results)
- [x] PySpark cleaning and transformation (enriched laps, stint summary)
- [x] Streamlit dashboard (pace comparison, tyre strategy, pit stops)
- [x] SQL layer (SQLite database + 8 analytical queries)
- [ ] Tyre degradation page (with fuel correction)
- [x] Podium predictor (XGBoost, MLflow, time-based backtests 2024 to 2026)
- [ ] Demo video and write-up

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/ingest.py 2024 --round 1   # one race, quick test
python src/ingest.py 2024             # full season (about 3-4 minutes)
python src/ingest.py 2023 2024 2025 2026   # several seasons (about 20 minutes)
```

Then clean and enrich the data with PySpark (needs Java 17 or newer installed):

```bash
python src/transform.py               # about 20 seconds for a season
```

On Windows, Spark's own file reading and writing needs `winutils.exe` and `hadoop.dll`.
If `HADOOP_HOME` is not set, the script automatically lets pandas read and write the Parquet
files while Spark does all the transformations. On Linux, macOS, Docker, or Windows with
`HADOOP_HOME` set, Spark reads and writes the files itself. Force either mode with
`F1_PANDAS_IO=1` or `F1_PANDAS_IO=0`. Both produce identical results.

The free API occasionally returns temporary errors. Files that already exist are
skipped, so if the script reports failures, run the same command again to fill the gaps.

## Dashboard

```bash
streamlit run src/dashboard.py
```

It opens in your browser at http://localhost:8501 and reads the Parquet files produced by
`ingest.py` and `transform.py`.

**Pace comparison**: pick a race and two drivers. Lap-by-lap clean pace, average and best lap,
and sector averages.

![Pace comparison](docs/dashboard-pace.png)

**Tyre strategy**: every driver's stints for a race, ordered by finishing position.

![Tyre strategy](docs/dashboard-strategy.png)

**Pit stops**: median pit lane time per team over the season (stops over 60 seconds, caused by
red flags, are excluded), plus the fastest stops.

![Pit stops](docs/dashboard-pits.png)

## Podium predictor

Predicts the probability that each driver finishes in the top three.

```bash
python src/ingest.py 2023 2024 2025 2026   # also downloads qualifying results (starting grid proxy)
python src/features.py                     # one row per driver per race, no future information
python src/train.py                        # trains, evaluates, logs to MLflow, saves models
python src/predict.py --year 2027 --round 1
```

**Features** (all computed from earlier races only): driver form (points, podium rate, finishing
position, DNF rate over the last 5 races), team form, driver history at the circuit, championship
standing before the race, and (for the second model) qualifying position.

**Two models.** *With grid* is used once qualifying is done. *Form only* is used before qualifying
and is clearly labelled as less accurate.

**Evaluation** is time-based: each season is predicted by a model trained only on earlier seasons.
Score = how many of the real podium finishers appear in the model's top three picks (3 is perfect).

| Test season | Races | Baseline: top 3 on grid | Model with grid | Model, form only |
|-------------|-------|-------------------------|-----------------|------------------|
| 2024        | 24    | 1.96                    | 2.00            | 1.58             |
| 2025        | 24    | 2.29                    | 2.42            | 2.13             |
| 2026        | 23    | 1.83                    | 1.87            | 1.52             |

**Honest reading:** the model beats the simple baseline ("the top three on the grid finish on the
podium") by a small margin in each season, and ranks drivers better overall (AUC 0.92 to 0.96). It
does not predict races reliably. Grid position explains most of a podium, and F1 has real randomness
(safety cars, rain, first-lap incidents). With 23 to 24 races per season, differences this small are
within noise. Predictions before qualifying are weaker than the baseline, and early-season
predictions are weaker still when the teams' pecking order changes between seasons.

MLflow experiment tracking: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

![Podium model](docs/dashboard-model.png)

## SQL layer

The same data can be queried with SQL. `to_sql.py` loads everything into a SQLite database
(`data/f1.db`, about 10 MB, 7 tables with indexes), and `sql/queries.sql` holds 8 analytical queries:
joins across tables, CTEs and window functions (running championship points, conversion rates,
pit-lane times by team, and more).

```bash
python src/to_sql.py          # build data/f1.db
python src/run_queries.py     # run all queries   (python src/run_queries.py 3 for one)
```

Example: pole-to-win conversion per season

```sql
SELECT r.year, COUNT(*) AS races_with_pole,
       SUM(CASE WHEN res.position = 1 THEN 1 ELSE 0 END) AS pole_sitter_won
FROM quali q
JOIN races r     ON r.session_key = q.session_key
JOIN results res ON res.session_key = q.session_key AND res.driver_number = q.driver_number
WHERE q.grid = 1
GROUP BY r.year;
```

Note: points in this database come from race results only, so sprint points are not included and
totals are lower than the official standings.

## Raw data layout

```
data/raw/<table>/year=<YYYY>/session_<key>.parquet
```

| Table      | Contents                                          | 2024 rows |
|------------|---------------------------------------------------|-----------|
| `sessions` | one row per race (circuit, country, date)         | 24        |
| `laps`     | every lap: lap time, three sector times, speeds   | 26,629    |
| `stints`   | tyre stints: compound and tyre age                | 1,309     |
| `pit`      | pit stops: lane and stop duration                 | 825       |
| `drivers`  | driver and team per race                          | 479       |
| `results`  | final classification, points, gap to leader       | 479       |

Every race file has the same fixed schema, so a whole season loads as one table:

```python
import pandas as pd
laps = pd.read_parquet("data/raw/laps/year=2024")
```

## Processed data (PySpark output)

| Dataset          | One row per        | Added value                                                        |
|------------------|--------------------|--------------------------------------------------------------------|
| `laps_enriched`  | lap                | driver and team, tyre compound and age, pit in/out flags, clean-lap flag, gap to the race's best lap |
| `stint_summary`  | driver tyre stint  | clean laps, average and best lap time, lap-time trend per lap of tyre age |

A lap counts as *clean* when it is not lap 1, not a pit in/out lap, and within 107% of the
race's median lap time. This removes safety-car laps and incidents. In 2024, 87% of laps are clean.

Note: `lap_time_trend_per_lap` is the slope of lap time against tyre age. Cars get lighter as fuel
burns, which makes laps faster over a stint, so this understates real tyre wear until fuel
correction is added.

## Data source

[OpenF1](https://openf1.org) provides free historical Formula 1 data from 2023 onwards.
