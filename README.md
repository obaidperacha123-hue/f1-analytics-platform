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
- [ ] Tyre degradation page (with fuel correction)
- [ ] Podium predictor
- [ ] Demo video and write-up

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/ingest.py 2024 --round 1   # one race, quick test
python src/ingest.py 2024             # full season (about 3-4 minutes)
python src/ingest.py 2023 2024        # several seasons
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
