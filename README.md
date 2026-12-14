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
- [ ] PySpark cleaning and transformation
- [ ] Dashboard (driver comparisons, tyre degradation, pit stops)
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

The free API occasionally returns temporary errors. Files that already exist are
skipped, so if the script reports failures, run the same command again to fill the gaps.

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

## Data source

[OpenF1](https://openf1.org) provides free historical Formula 1 data from 2023 onwards.
