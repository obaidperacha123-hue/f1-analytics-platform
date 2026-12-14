# F1 Analytics Platform

An end-to-end Big Data project on Formula 1: ingest race data, process it at scale
with PySpark, explore it in a dashboard, and predict race outcomes.

> Work in progress. Status below is updated as the project grows.

## Planned architecture

```
FastF1 / OpenF1 / Jolpica  ->  Ingestion (Python)  ->  data/raw (Parquet)
        ->  PySpark transforms  ->  data/processed (Parquet)
        ->  Streamlit dashboard  +  ML prediction module (XGBoost, MLflow)
```

## Status

- [x] Project setup
- [x] Race ingestion (laps + results) to Parquet
- [ ] PySpark cleaning and transformation
- [ ] Dashboard (driver comparisons, tyre degradation, pit stops)
- [ ] Podium predictor
- [ ] Demo video and write-up

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/ingest.py 2024 1      # one race, quick test
python src/ingest.py 2024        # full season (takes several minutes the first time)
```

## Data sources

- [FastF1](https://github.com/theOehrly/Fast-F1): laps, tyres, results
- [OpenF1](https://openf1.org): live and historical data
- [Jolpica-F1](https://github.com/jolpica/jolpica-f1): historical results
