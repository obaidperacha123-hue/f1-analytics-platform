"""Load the F1 data into a SQLite database (data/f1.db) so it can be queried with SQL.

    python src/to_sql.py

Tables:
    races          one row per race (year, round, circuit, date)
    drivers        driver and team per race
    results        final classification per driver per race
    laps           processed laps (tyre, clean-lap flag, gap to best lap)
    stints         driver tyre stints with average lap time and trend
    pit_stops      pit stops with pit lane time
    quali          qualifying classification (starting grid proxy)
Indexes are created on the join keys.
"""
import sqlite3
from pathlib import Path

import pandas as pd

RAW = Path("data/raw")
PROC = Path("data/processed")
DB = Path("data/f1.db")


def read_dir(path: Path) -> pd.DataFrame:
    files = sorted(path.rglob("*.parquet"))
    if not files:
        return pd.DataFrame()
    frames = []
    for f in files:
        df = pd.read_parquet(f)
        # year can come from the folder name (year=YYYY) in Spark-written output
        if "year" not in df.columns:
            part = next((p for p in f.parts if p.startswith("year=")), None)
            if part:
                df["year"] = int(part.split("=")[1])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    if DB.exists():
        DB.unlink()
    con = sqlite3.connect(DB)

    sessions = read_dir(RAW / "sessions")
    races = sessions[["session_key", "year", "round", "circuit_short_name", "country_name", "date_start"]]
    races = races.rename(columns={"date_start": "race_date"})
    drivers = read_dir(RAW / "drivers")[["session_key", "driver_number", "name_acronym", "full_name", "team_name"]]
    results = read_dir(RAW / "results")
    results = results[[c for c in ["session_key", "driver_number", "position", "points", "dnf", "dns", "dsq"] if c in results.columns]]
    pits = read_dir(RAW / "pit")
    pits = pits[[c for c in ["session_key", "driver_number", "lap_number", "pit_duration"] if c in pits.columns]]
    quali = read_dir(RAW / "quali")
    quali = quali.rename(columns={"race_session_key": "session_key", "position": "grid"})[["session_key", "driver_number", "grid"]]

    laps = read_dir(PROC / "laps_enriched")
    laps = laps[[
        "session_key", "driver_number", "lap_number", "lap_duration", "duration_sector_1",
        "duration_sector_2", "duration_sector_3", "stint_number", "compound", "tyre_age",
        "is_pit_out_lap", "is_pit_in_lap", "is_clean_lap", "delta_to_best",
    ]]
    stints = read_dir(PROC / "stint_summary")
    stints = stints[[
        "session_key", "driver_number", "stint_number", "compound", "clean_laps", "start_tyre_age",
        "end_tyre_age", "avg_lap_time", "best_lap_time", "lap_time_trend_per_lap",
    ]]

    tables = {"races": races, "drivers": drivers, "results": results, "laps": laps,
              "stints": stints, "pit_stops": pits, "quali": quali}
    for name, df in tables.items():
        for c in df.columns:  # booleans -> 0/1 so SQL can filter them naturally
            if str(df[c].dtype) in ("boolean", "bool"):
                df[c] = df[c].astype("Int64")
        df.to_sql(name, con, index=False)
        print(f"  {name:10s} {len(df):7d} rows")

    for stmt in [
        "CREATE UNIQUE INDEX idx_races_key ON races(session_key)",
        "CREATE INDEX idx_drivers ON drivers(session_key, driver_number)",
        "CREATE INDEX idx_results ON results(session_key, driver_number)",
        "CREATE INDEX idx_laps ON laps(session_key, driver_number, lap_number)",
        "CREATE INDEX idx_stints ON stints(session_key, driver_number)",
        "CREATE INDEX idx_pit ON pit_stops(session_key, driver_number)",
    ]:
        con.execute(stmt)
    con.commit()
    con.close()
    print(f"Database written to {DB} ({DB.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
