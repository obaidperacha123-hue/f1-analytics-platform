"""Ingest Formula 1 race data from the OpenF1 API and save it as Parquet.

Tables written (one file per race, partitioned by year):
    data/raw/sessions/year=2024/session_<key>.parquet
    data/raw/laps/year=2024/session_<key>.parquet
    data/raw/stints/...      tyre stints (compound, tyre age)
    data/raw/pit/...         pit stops
    data/raw/drivers/...     driver and team info
    data/raw/results/...     final classification

Usage:
    python src/ingest.py 2024              # whole season
    python src/ingest.py 2024 --round 1    # one race (quick test)
    python src/ingest.py 2023 2024         # several seasons
    python src/ingest.py 2024 --force      # re-download files that already exist

The API sometimes fails temporarily. Files that already exist are skipped,
so if anything fails just run the same command again to fill the gaps.
"""
import argparse
import sys
import time
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests

BASE_URL = "https://api.openf1.org/v1"
RAW_DIR = Path("data/raw")
PAUSE_SECONDS = 0.7  # be polite to the free API
MAX_RETRIES = 8

# endpoint name -> table name on disk
ENDPOINTS = {
    "laps": "laps",
    "stints": "stints",
    "pit": "pit",
    "drivers": "drivers",
    "session_result": "results",
}

# Columns we never want (lists / images)
DROP_COLUMNS = ["segments_sector_1", "segments_sector_2", "segments_sector_3", "headshot_url"]

# Fixed column types, so every race file has the same schema. Without this a
# column that is empty in one race gets a different Parquet type than in others,
# and reading the whole season as one table (pandas or Spark) fails.
FLOAT_COLS = [
    "duration_sector_1", "duration_sector_2", "duration_sector_3", "lap_duration",
    "i1_speed", "i2_speed", "st_speed",
    "lane_duration", "stop_duration", "pit_duration",
    "points", "duration",
]
INT_COLS = [
    "race_session_key",
    "meeting_key", "session_key", "driver_number", "lap_number", "lap_start",
    "lap_end", "tyre_age_at_start", "stint_number", "position", "number_of_laps",
    "year", "round",
]
BOOL_COLS = ["is_pit_out_lap", "dnf", "dns", "dsq"]

http = requests.Session()
failures: List[str] = []


def get_json(endpoint: str, params: dict) -> list:
    """GET with retries and backoff. A 404 from OpenF1 just means 'no rows'."""
    last_error = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = http.get(f"{BASE_URL}/{endpoint}", params=params, timeout=90)
        except requests.RequestException as e:
            last_error = str(e)
            time.sleep(min(2 ** attempt, 30))
            continue
        if resp.status_code == 404:
            return []
        if resp.status_code in (429, 500, 502, 503, 504):
            last_error = f"HTTP {resp.status_code}"
            time.sleep(min(2 ** attempt, 30))
            continue
        resp.raise_for_status()
        time.sleep(PAUSE_SECONDS)
        data = resp.json()
        return data if isinstance(data, list) else []
    raise RuntimeError(f"{endpoint} {params}: gave up after {MAX_RETRIES} attempts ({last_error})")


def normalize_types(df: pd.DataFrame) -> pd.DataFrame:
    """Give every column a fixed type so all race files share one schema."""
    df = df.drop(columns=[c for c in DROP_COLUMNS if c in df.columns]).copy()
    for col in df.columns:
        if col in FLOAT_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        elif col in INT_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
        elif col in BOOL_COLS:
            df[col] = df[col].astype("boolean")
        else:
            # text columns (names, dates, compound, gap_to_leader like '+1 LAP', ...)
            df[col] = df[col].map(lambda v: None if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)).astype("string")
    return df


def save(df: pd.DataFrame, table: str, year: int, session_key: int, force: bool) -> int:
    """Write one race file. Returns row count, or -1 if the file already existed."""
    out_dir = RAW_DIR / table / f"year={year}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"session_{session_key}.parquet"
    if path.exists() and not force:
        return -1
    normalize_types(df).to_parquet(path, index=False)
    return len(df)


def file_exists(table: str, year: int, session_key: int) -> bool:
    return (RAW_DIR / table / f"year={year}" / f"session_{session_key}.parquet").exists()


def ingest_year(year: int, only_round: Optional[int], force: bool) -> None:
    races = get_json("sessions", {"year": year, "session_name": "Race"})
    races.sort(key=lambda r: r["date_start"])
    print(f"{year}: found {len(races)} races")

    for round_no, race in enumerate(races, start=1):
        if only_round is not None and round_no != only_round:
            continue
        key = race["session_key"]
        label = f"round {round_no:02d} {race.get('circuit_short_name', '')}"
        counts = {}

        meta = pd.DataFrame([{**race, "year": year, "round": round_no}])
        counts["sessions"] = save(meta, "sessions", year, key, force)

        for endpoint, table in ENDPOINTS.items():
            if file_exists(table, year, key) and not force:
                counts[table] = -1
                continue
            try:
                rows = get_json(endpoint, {"session_key": key})
            except Exception as e:
                failures.append(f"{year} {label} {endpoint}")
                counts[table] = "FAILED"
                print(f"  {label}: {endpoint} FAILED ({e})")
                continue
            if not rows:
                counts[table] = 0
                continue
            df = pd.DataFrame(rows)
            df["year"], df["round"] = year, round_no
            counts[table] = save(df, table, year, key, force)

        summary = ", ".join(
            f"{t}={'skip' if n == -1 else n}" for t, n in counts.items()
        )
        print(f"  {label}: {summary}")


def ingest_qualifying(year: int, force: bool) -> None:
    """Qualifying classification per race weekend (our proxy for the starting grid).
    Saved as data/raw/quali/year=YYYY/session_<race session key>.parquet so it joins to
    the race by session_key. Grid penalties are not reflected."""
    races = get_json("sessions", {"year": year, "session_name": "Race"})
    races.sort(key=lambda r: r["date_start"])
    quali = {q["meeting_key"]: q for q in get_json("sessions", {"year": year, "session_name": "Qualifying"})}
    for round_no, race in enumerate(races, start=1):
        key = race["session_key"]
        if file_exists("quali", year, key) and not force:
            continue
        q = quali.get(race["meeting_key"])
        if q is None:
            continue
        try:
            rows = get_json("session_result", {"session_key": q["session_key"]})
        except Exception as e:
            failures.append(f"{year} round {round_no} quali")
            print(f"  round {round_no:02d}: quali FAILED ({e})")
            continue
        if not rows:
            continue
        df = pd.DataFrame(rows)
        # Q1/Q2/Q3 time columns can be lists; keep only what we need
        df = df[[c for c in ["position", "driver_number", "dnf", "dns", "dsq"] if c in df.columns]].copy()
        df["race_session_key"], df["year"], df["round"] = key, year, round_no
        save(df, "quali", year, key, force)
    print(f"{year}: qualifying done")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest F1 data from OpenF1")
    parser.add_argument("years", nargs="*", type=int, default=[2024])
    parser.add_argument("--round", type=int, default=None, help="only this round number")
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()

    for year in args.years:
        ingest_year(year, args.round, args.force)
        if args.round is None:
            ingest_qualifying(year, args.force)

    if failures:
        print(f"\n{len(failures)} request(s) failed. Run the same command again to fill the gaps:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("\nDone, no failures.")


if __name__ == "__main__":
    main()
