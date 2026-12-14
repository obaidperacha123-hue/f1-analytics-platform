"""Ingest F1 race data with FastF1 and save it as Parquet.

Usage:
    python src/ingest.py 2024          # whole season
    python src/ingest.py 2024 1        # one round only (good for a quick test)
"""
import sys
from pathlib import Path

import fastf1

RAW_DIR = Path("data/raw")
CACHE_DIR = Path("cache")

LAP_COLS = [
    "Driver", "Team", "LapNumber", "LapTime", "Sector1Time", "Sector2Time",
    "Sector3Time", "Stint", "Compound", "TyreLife", "Position",
    "TrackStatus", "IsAccurate",
]
RESULT_COLS = ["Abbreviation", "TeamName", "GridPosition", "Position", "Points", "Status"]


def ingest_race(year: int, round_no: int, event_name: str) -> None:
    session = fastf1.get_session(year, round_no, "R")
    session.load(telemetry=False, weather=False, messages=False)

    laps = session.laps.copy()
    for col in ["LapTime", "Sector1Time", "Sector2Time", "Sector3Time"]:
        laps[col] = laps[col].dt.total_seconds()
    laps = laps[LAP_COLS]
    laps["Year"], laps["Round"], laps["Event"] = year, round_no, event_name

    results = session.results[RESULT_COLS].copy()
    results["Year"], results["Round"], results["Event"] = year, round_no, event_name

    out = RAW_DIR / f"year={year}"
    out.mkdir(parents=True, exist_ok=True)
    laps.to_parquet(out / f"laps_round_{round_no:02d}.parquet", index=False)
    results.to_parquet(out / f"results_round_{round_no:02d}.parquet", index=False)
    print(f"  saved round {round_no}: {event_name} ({len(laps)} laps)")


def main(year: int, only_round: int | None = None) -> None:
    CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))

    schedule = fastf1.get_event_schedule(year, include_testing=False)
    if only_round is not None:
        schedule = schedule[schedule["RoundNumber"] == only_round]
    print(f"Ingesting {len(schedule)} race(s) for {year}")

    for _, event in schedule.iterrows():
        try:
            ingest_race(year, int(event["RoundNumber"]), event["EventName"])
        except Exception as e:
            print(f"  FAILED round {event['RoundNumber']}: {e}")


if __name__ == "__main__":
    year = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    rnd = int(sys.argv[2]) if len(sys.argv) > 2 else None
    main(year, rnd)
