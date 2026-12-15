"""Predict podium probabilities for a race.

    python src/predict.py                       # next race that has not happened yet
    python src/predict.py --year 2027 --round 1
    python src/predict.py --year 2026 --round 24   # race that already happened: honest
                                                   # backtest (its result is hidden from the model)

Before using it for a new race, refresh the data so recent form is up to date:
    python src/ingest.py 2027
    python src/features.py   (train.py also rebuilds it)

If qualifying is done, the "with grid" model is used (more accurate); otherwise the
"form only" model is used and clearly labelled.
"""
import argparse
import datetime as dt
from pathlib import Path

import pandas as pd
import xgboost as xgb

from features import FORM_FEATURES, GRID_FEATURES, build, read
from ingest import get_json

MODELS = Path("models")


def find_race(year, round_no):
    races = sorted(get_json("sessions", {"year": year, "session_name": "Race"}), key=lambda r: r["date_start"])
    if not races:
        raise SystemExit(f"OpenF1 has no race sessions for {year} yet.")
    if round_no is not None:
        if round_no < 1 or round_no > len(races):
            raise SystemExit(f"{year} has {len(races)} races in OpenF1.")
        if races[round_no - 1].get("is_cancelled"):
            raise SystemExit(f"{year} round {round_no} was cancelled.")
        return round_no, races[round_no - 1]
    now = dt.datetime.now(dt.timezone.utc)
    for i, r in enumerate(races, start=1):
        if r.get("is_cancelled"):
            continue
        if pd.to_datetime(r["date_start"], utc=True) > now:
            return i, r
    raise SystemExit(f"All {len(races)} races of {year} have already happened. Use --year to pick another season.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=dt.date.today().year)
    ap.add_argument("--round", type=int, default=None)
    ap.add_argument("--form-only", action="store_true", help="ignore qualifying even if available")
    args = ap.parse_args()

    round_no, race = find_race(args.year, args.round)
    key = race["session_key"]
    sessions = read("sessions")
    happened = key in set(read("results").session_key)

    # --- who is racing, for which team
    drivers = get_json("drivers", {"session_key": key})
    source = "OpenF1 entry list for this race"
    if not drivers:
        last = read("drivers")
        last = last[last.session_key == last.session_key.iloc[-1]]
        drivers = last.to_dict("records")
        source = "line-up of the most recent race in your data (entry list not published yet)"

    # --- qualifying result (starting grid proxy)
    quali_sessions = get_json("sessions", {"year": args.year, "session_name": "Qualifying", "meeting_key": race["meeting_key"]})
    grid = {}
    if quali_sessions:
        for r in get_json("session_result", {"session_key": quali_sessions[0]["session_key"]}):
            if r.get("position") is not None:
                grid[r["driver_number"]] = float(r["position"])
    use_grid = bool(grid) and not args.form_only

    rows = []
    for d in drivers:
        rows.append({
            "session_key": key, "driver_number": d["driver_number"], "name_acronym": d["name_acronym"],
            "team_name": d["team_name"], "year": args.year, "round": round_no,
            "circuit_short_name": race.get("circuit_short_name"), "date_start": race["date_start"],
            "position": float("nan"), "dnf": False, "dns": False, "dsq": False, "points": 0.0,
            "grid": grid.get(d["driver_number"], float("nan")),
        })
    extra = pd.DataFrame(rows)

    table = build(extra=extra, exclude_session=key if happened else None)
    race_rows = table[table.session_key == key].copy()

    name = "with_grid" if use_grid else "form"
    feats = GRID_FEATURES if use_grid else FORM_FEATURES
    # a race that already happened: use the model that never saw this season
    model_file = MODELS / (f"podium_{name}.json" if happened else f"podium_{name}_final.json")
    model = xgb.XGBClassifier(); model.load_model(model_file)
    race_rows["podium_probability"] = model.predict_proba(race_rows[feats])[:, 1]

    out = race_rows.sort_values("podium_probability", ascending=False)
    print(f"\n{args.year} round {round_no}: {race.get('circuit_short_name')}  ({race['date_start'][:10]})")
    print(f"Model: {'with qualifying grid' if use_grid else 'form only (no qualifying yet): less accurate'}")
    print(f"Drivers: {source}")
    if happened:
        print("This race has already happened: its result was hidden from the model (backtest).")
    cols = ["name_acronym", "team_name", "podium_probability"] + (["grid"] if use_grid else [])
    out["podium_probability"] = (out["podium_probability"].astype(float) * 100).round(1)
    print("\nPredicted top 3: " + ", ".join(out.name_acronym.head(3)))
    if happened:
        actual = read("results").query("session_key == @key").sort_values("position").head(3).driver_number.tolist()
        acr = {d["driver_number"]: d["name_acronym"] for d in drivers}
        print("Actual podium:   " + ", ".join(acr.get(n, str(n)) for n in actual))
    print("\n" + out[cols].head(10).rename(columns={"podium_probability": "podium_%"}).to_string(index=False))


if __name__ == "__main__":
    main()
