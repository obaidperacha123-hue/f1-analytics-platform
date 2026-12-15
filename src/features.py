"""Build the driver-per-race feature table for the podium predictor.

One row per driver per race. Every feature uses ONLY information available before
that race (earlier races, plus qualifying for the "with grid" model), so the model
never sees the future.

    python src/features.py      ->  data/processed/model_table.parquet
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed/model_table.parquet")
FORM_WINDOW = 5          # races used for "recent form"
CIRCUIT_MIN_HISTORY = 1  # circuit history needs at least this many past visits


def read(table: str) -> pd.DataFrame:
    files = sorted((RAW / table).rglob("*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True) if files else pd.DataFrame()


def build(extra: pd.DataFrame = None, exclude_session: int = None) -> pd.DataFrame:
    """extra: placeholder rows for an upcoming race (no result yet), same columns as the table.
    exclude_session: drop this race's real results (to predict a race that already happened)."""
    sessions = read("sessions")[["session_key", "year", "round", "circuit_short_name", "date_start"]]
    results = read("results")
    drivers = read("drivers")[["session_key", "driver_number", "name_acronym", "team_name"]]
    quali = read("quali")

    df = results[["session_key", "driver_number", "position", "dnf", "dns", "dsq", "points"]].merge(
        drivers, on=["session_key", "driver_number"], how="left"
    ).merge(sessions, on="session_key", how="left")
    df["date_start"] = pd.to_datetime(df["date_start"], utc=True)
    df = df.sort_values(["date_start", "session_key", "position"]).reset_index(drop=True)

    if exclude_session is not None:
        df = df[df.session_key != exclude_session]
    if not quali.empty:
        q = quali.rename(columns={"position": "grid", "race_session_key": "session_key"})[
            ["session_key", "driver_number", "grid"]
        ]
        df = df.merge(q, on=["session_key", "driver_number"], how="left")
    else:
        df["grid"] = np.nan

    if extra is not None and len(extra):
        extra = extra.copy()
        extra["date_start"] = pd.to_datetime(extra["date_start"], utc=True)
        df = pd.concat([df, extra], ignore_index=True)

    df["position"] = pd.to_numeric(df["position"], errors="coerce")
    for c in ("dnf", "dns", "dsq"):
        df[c] = df[c].astype("boolean").fillna(False).astype(bool)
    df["finish"] = df["position"].where(~(df["dnf"] | df["dns"] | df["dsq"]))
    df["podium"] = (df["position"].fillna(99) <= 3).astype(int)
    df["win"] = (df["position"].fillna(99) == 1).astype(int)
    df["points"] = pd.to_numeric(df["points"], errors="coerce").fillna(0.0)
    df["dnf_flag"] = df["dnf"].astype(int)
    df["is_first_race_row"] = 1

    # ---- driver form: rolling stats over the driver's previous N races (shift(1) = exclude current)
    df = df.sort_values(["name_acronym", "date_start"])
    g = df.groupby("name_acronym", group_keys=False)
    df["drv_form_points"] = g["points"].transform(lambda s: s.shift(1).rolling(FORM_WINDOW, min_periods=1).mean())
    df["drv_form_podium"] = g["podium"].transform(lambda s: s.shift(1).rolling(FORM_WINDOW, min_periods=1).mean())
    df["drv_form_finish"] = g["finish"].transform(lambda s: s.shift(1).rolling(FORM_WINDOW, min_periods=1).mean())
    df["drv_form_dnf"] = g["dnf_flag"].transform(lambda s: s.shift(1).rolling(FORM_WINDOW, min_periods=1).mean())
    df["drv_career_races"] = g.cumcount()

    # ---- team form: mean points per car in the team's previous N race weekends
    team_race = (
        df.groupby(["team_name", "date_start", "session_key"], as_index=False)
        .agg(team_pts=("points", "mean"), team_podium=("podium", "mean"))
        .sort_values(["team_name", "date_start"])
    )
    tg = team_race.groupby("team_name", group_keys=False)
    team_race["team_form_points"] = tg["team_pts"].transform(lambda s: s.shift(1).rolling(FORM_WINDOW, min_periods=1).mean())
    team_race["team_form_podium"] = tg["team_podium"].transform(lambda s: s.shift(1).rolling(FORM_WINDOW, min_periods=1).mean())
    df = df.merge(
        team_race[["team_name", "session_key", "team_form_points", "team_form_podium"]],
        on=["team_name", "session_key"], how="left",
    )

    # ---- circuit history: driver's average finish at this circuit in earlier seasons
    df = df.sort_values(["name_acronym", "circuit_short_name", "date_start"])
    cg = df.groupby(["name_acronym", "circuit_short_name"], group_keys=False)
    df["circuit_hist_finish"] = cg["finish"].transform(lambda s: s.shift(1).expanding().mean())
    df["circuit_hist_podium"] = cg["podium"].transform(lambda s: s.shift(1).expanding().mean())

    # ---- championship standing before this race (cumulative points this season)
    df = df.sort_values(["year", "date_start", "session_key"])
    df["season_points_before"] = df.groupby(["year", "name_acronym"])["points"].transform(lambda s: s.cumsum() - s)
    df["season_rank_before"] = df.groupby("session_key")["season_points_before"].rank(ascending=False, method="min")

    df = df.sort_values(["date_start", "session_key", "position"]).reset_index(drop=True)
    return df


FORM_FEATURES = [
    "drv_form_points", "drv_form_podium", "drv_form_finish", "drv_form_dnf", "drv_career_races",
    "team_form_points", "team_form_podium",
    "circuit_hist_finish", "circuit_hist_podium",
    "season_points_before", "season_rank_before",
]
GRID_FEATURES = FORM_FEATURES + ["grid"]


if __name__ == "__main__":
    t = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.drop(columns=["is_first_race_row"]).to_parquet(OUT, index=False)
    print(f"model table: {len(t)} rows, {t.session_key.nunique()} races, seasons {sorted(t.year.unique())}")
    print("grid available for", t.grid.notna().mean().round(3) * 100, "% of rows")
