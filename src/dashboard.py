"""F1 Analytics dashboard (Streamlit).

Run from the project folder after ingest.py and transform.py:
    streamlit run src/dashboard.py
"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

RAW = Path("data/raw")
PROC = Path("data/processed")

COMPOUND_COLORS = {
    "SOFT": "#e8002d",
    "MEDIUM": "#ffd12e",
    "HARD": "#bfbfbf",
    "INTERMEDIATE": "#39b54a",
    "WET": "#1e6fd9",
    "UNKNOWN": "#777777",
}
FALLBACK_COLORS = ["#1f77b4", "#ff7f0e"]
MAX_NORMAL_PIT_SECONDS = 60  # longer stops are red flags / repairs, not normal pit stops

st.set_page_config(page_title="F1 Analytics", page_icon="🏎️", layout="wide")


# ---------------------------------------------------------------- data loading
@st.cache_data(show_spinner=False)
def load_raw(table: str) -> pd.DataFrame:
    files = sorted((RAW / table).rglob("*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


@st.cache_data(show_spinner=False)
def load_processed(name: str) -> pd.DataFrame:
    path = PROC / name
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path)
    if "year" in df.columns:
        df["year"] = df["year"].astype(int)
    return df


def team_color(drivers: pd.DataFrame, acronym: str) -> str:
    row = drivers[drivers.name_acronym == acronym]
    if row.empty or pd.isna(row.iloc[0].get("team_colour")):
        return "#888888"
    return "#" + str(row.iloc[0]["team_colour"]).lstrip("#")


laps = load_processed("laps_enriched")
stint_summary = load_processed("stint_summary")
sessions = load_raw("sessions")
drivers = load_raw("drivers")
results = load_raw("results")
stints = load_raw("stints")
pits = load_raw("pit")

if laps.empty or sessions.empty:
    st.title("🏎️ F1 Analytics")
    st.error(
        "No data found. From the project folder run:\n\n"
        "`python src/ingest.py 2024` and then `python src/transform.py`"
    )
    st.stop()

# ---------------------------------------------------------------- sidebar
st.sidebar.title("🏎️ F1 Analytics")
years = sorted(sessions.year.unique())
year = st.sidebar.selectbox("Season", years, index=len(years) - 1)

season_sessions = sessions[sessions.year == year].sort_values("round")
race_labels = {
    int(r["round"]): f"Round {int(r['round']):02d} · {r['circuit_short_name']}"
    for _, r in season_sessions.iterrows()
}
_missing_laps = year not in set(laps.year.unique())
page = st.sidebar.radio("Page", ["Pace comparison", "Tyre strategy", "Pit stops", "Podium model"])
st.sidebar.caption("Data: OpenF1 · Processing: PySpark")


def require_processed_laps() -> None:
    if _missing_laps:
        st.warning(
            f"The {year} season is downloaded but not processed yet. "
            "In the project folder run `python src/transform.py`, then refresh this page."
        )
        st.stop()


def pick_race(key: str) -> int:
    return st.selectbox(
        "Race", list(race_labels.keys()), format_func=lambda r: race_labels[r], key=key
    )


def race_session_key(round_no: int) -> int:
    return int(season_sessions[season_sessions["round"] == round_no].iloc[0]["session_key"])


# ---------------------------------------------------------------- page 1
if page == "Pace comparison":
    st.title("Pace comparison")
    require_processed_laps()
    round_no = pick_race("pace_race")
    key = race_session_key(round_no)

    race_laps = laps[(laps.session_key == key)]
    race_drivers = drivers[drivers.session_key == key]
    race_results = results[results.session_key == key].sort_values("position")
    order = race_results.merge(
        race_drivers[["driver_number", "name_acronym"]], on="driver_number"
    ).name_acronym.tolist()
    available = [d for d in order if d in set(race_laps.name_acronym.dropna())]

    if len(available) < 2:
        st.warning("Not enough lap data for this race.")
        st.stop()

    c1, c2 = st.columns(2)
    d1 = c1.selectbox("Driver A", available, index=0)
    d2 = c2.selectbox("Driver B", [d for d in available if d != d1], index=0)

    col1, col2 = team_color(race_drivers, d1), team_color(race_drivers, d2)
    if col1.lower() == col2.lower():  # team-mates share a colour
        col1, col2 = FALLBACK_COLORS

    clean = race_laps[race_laps.is_clean_lap & race_laps.name_acronym.isin([d1, d2])]
    color_scale = alt.Scale(domain=[d1, d2], range=[col1, col2])

    lines = (
        alt.Chart(clean)
        .mark_line(point=True)
        .encode(
            x=alt.X("lap_number:Q", title="Lap"),
            y=alt.Y("lap_duration:Q", title="Lap time (s)", scale=alt.Scale(zero=False)),
            color=alt.Color("name_acronym:N", scale=color_scale, title="Driver"),
            tooltip=["name_acronym", "lap_number", "lap_duration", "compound", "tyre_age"],
        )
        .properties(height=380)
        .interactive()
    )
    st.altair_chart(lines, width="stretch")
    st.caption(
        "Clean laps only: no lap 1, no pit in/out laps, within 107% of the race median "
        "(removes safety-car laps and incidents)."
    )

    def summary(code: str) -> dict:
        d = clean[clean.name_acronym == code]
        return {
            "Clean laps": len(d),
            "Average lap (s)": round(d.lap_duration.mean(), 3),
            "Best lap (s)": round(d.lap_duration.min(), 3),
            "Avg sector 1 (s)": round(d.duration_sector_1.mean(), 3),
            "Avg sector 2 (s)": round(d.duration_sector_2.mean(), 3),
            "Avg sector 3 (s)": round(d.duration_sector_3.mean(), 3),
        }

    table = pd.DataFrame({d1: summary(d1), d2: summary(d2)})
    table["Difference (A - B)"] = (table[d1] - table[d2]).round(3)
    gap = table.loc["Average lap (s)", "Difference (A - B)"]
    faster = d1 if gap < 0 else d2
    m1, m2, m3 = st.columns(3)
    m1.metric(f"{d1} average clean lap", f"{table.loc['Average lap (s)', d1]:.3f} s")
    m2.metric(f"{d2} average clean lap", f"{table.loc['Average lap (s)', d2]:.3f} s")
    m3.metric("Average pace gap", f"{abs(gap):.3f} s", f"{faster} faster", delta_color="off")
    st.dataframe(table, width="stretch")

# ---------------------------------------------------------------- page 2
elif page == "Tyre strategy":
    st.title("Tyre strategy")
    round_no = pick_race("strategy_race")
    key = race_session_key(round_no)

    race_stints = stints[stints.session_key == key].merge(
        drivers[drivers.session_key == key][["driver_number", "name_acronym"]],
        on="driver_number",
        how="left",
    )
    race_res = results[results.session_key == key][["driver_number", "position"]]
    race_stints = race_stints.merge(race_res, on="driver_number", how="left")
    if race_stints.empty:
        st.warning("No stint data for this race.")
        st.stop()

    race_stints["start"] = race_stints.lap_start - 1
    race_stints["end"] = race_stints.lap_end
    race_stints["compound"] = race_stints.compound.fillna("UNKNOWN").str.upper()
    race_stints["position"] = race_stints.position.fillna(99)
    race_stints["label"] = race_stints.apply(
        lambda r: f"{int(r.position)}. {r.name_acronym}" if r.position < 99 else f"-  {r.name_acronym}",
        axis=1,
    )
    y_order = race_stints.sort_values("position").label.drop_duplicates().tolist()

    domain = list(COMPOUND_COLORS.keys())
    chart = (
        alt.Chart(race_stints)
        .mark_bar(stroke="#222", strokeWidth=0.5)
        .encode(
            x=alt.X("start:Q", title="Lap", scale=alt.Scale(nice=False)),
            x2="end:Q",
            y=alt.Y("label:N", sort=y_order, title=None),
            color=alt.Color(
                "compound:N",
                scale=alt.Scale(domain=domain, range=[COMPOUND_COLORS[c] for c in domain]),
                title="Tyre",
            ),
            tooltip=["name_acronym", "compound", "lap_start", "lap_end", "tyre_age_at_start"],
        )
        .properties(height=max(320, 26 * len(y_order)))
    )
    st.altair_chart(chart, width="stretch")
    st.caption("Drivers are ordered by finishing position. Drivers marked '-' did not finish or were not classified.")

    stops = (
        race_stints.groupby("name_acronym").stint_number.max().sub(1).rename("Pit stops")
    )
    top_compound = (
        race_stints.groupby("compound").lap_end.count().rename("Stints").sort_values(ascending=False)
    )
    cA, cB = st.columns(2)
    cA.subheader("Stops per driver")
    cA.bar_chart(stops.sort_values(ascending=False))
    cB.subheader("Stints by tyre")
    cB.dataframe(top_compound, width="stretch")

# ---------------------------------------------------------------- page 4
elif page == "Podium model":
    import json

    st.title("Podium model")
    try:
        import xgboost as xgb
    except ImportError:
        st.error("The xgboost package is not installed. In the project folder run: `python -m pip install xgboost scikit-learn mlflow`")
        st.stop()
    metric_files = sorted(Path("models").glob("metrics_*.json"))
    table_path = PROC / "model_table.parquet"
    if not metric_files or not table_path.exists():
        st.info("Run `python src/features.py` and `python src/train.py` first.")
        st.stop()

    st.caption(
        "Predicts which three drivers finish on the podium. Each season below was held out and "
        "predicted by a model trained only on earlier seasons. Score = how many of the real top "
        "three the model's top three picks contain (3 is perfect)."
    )
    rows = []
    for f in metric_files:
        m = json.loads(f.read_text())
        rows.append({
            "Test season": m["test_year"], "Races": m["test_races"],
            "Baseline: top 3 on grid": m["baseline_top3_on_grid"]["avg_correct_of_3"],
            "Model with grid": m["with_grid"]["avg_correct_of_3"],
            "Model, form only": m["form"]["avg_correct_of_3"],
            "AUC (with grid)": m["with_grid"]["auc"],
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    st.caption(
        "The model beats the simple baseline by a small margin. Grid position already explains most "
        "of a podium, and F1 has real randomness (safety cars, rain, crashes)."
    )

    latest = json.loads(metric_files[-1].read_text())["test_year"]
    mt = pd.read_parquet(table_path)
    mt = mt[(mt.year == latest) & mt.position.notna() & mt.grid.notna()].copy()
    from features import GRID_FEATURES as feats
    model = xgb.XGBClassifier()
    model.load_model(Path("models") / "podium_with_grid.json")
    mt["p"] = model.predict_proba(mt[feats])[:, 1]

    st.subheader(f"Race by race, {latest} (model never saw this season)")
    out = []
    for sk, g in mt.groupby("session_key"):
        pred = g.nlargest(3, "p")
        act = g[g.podium == 1].sort_values("position")
        out.append({
            "Round": int(g["round"].iloc[0]), "Circuit": g.circuit_short_name.iloc[0],
            "Predicted top 3": ", ".join(pred.name_acronym),
            "Actual podium": ", ".join(act.name_acronym),
            "Correct": int(pred.podium.sum()),
        })
    res = pd.DataFrame(out).sort_values("Round")
    st.dataframe(res, width="stretch", hide_index=True)

    st.subheader("What the model looks at")
    imp = pd.Series(json.loads(metric_files[-1].read_text())["with_grid_feature_importance"]).sort_values()
    st.bar_chart(imp)

# ---------------------------------------------------------------- page 3
else:
    st.title("Pit stops")
    season_keys = set(season_sessions.session_key)
    p = pits[pits.session_key.isin(season_keys)].merge(
        drivers[["session_key", "driver_number", "name_acronym", "team_name"]],
        on=["session_key", "driver_number"],
        how="left",
    )
    p = p.merge(season_sessions[["session_key", "circuit_short_name", "round"]], on="session_key", suffixes=("", "_s"))
    normal = p[p.pit_duration <= MAX_NORMAL_PIT_SECONDS]
    excluded = len(p) - len(normal)
    st.caption(
        f"Time spent in the pit lane per stop. {excluded} stop(s) longer than "
        f"{MAX_NORMAL_PIT_SECONDS}s (red flags, repairs) are excluded."
    )

    team = (
        normal.groupby("team_name")
        .agg(stops=("pit_duration", "size"), median_pit_lane_s=("pit_duration", "median"))
        .reset_index()
        .sort_values("median_pit_lane_s")
    )
    team["median_pit_lane_s"] = team.median_pit_lane_s.round(2)

    # Dot plot (not bars): differences between teams are small, and bars that
    # start at zero would hide them.
    base = alt.Chart(team).encode(
        x=alt.X(
            "median_pit_lane_s:Q",
            title="Median pit lane time (s)",
            scale=alt.Scale(zero=False, padding=30),
        ),
        y=alt.Y("team_name:N", sort="x", title=None),
        tooltip=["team_name", "stops", "median_pit_lane_s"],
    )
    dots = base.mark_circle(size=220, color="#e8002d")
    labels = base.mark_text(align="left", dx=14, fontSize=12).encode(text="median_pit_lane_s:Q")
    st.subheader("Team comparison")
    st.altair_chart((dots + labels).properties(height=340), width="stretch")

    st.subheader("Fastest pit lane times")
    fastest = (
        normal.sort_values("pit_duration")
        .head(10)[["name_acronym", "team_name", "circuit_short_name", "lap_number", "pit_duration"]]
        .rename(columns={
            "name_acronym": "Driver", "team_name": "Team", "circuit_short_name": "Circuit",
            "lap_number": "Lap", "pit_duration": "Pit lane time (s)",
        })
    )
    fastest["Pit lane time (s)"] = fastest["Pit lane time (s)"].round(2)
    st.dataframe(fastest, width="stretch", hide_index=True)
    st.caption("Circuit matters: pit lane length differs, so this list favours circuits with short pit lanes.")

    st.subheader("Pit lane time by race")
    by_race = (
        normal.groupby(["round", "circuit_short_name"]).pit_duration.median().round(2).reset_index()
    )
    line = (
        alt.Chart(by_race)
        .mark_line(point=True, color="#e8002d")
        .encode(
            x=alt.X("circuit_short_name:N", sort=alt.EncodingSortField("round"), title=None),
            y=alt.Y("pit_duration:Q", title="Median pit lane time (s)", scale=alt.Scale(zero=False)),
            tooltip=["circuit_short_name", "pit_duration"],
        )
        .properties(height=300)
    )
    st.altair_chart(line, width="stretch")
    st.caption("Pit lane length differs per circuit, so compare teams within a race rather than across circuits.")
