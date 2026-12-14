"""Clean and enrich the raw F1 data with PySpark.

Reads  data/raw/<table>/year=YYYY
Writes data/processed/laps_enriched   (one row per lap, with tyre + driver info)
       data/processed/stint_summary   (one row per driver stint, with degradation)

Usage:
    python src/transform.py
"""
import os
import shutil
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

RAW = Path("data/raw")
OUT = Path("data/processed")

# A lap is "clean" if it is within this factor of the race's median lap time.
# This drops safety-car / VSC laps, spins, and very slow in/out laps.
CLEAN_LAP_FACTOR = 1.07
MIN_LAPS_FOR_DEGRADATION = 5


def build_spark() -> SparkSession:
    return (
        SparkSession.builder.appName("f1-analytics")
        .master("local[*]")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )


def use_pandas_io() -> bool:
    """Spark's own file reading/writing needs winutils.exe + hadoop.dll on Windows.
    Without them (no HADOOP_HOME), let pandas read and write the Parquet files and
    keep Spark for the actual transformations. Set F1_PANDAS_IO=1 or =0 to force."""
    forced = os.environ.get("F1_PANDAS_IO")
    if forced is not None:
        return forced == "1"
    return sys.platform == "win32" and not os.environ.get("HADOOP_HOME")


def read(spark: SparkSession, table: str):
    if not use_pandas_io():
        return spark.read.parquet(str(RAW / table))
    files = sorted((RAW / table).rglob("*.parquet"))
    if not files:
        raise SystemExit(f"No data in {RAW / table}. Run: python src/ingest.py 2024")
    pdf = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return spark.createDataFrame(pa.Table.from_pandas(pdf, preserve_index=False))


def write(df, name: str) -> None:
    """Write a DataFrame as Parquet partitioned by year."""
    path = OUT / name
    if not use_pandas_io():
        df.write.mode("overwrite").partitionBy("year").parquet(str(path))
        return
    shutil.rmtree(path, ignore_errors=True)
    df.toPandas().to_parquet(path, partition_cols=["year"], index=False)


def build_laps_enriched(spark: SparkSession):
    laps = read(spark, "laps")
    stints = read(spark, "stints").select(
        "session_key", "driver_number", "stint_number", "lap_start", "lap_end",
        "compound", "tyre_age_at_start",
    )
    pits = (
        read(spark, "pit")
        .select("session_key", "driver_number", "lap_number", "pit_duration")
        .groupBy("session_key", "driver_number", "lap_number")
        .agg(F.max("pit_duration").alias("pit_duration"))
    )
    drivers = read(spark, "drivers").select(
        "session_key", "driver_number", "name_acronym", "full_name", "team_name"
    )
    sessions = read(spark, "sessions").select(
        "session_key", "circuit_short_name", "country_name", "date_start"
    ).withColumnRenamed("date_start", "race_date")

    # Attach the tyre stint each lap belongs to
    in_stint = (
        (laps.session_key == stints.session_key)
        & (laps.driver_number == stints.driver_number)
        & (laps.lap_number >= stints.lap_start)
        & (laps.lap_number <= stints.lap_end)
    )
    df = laps.join(stints, in_stint, "left").drop(
        stints.session_key, stints.driver_number
    )
    df = df.withColumn(
        "tyre_age", F.col("tyre_age_at_start") + (F.col("lap_number") - F.col("lap_start"))
    )

    # Pit-in laps (a pit stop happened on this lap number)
    df = df.join(pits, ["session_key", "driver_number", "lap_number"], "left")
    df = df.withColumn("is_pit_in_lap", F.col("pit_duration").isNotNull())

    # Driver, team, race info
    df = df.join(drivers, ["session_key", "driver_number"], "left")
    df = df.join(sessions, "session_key", "left")

    # Clean-lap flag
    valid = df.filter(
        F.col("lap_duration").isNotNull()
        & (F.col("lap_number") > 1)
        & ~F.col("is_pit_out_lap")
        & ~F.col("is_pit_in_lap")
    )
    medians = valid.groupBy("session_key").agg(
        F.percentile_approx("lap_duration", 0.5).alias("race_median_lap")
    )
    df = df.join(medians, "session_key", "left")
    df = df.withColumn(
        "is_clean_lap",
        F.col("lap_duration").isNotNull()
        & (F.col("lap_number") > 1)
        & ~F.col("is_pit_out_lap")
        & ~F.col("is_pit_in_lap")
        & (F.col("lap_duration") <= CLEAN_LAP_FACTOR * F.col("race_median_lap")),
    )

    # Gap to the race's fastest clean lap (useful for pace comparison)
    best = Window.partitionBy("session_key")
    df = df.withColumn(
        "best_clean_lap",
        F.min(F.when(F.col("is_clean_lap"), F.col("lap_duration"))).over(best),
    ).withColumn("delta_to_best", F.col("lap_duration") - F.col("best_clean_lap"))

    return df.select(
        "year", "round", "session_key", "circuit_short_name", "country_name", "race_date",
        "driver_number", "name_acronym", "full_name", "team_name",
        "lap_number", "lap_duration", "duration_sector_1", "duration_sector_2",
        "duration_sector_3", "i1_speed", "i2_speed", "st_speed",
        "stint_number", "compound", "tyre_age",
        "is_pit_out_lap", "is_pit_in_lap", "is_clean_lap",
        "race_median_lap", "delta_to_best",
    )


def build_stint_summary(laps_enriched):
    clean = laps_enriched.filter(F.col("is_clean_lap") & F.col("stint_number").isNotNull())
    g = clean.groupBy(
        "year", "round", "session_key", "circuit_short_name", "driver_number",
        "name_acronym", "team_name", "stint_number", "compound",
    )
    return (
        g.agg(
            F.count("*").alias("clean_laps"),
            F.min("tyre_age").alias("start_tyre_age"),
            F.max("tyre_age").alias("end_tyre_age"),
            F.round(F.avg("lap_duration"), 3).alias("avg_lap_time"),
            F.round(F.min("lap_duration"), 3).alias("best_lap_time"),
            # seconds gained(-) or lost(+) per lap of tyre age. Fuel burn makes
            # cars faster over a stint, so this understates true tyre wear.
            F.round(F.expr("regr_slope(lap_duration, tyre_age)"), 4).alias("lap_time_trend_per_lap"),
        )
        .withColumn(
            "lap_time_trend_per_lap",
            F.when(F.col("clean_laps") >= MIN_LAPS_FOR_DEGRADATION, F.col("lap_time_trend_per_lap")),
        )
    )


def main() -> None:
    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")

    laps_enriched = build_laps_enriched(spark).cache()
    stint_summary = build_stint_summary(laps_enriched)

    OUT.mkdir(parents=True, exist_ok=True)
    print("File I/O:", "pandas (no winutils found)" if use_pandas_io() else "Spark native")
    write(laps_enriched, "laps_enriched")
    write(stint_summary, "stint_summary")

    n_laps = laps_enriched.count()
    n_clean = laps_enriched.filter("is_clean_lap").count()
    n_stints = stint_summary.count()
    print(f"laps_enriched: {n_laps} laps ({n_clean} clean, {n_clean / n_laps:.0%})")
    print(f"stint_summary: {n_stints} stints")
    spark.stop()


if __name__ == "__main__":
    main()
