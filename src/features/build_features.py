#!/usr/bin/env python3
# Transform ONE column (seen_at) -> compact time features (PySpark)
# Portable: Config + .env + CLI (CLI > .env > config.py > defaults)

import os
import sys
import argparse
import time
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# --- Optional config.py (cookie-cutter style) ---
try:
    from src.config import Config  # expects Config.ROOT_DIR and Config.INPUT_CSV
except Exception:
    class Config:
        ROOT_DIR = Path.cwd()
        INPUT_CSV = "data/raw/data-scientist-challenge-dataset.csv"   # fallback default

def str2bool(v, default=False):
    if v is None:
        return default
    v = str(v).strip().lower()
    return v in {"1","true","yes","y","on"}

def resolve_settings(args):
    """
    Precedence: CLI > .env > config.py > hard defaults
    """
    # .env is optional
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except Exception:
        pass

    root = Path(getattr(Config, "ROOT_DIR", Path.cwd()))

    input_csv = (
        args.input_csv
        or os.getenv("INPUT_CSV")
        or str(root / getattr(Config, "INPUT_CSV", "data/raw/data-scientist-challenge-dataset.csv"))
    )

    output_parquet = (
        args.output_parquet
        or os.getenv("OUTPUT_PARQUET")
        or str(root / "data" / "processed" / "seen_at_features.parquet")
    )

    timezone = args.timezone or os.getenv("TIMEZONE") or "UTC"
    dedupe = args.dedupe or str2bool(os.getenv("DEDUPE"), default=False)

    return {
        "input_csv": input_csv,
        "output_parquet": output_parquet,
        "timezone": timezone,
        "dedupe": dedupe,
    }

def add_time_features(df, ts_col="seen_at"):
    """Extract temporal features from a timestamp column

    Args:
        df (DataFrame): Input PySpark DataFrame containing timestamp data
        ts_col (str, optional): Name of the timestamp column to process. Defaults to "seen_at".

    Returns:
        DataFrame: DataFrame with 20 additional time-based features including cyclic encodings,
                   time buckets, binary flags, and categorical temporal indicators.
    """
    # Base parts
    df = df.withColumn("date", F.to_date(F.col(ts_col)))
    df = df.withColumn("hour", F.hour(F.col(ts_col)))                 # 0..23
    df = df.withColumn("dow_1_7", F.dayofweek(F.col(ts_col)))         # 1=Sun..7=Sat
    df = df.withColumn("dow", (F.col("dow_1_7") - 1)).drop("dow_1_7") # 0=Sun..6=Sat

    # Cyclic encodings
    pi = 3.141592653589793
    df = df.withColumn("hour_sin", F.sin(2 * F.lit(pi) * F.col("hour") / F.lit(24)))
    df = df.withColumn("hour_cos", F.cos(2 * F.lit(pi) * F.col("hour") / F.lit(24)))
    df = df.withColumn("dow_sin",  F.sin(2 * F.lit(pi) * F.col("dow")  / F.lit(7)))
    df = df.withColumn("dow_cos",  F.cos(2 * F.lit(pi) * F.col("dow")  / F.lit(7)))

    # Buckets/flags
    df = df.withColumn("hour_bucket", (F.col("hour") / F.lit(4)).cast("int"))         # 6 bins
    df = df.withColumn("is_weekend", F.when(F.col("dow").isin(0,6), 1).otherwise(0))  # Sun/Sat
    df = df.withColumn("is_night",   F.when((F.col("hour") <= 5) | (F.col("hour") >= 22), 1).otherwise(0))
    df = df.withColumn("is_high_risk_hours", F.when((F.col("hour") >= 2) & (F.col("hour") <= 5), 1).otherwise(0))

    # Daypart
    df = (df.withColumn(
            "daypart",
            F.when((F.col("hour") >= 5)  & (F.col("hour") <= 11), "morning")
             .when((F.col("hour") >= 12) & (F.col("hour") <= 16), "afternoon")
             .when((F.col("hour") >= 17) & (F.col("hour") <= 21), "evening")
             .otherwise("night")
        ))

    # Hour-of-week
    df = df.withColumn("hour_of_week", (F.col("dow") * F.lit(24) + F.col("hour")).cast("int"))  # 0..167

    # Simple seasonality (Southern Hemisphere-friendly, harmless elsewhere)
    df = df.withColumn("month", F.month(F.col(ts_col)))
    df = df.withColumn("month_sin", F.sin(2 * F.lit(pi) * (F.col("month")/F.lit(12))))
    df = df.withColumn("month_cos", F.cos(2 * F.lit(pi) * (F.col("month")/F.lit(12))))
    df = (df.withColumn(
            "season_nz",
            F.when(F.col("month").isin(12,1,2),  "summer")
             .when(F.col("month").isin(3,4,5),   "autumn")
             .when(F.col("month").isin(6,7,8),   "winter")
             .otherwise(                         "spring")
        ).drop("month"))
    return df

def parse_args():
    ap = argparse.ArgumentParser(description="Transform ONE column (seen_at) into time features (PySpark).")
    ap.add_argument("--input_csv", help="Path to input CSV (else .env/Config)")
    ap.add_argument("--output_parquet", help="Output Parquet path (else .env/Config)")
    ap.add_argument("--timezone", help="Session timezone (e.g., UTC)")
    ap.add_argument("--dedupe", action="store_true", help="Drop exact duplicates by (plate, seen_at, store, seen_by_camera)")
    return ap.parse_args()

def main():
    args = parse_args()
    cfg = resolve_settings(args)

    spark = (SparkSession.builder
             .appName("seen_at_transform")
             .config("spark.sql.session.timeZone", cfg["timezone"])
             .getOrCreate())

    # Read
    print("Starting to read input CSV...")
    read_start = time.time()
    df = (spark.read.option("header", True).option("inferSchema", True).csv(cfg["input_csv"]))

    # Minimal normalization
    df = (df
          .withColumn("plate", F.upper(F.trim(F.col("plate"))))
          .withColumn("store", F.trim(F.col("store")).cast("string"))
          .withColumn("seen_by_camera", F.col("seen_by_camera").cast("string"))
          .withColumn("vehicle_of_interest", F.col("vehicle_of_interest").cast("boolean"))
          .withColumn("seen_at", F.to_timestamp("seen_at"))
          .dropna(subset=["plate","store","seen_at"]))

    if cfg["dedupe"]:
        df = df.dropDuplicates(["plate","seen_at","store","seen_by_camera"])

    # Force action to measure read time
    row_count = df.count()
    read_time = time.time() - read_start
    print(f"✅ Input reading completed in {read_time:.2f} seconds")
    print(f"   Processed {row_count:,} rows")

    # One-column transform
    print("Starting feature transformation...")
    transform_start = time.time()
    df = add_time_features(df, ts_col="seen_at")

    # Output: base + time features (+ keep make/model/color if present)
    out_cols = [
        "plate","store","seen_by_camera","seen_at","vehicle_of_interest",
        "date","hour","hour_bucket",
        "hour_sin","hour_cos","dow","dow_sin","dow_cos",
        "is_weekend","is_night","is_high_risk_hours",
        "daypart","hour_of_week","month_sin","month_cos","season_nz",
    ]
    for c in ["make","model","color","color_hex"]:
        if c in df.columns and c not in out_cols:
            out_cols.insert(1, c)

    (df.select(*[c for c in out_cols if c in df.columns])
       .repartition(16)
       .write.mode("overwrite").parquet(cfg["output_parquet"]))

    transform_time = time.time() - transform_start
    total_time = time.time() - read_start

    print(f"✅ Feature transformation completed in {transform_time:.2f} seconds")
    print(f"✅ Wrote time features to: {cfg['output_parquet']}")
    print(f"📊 Total processing time: {total_time:.2f} seconds")
    spark.stop()

if __name__ == "__main__":
    sys.exit(main())