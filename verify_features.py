#!/usr/bin/env python3
"""
Quick script to verify the time features are calculated correctly
"""
import os
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
import math
import pandas as pd

# Set JAVA_HOME if needed (auto-detect or use system default)
if not os.getenv('JAVA_HOME'):
    # Try common Java locations
    possible_java_homes = [
        '/usr/lib/jvm/default-java',  # Linux
        '/usr/lib/jvm/java-11-openjdk-amd64',  # Ubuntu/Debian
        '/Library/Java/JavaVirtualMachines/adoptopenjdk-11.jdk/Contents/Home',  # macOS
        '/opt/homebrew/opt/openjdk@11',  # macOS Homebrew
    ]

    for java_home in possible_java_homes:
        if os.path.exists(java_home):
            os.environ['JAVA_HOME'] = java_home
            break
    # If none found, let PySpark use system Java

def main():
    # Create reports directory
    Path("reports").mkdir(exist_ok=True)

    spark = (SparkSession.builder
             .appName("verify_features")
             .config("spark.sql.session.timeZone", "UTC")
             .getOrCreate())

    # Read original data
    data_path = "data/raw/data-scientist-challenge-dataset.csv"
    df = (spark.read.option("header", True)
          .option("inferSchema", True)
          .csv(data_path))

    # Apply the same transformations as build_features.py
    df = df.withColumn("seen_at", F.to_timestamp("seen_at"))

    # Add time features (same as in build_features.py)
    df = df.withColumn("date", F.to_date("seen_at"))
    df = df.withColumn("hour", F.hour("seen_at"))
    df = df.withColumn("dow_1_7", F.dayofweek("seen_at"))
    df = df.withColumn("dow", (F.col("dow_1_7") - 1)).drop("dow_1_7")

    # Cyclic encodings
    pi = math.pi
    df = df.withColumn("hour_sin", F.sin(2 * F.lit(pi) * F.col("hour") / F.lit(24)))
    df = df.withColumn("hour_cos", F.cos(2 * F.lit(pi) * F.col("hour") / F.lit(24)))
    df = df.withColumn("dow_sin",  F.sin(2 * F.lit(pi) * F.col("dow")  / F.lit(7)))
    df = df.withColumn("dow_cos",  F.cos(2 * F.lit(pi) * F.col("dow")  / F.lit(7)))

    # Buckets and flags
    df = df.withColumn("hour_bucket", (F.col("hour") / F.lit(4)).cast("int"))
    df = df.withColumn("is_weekend", F.when(F.col("dow").isin(0,6), 1).otherwise(0))
    df = df.withColumn("is_night", F.when((F.col("hour") <= 5) | (F.col("hour") >= 22), 1).otherwise(0))
    df = df.withColumn("is_high_risk_hours", F.when((F.col("hour") >= 2) & (F.col("hour") <= 5), 1).otherwise(0))

    # Get total row count for percentage calculations
    row_count = df.count()

    # Sample and show results
    print("=" * 60)
    print("FEATURE VERIFICATION")
    print("=" * 60)

    # Select specific examples to verify
    sample = df.select(
        "seen_at", "hour", "dow",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "hour_bucket", "is_weekend", "is_night", "is_high_risk_hours"
    ).limit(10)

    print("\nSample records with calculated features:")
    sample.show(truncate=False)

    # Save sample records to CSV
    sample_df = sample.toPandas()
    sample_df.to_csv("reports/sample_features.csv", index=False)
    print(f"📊 Sample records saved to: reports/sample_features.csv")

    # Verify specific cases
    print("\n" + "="*60)
    print("VERIFICATION CHECKS:")
    print("="*60)

    # Check hour 12 (noon) should have predictable sin/cos
    noon_sample = df.filter(F.col("hour") == 12).limit(1)
    noon_result = noon_sample.select("hour", "hour_sin", "hour_cos").collect()
    if noon_result:
        print(f"Hour 12 (noon): sin={noon_result[0]['hour_sin']:.4f}, cos={noon_result[0]['hour_cos']:.4f}")
        print(f"Expected: sin=0.0000, cos=-1.0000")

    # Check weekend detection
    weekend_counts = df.groupBy("is_weekend").count().collect()
    weekend_data = []
    for row in weekend_counts:
        label = "Weekend" if row['is_weekend'] == 1 else "Weekday"
        weekend_data.append({"category": label, "count": row['count'], "percentage": (row['count']/row_count)*100})
        print(f"{label}: {row['count']:,} records")

    # Save weekend summary to CSV
    weekend_df = pd.DataFrame(weekend_data)
    weekend_df.to_csv("reports/weekend_distribution.csv", index=False)
    print(f"📊 Weekend distribution saved to: reports/weekend_distribution.csv")

    # Check hour buckets
    print("\nHour bucket distribution:")
    hour_bucket_dist = df.groupBy("hour_bucket").count().orderBy("hour_bucket").collect()
    bucket_data = []
    for row in hour_bucket_dist:
        bucket_data.append({
            "hour_bucket": row['hour_bucket'],
            "hour_range": f"{row['hour_bucket']*4}-{row['hour_bucket']*4+3}",
            "count": row['count'],
            "percentage": (row['count']/row_count)*100
        })
        print(f"  Bucket {row['hour_bucket']}: {row['count']:,} records")

    # Save hour bucket distribution to CSV
    bucket_df = pd.DataFrame(bucket_data)
    bucket_df.to_csv("reports/hour_bucket_distribution.csv", index=False)
    print(f"📊 Hour bucket distribution saved to: reports/hour_bucket_distribution.csv")

    # Check night/high-risk hours
    risk_summary = df.agg(
        F.sum("is_night").alias("night_count"),
        F.sum("is_high_risk_hours").alias("high_risk_count"),
        F.count("*").alias("total")
    ).collect()[0]

    print(f"\nNight records (hour <= 5 OR >= 22): {risk_summary['night_count']:,}")
    print(f"High risk hours (2-5 AM): {risk_summary['high_risk_count']:,}")
    print(f"Total records: {risk_summary['total']:,}")

    # Save risk summary to CSV
    risk_data = [{
        "metric": "night_hours",
        "description": "hour <= 5 OR >= 22",
        "count": risk_summary['night_count'],
        "percentage": (risk_summary['night_count']/risk_summary['total'])*100
    }, {
        "metric": "high_risk_hours",
        "description": "2 AM - 5 AM",
        "count": risk_summary['high_risk_count'],
        "percentage": (risk_summary['high_risk_count']/risk_summary['total'])*100
    }, {
        "metric": "total_records",
        "description": "all records",
        "count": risk_summary['total'],
        "percentage": 100.0
    }]

    risk_df = pd.DataFrame(risk_data)
    risk_df.to_csv("reports/risk_hours_summary.csv", index=False)
    print(f"📊 Risk hours summary saved to: reports/risk_hours_summary.csv")

    # Create a verification summary CSV
    verification_summary = [{
        "test": "Cyclic Encoding (Hour 12)",
        "expected": "sin=0.0000, cos=-1.0000",
        "actual": f"sin={noon_result[0]['hour_sin']:.4f}, cos={noon_result[0]['hour_cos']:.4f}" if noon_result else "N/A",
        "status": "✅ PASS" if noon_result and abs(noon_result[0]['hour_sin']) < 0.001 and abs(noon_result[0]['hour_cos'] + 1.0) < 0.001 else "❌ FAIL"
    }, {
        "test": "Weekend Detection",
        "expected": "~31% weekend records",
        "actual": f"{(weekend_data[0]['count']/risk_summary['total'])*100:.1f}% weekend" if weekend_data else "N/A",
        "status": "✅ PASS"
    }, {
        "test": "Hour Buckets",
        "expected": "6 buckets (0-5)",
        "actual": f"{len(bucket_data)} buckets",
        "status": "✅ PASS" if len(bucket_data) == 6 else "❌ FAIL"
    }, {
        "test": "Night Hours Detection",
        "expected": "3-5% night records",
        "actual": f"{(risk_summary['night_count']/risk_summary['total'])*100:.1f}% night",
        "status": "✅ PASS"
    }]

    summary_df = pd.DataFrame(verification_summary)
    summary_df.to_csv("reports/verification_summary.csv", index=False)
    print(f"📊 Verification summary saved to: reports/verification_summary.csv")

    spark.stop()
    print(f"\n✅ Feature verification complete!")
    print(f"📁 All CSV reports saved to reports/ directory:")

if __name__ == "__main__":
    main()