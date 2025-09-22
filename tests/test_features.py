#!/usr/bin/env python3
"""
Unit tests for time feature transformations
"""
import unittest
import os
import math
from datetime import datetime
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, TimestampType

class TestTimeFeatures(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Set up Spark session for tests"""
        # Set JAVA_HOME if needed for CI/testing environments
        if not os.getenv('JAVA_HOME'):
            # Try common Java locations
            possible_java_homes = [
                '/usr/lib/jvm/default-java',  # Linux
                '/usr/lib/jvm/java-11-openjdk-amd64',  # Ubuntu/Debian
                '/Library/Java/JavaVirtualMachines/adoptopenjdk-11.jdk/Contents/Home',  # macOS
                '/opt/homebrew/opt/openjdk@11',  # macOS Homebrew
                '/opt/homebrew/opt/openjdk@17',  # macOS Homebrew Java 17
            ]

            for java_home in possible_java_homes:
                if os.path.exists(java_home):
                    os.environ['JAVA_HOME'] = java_home
                    break
            # If none found, let PySpark use system Java

        cls.spark = (SparkSession.builder
                     .appName("test_features")
                     .config("spark.sql.session.timeZone", "UTC")
                     .getOrCreate())

    @classmethod
    def tearDownClass(cls):
        """Clean up Spark session"""
        cls.spark.stop()

    def add_time_features(self, df):
        """Apply the same time features as build_features.py"""
        # Base features
        df = df.withColumn("date", F.to_date("seen_at"))
        df = df.withColumn("hour", F.hour("seen_at"))
        df = df.withColumn("dow_1_7", F.dayofweek("seen_at"))
        df = df.withColumn("dow", (F.col("dow_1_7") - 1)).drop("dow_1_7")

        # Cyclic encodings
        pi = math.pi
        df = df.withColumn("hour_sin", F.sin(2 * F.lit(pi) * F.col("hour") / F.lit(24)))
        df = df.withColumn("hour_cos", F.cos(2 * F.lit(pi) * F.col("hour") / F.lit(24)))
        df = df.withColumn("dow_sin", F.sin(2 * F.lit(pi) * F.col("dow") / F.lit(7)))
        df = df.withColumn("dow_cos", F.cos(2 * F.lit(pi) * F.col("dow") / F.lit(7)))

        # Buckets and flags
        df = df.withColumn("hour_bucket", (F.col("hour") / F.lit(4)).cast("int"))
        df = df.withColumn("is_weekend", F.when(F.col("dow").isin(0,6), 1).otherwise(0))
        df = df.withColumn("is_night", F.when((F.col("hour") <= 5) | (F.col("hour") >= 22), 1).otherwise(0))
        df = df.withColumn("is_high_risk_hours", F.when((F.col("hour") >= 2) & (F.col("hour") <= 5), 1).otherwise(0))

        return df

    def test_hour_cyclic_encoding(self):
        """Test that hour cyclic encodings are correct"""
        # Create test data with specific hours
        test_data = [
            ("2022-01-01 00:00:00",),  # midnight
            ("2022-01-01 06:00:00",),  # 6 AM
            ("2022-01-01 12:00:00",),  # noon
            ("2022-01-01 18:00:00",),  # 6 PM
        ]

        schema = StructType([StructField("seen_at", StringType(), True)])
        df = self.spark.createDataFrame(test_data, schema)
        df = df.withColumn("seen_at", F.to_timestamp("seen_at"))
        df = self.add_time_features(df)

        results = df.select("hour", "hour_sin", "hour_cos").collect()

        # Test specific values (with tolerance for floating point)
        tolerance = 1e-10

        # Hour 0 (midnight): sin=0, cos=1
        row_0 = next(r for r in results if r.hour == 0)
        self.assertAlmostEqual(row_0.hour_sin, 0.0, delta=tolerance)
        self.assertAlmostEqual(row_0.hour_cos, 1.0, delta=tolerance)

        # Hour 6: sin=1, cos=0
        row_6 = next(r for r in results if r.hour == 6)
        self.assertAlmostEqual(row_6.hour_sin, 1.0, delta=tolerance)
        self.assertAlmostEqual(row_6.hour_cos, 0.0, delta=tolerance)

        # Hour 12 (noon): sin=0, cos=-1
        row_12 = next(r for r in results if r.hour == 12)
        self.assertAlmostEqual(row_12.hour_sin, 0.0, delta=tolerance)
        self.assertAlmostEqual(row_12.hour_cos, -1.0, delta=tolerance)

        # Hour 18: sin=-1, cos=0
        row_18 = next(r for r in results if r.hour == 18)
        self.assertAlmostEqual(row_18.hour_sin, -1.0, delta=tolerance)
        self.assertAlmostEqual(row_18.hour_cos, 0.0, delta=tolerance)

    def test_weekend_detection(self):
        """Test weekend detection (Sunday=0, Saturday=6)"""
        # Test data with known days
        test_data = [
            ("2022-01-01 12:00:00",),  # Saturday
            ("2022-01-02 12:00:00",),  # Sunday
            ("2022-01-03 12:00:00",),  # Monday
            ("2022-01-04 12:00:00",),  # Tuesday
        ]

        schema = StructType([StructField("seen_at", StringType(), True)])
        df = self.spark.createDataFrame(test_data, schema)
        df = df.withColumn("seen_at", F.to_timestamp("seen_at"))
        df = self.add_time_features(df)

        results = df.select("dow", "is_weekend").collect()

        # Saturday (dow=6) should be weekend
        sat_row = next(r for r in results if r.dow == 6)
        self.assertEqual(sat_row.is_weekend, 1)

        # Sunday (dow=0) should be weekend
        sun_row = next(r for r in results if r.dow == 0)
        self.assertEqual(sun_row.is_weekend, 1)

        # Monday (dow=1) should not be weekend
        mon_row = next(r for r in results if r.dow == 1)
        self.assertEqual(mon_row.is_weekend, 0)

    def test_hour_buckets(self):
        """Test hour bucket calculation (0-3=0, 4-7=1, etc.)"""
        test_data = [
            ("2022-01-01 02:00:00",),  # bucket 0
            ("2022-01-01 06:00:00",),  # bucket 1
            ("2022-01-01 10:00:00",),  # bucket 2
            ("2022-01-01 14:00:00",),  # bucket 3
            ("2022-01-01 18:00:00",),  # bucket 4
            ("2022-01-01 22:00:00",),  # bucket 5
        ]

        schema = StructType([StructField("seen_at", StringType(), True)])
        df = self.spark.createDataFrame(test_data, schema)
        df = df.withColumn("seen_at", F.to_timestamp("seen_at"))
        df = self.add_time_features(df)

        results = df.select("hour", "hour_bucket").collect()

        expected_buckets = {2: 0, 6: 1, 10: 2, 14: 3, 18: 4, 22: 5}

        for row in results:
            expected_bucket = expected_buckets[row.hour]
            self.assertEqual(row.hour_bucket, expected_bucket,
                           f"Hour {row.hour} should be in bucket {expected_bucket}, got {row.hour_bucket}")

    def test_night_hours(self):
        """Test night hour detection (hour <= 5 OR hour >= 22)"""
        test_data = [
            ("2022-01-01 02:00:00",),  # night
            ("2022-01-01 05:00:00",),  # night
            ("2022-01-01 06:00:00",),  # not night
            ("2022-01-01 12:00:00",),  # not night
            ("2022-01-01 21:00:00",),  # not night
            ("2022-01-01 22:00:00",),  # night
            ("2022-01-01 23:00:00",),  # night
        ]

        schema = StructType([StructField("seen_at", StringType(), True)])
        df = self.spark.createDataFrame(test_data, schema)
        df = df.withColumn("seen_at", F.to_timestamp("seen_at"))
        df = self.add_time_features(df)

        results = df.select("hour", "is_night").collect()

        expected_night = {2: 1, 5: 1, 6: 0, 12: 0, 21: 0, 22: 1, 23: 1}

        for row in results:
            expected = expected_night[row.hour]
            self.assertEqual(row.is_night, expected,
                           f"Hour {row.hour} night detection failed: expected {expected}, got {row.is_night}")

    def test_high_risk_hours(self):
        """Test high risk hour detection (2 AM - 5 AM)"""
        test_data = [
            ("2022-01-01 01:00:00",),  # not high risk
            ("2022-01-01 02:00:00",),  # high risk
            ("2022-01-01 03:00:00",),  # high risk
            ("2022-01-01 05:00:00",),  # high risk
            ("2022-01-01 06:00:00",),  # not high risk
        ]

        schema = StructType([StructField("seen_at", StringType(), True)])
        df = self.spark.createDataFrame(test_data, schema)
        df = df.withColumn("seen_at", F.to_timestamp("seen_at"))
        df = self.add_time_features(df)

        results = df.select("hour", "is_high_risk_hours").collect()

        expected_risk = {1: 0, 2: 1, 3: 1, 5: 1, 6: 0}

        for row in results:
            expected = expected_risk[row.hour]
            self.assertEqual(row.is_high_risk_hours, expected,
                           f"Hour {row.hour} high risk detection failed: expected {expected}, got {row.is_high_risk_hours}")

if __name__ == "__main__":
    unittest.main()