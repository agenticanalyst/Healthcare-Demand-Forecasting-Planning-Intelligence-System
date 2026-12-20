import os
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col,
    count,
    when,
    trim,
    lower,
    datediff,
    floor,
    to_date
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

INPUT_PATH = "data/raw/healthcare_data.csv"
OUTPUT_DIR = "data/processed"
OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "healthcare_cleaned.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. CREATE SPARK SESSION
# ==========================================

spark = (
    SparkSession.builder
    .appName("HealthcareDemandForecasting")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print("\nSPARK SESSION CREATED")
print("Spark Version:", spark.version)


try:

    # ==========================================
    # 3. LOAD RAW DATA
    # ==========================================

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(INPUT_PATH)
    )

    total_records = df.count()

    print("\nDATA LOADED SUCCESSFULLY")
    print("Total Records:", total_records)

    print("\nDATA SCHEMA")
    df.printSchema()


    # ==========================================
    # 4. MISSING VALUE ANALYSIS
    # ==========================================

    print("\nMISSING VALUE ANALYSIS")

    missing_report = df.select([
        count(
            when(col(c).isNull(), c)
        ).alias(c)
        for c in df.columns
    ])

    missing_report.show(truncate=False)


    # ==========================================
    # 5. DUPLICATE ANALYSIS
    # ==========================================

    duplicate_count = (
        total_records
        - df.dropDuplicates(["patient_id"]).count()
    )

    print("\nDUPLICATE ENCOUNTER IDs:", duplicate_count)


    # ==========================================
    # 6. DATA CLEANING
    # ==========================================

    print("\nSTARTING DATA CLEANING")

    df = df.withColumn(
        "visit_date",
        to_date(col("visit_date"))
    )

    df = df.withColumn(
        "discharge_date",
        to_date(col("discharge_date"))
    )

    df = df.withColumn(
        "date_of_birth",
        to_date(col("date_of_birth"))
    )

    df = df.withColumn(
        "diagnosis",
        trim(lower(col("diagnosis")))
    )

    df = df.withColumn(
        "patient_age",
        floor(
            datediff(
                col("visit_date"),
                col("date_of_birth")
            ) / 365.25
        )
    )

    df = df.withColumn(
        "invalid_age",
        when(
            (col("patient_age") < 0) |
            (col("patient_age") > 120),
            1
        ).otherwise(0)
    )

    df = df.withColumn(
        "invalid_billing",
        when(
            col("billing_amount") < 0,
            1
        ).otherwise(0)
    )

    print("DATA CLEANING COMPLETED")


    # ==========================================
    # 7. CONVERT SPARK TO PANDAS
    # ==========================================

    print("\nCONVERTING DATA TO PANDAS")

    pandas_df = df.toPandas()

    print("CONVERSION SUCCESSFUL")
    print("Dataset Shape:", pandas_df.shape)


    # ==========================================
    # 8. SAVE PROCESSED DATA AS CSV
    # ==========================================

    print("\nSAVING PROCESSED DATA")

    pandas_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n====================================")
    print("DATA INGESTION COMPLETED SUCCESSFULLY")
    print("====================================")

    print("Total Records:", len(pandas_df))
    print("Total Columns:", len(pandas_df.columns))
    print("Saved File:", OUTPUT_FILE)

    print("\nFINAL DATA PREVIEW")
    print(pandas_df.head())


except Exception as error:

    print("\nERROR OCCURRED:")
    print(error)

    raise


finally:

    spark.stop()
    print("\nSPARK SESSION STOPPED")