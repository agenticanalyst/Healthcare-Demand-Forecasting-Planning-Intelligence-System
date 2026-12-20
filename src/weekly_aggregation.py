import os
import pandas as pd

# ==========================================
# 1. PROJECT PATHS
# ==========================================

INPUT_FILE = "data/processed/healthcare_cleaned.csv"

OUTPUT_DIR = "data/processed"

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "weekly_hospital_demand.csv"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD PROCESSED DATA
# ==========================================

print("\nLOADING HEALTHCARE DATA")

df = pd.read_csv(INPUT_FILE)

df["visit_date"] = pd.to_datetime(df["visit_date"])

print("Total Records:", len(df))


# ==========================================
# 3. HANDLE MISSING VALUES
# ==========================================

print("\nHANDLING MISSING VALUES")

# Billing: replace missing values with zero
df["billing_amount"] = df["billing_amount"].fillna(0)

# OPD, admissions and lab tests
df["opd_visits"] = df["opd_visits"].fillna(0)
df["admissions"] = df["admissions"].fillna(0)
df["lab_tests"] = df["lab_tests"].fillna(0)

# Invalid billing values should not contribute to revenue
df.loc[
    df["invalid_billing"] == 1,
    "billing_amount"
] = 0

print("Missing value treatment completed")


# ==========================================
# 4. CREATE WEEKLY AGGREGATION
# ==========================================

print("\nCREATING WEEKLY HOSPITAL DEMAND")

df["week_start"] = (
    df["visit_date"]
    .dt.to_period("W-SUN")
    .dt.start_time
)

weekly_df = (
    df.groupby(
        ["hospital_id", "week_start"],
        as_index=False
    )
    .agg(
        opd_visits=("opd_visits", "sum"),
        admissions=("admissions", "sum"),
        lab_tests=("lab_tests", "sum"),
        total_billing=("billing_amount", "sum")
    )
)


# ==========================================
# 5. SORT DATA
# ==========================================

weekly_df = weekly_df.sort_values(
    ["hospital_id", "week_start"]
).reset_index(drop=True)


# ==========================================
# 6. SAVE WEEKLY DATA
# ==========================================

weekly_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\nWEEKLY AGGREGATION COMPLETED")

print("Total Weekly Records:", len(weekly_df))

print("\nHOSPITAL DISTRIBUTION")

print(
    weekly_df.groupby("hospital_id").size()
)

print("\nFINAL DATA PREVIEW")

print(weekly_df.head(10))

print("\nSaved:", OUTPUT_FILE)