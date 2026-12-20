import os
import pandas as pd

# ==========================================
# 1. PATHS
# ==========================================

INPUT_FILE = "data/processed/weekly_hospital_demand.csv"

OUTPUT_DIR = "data/processed"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

df["week_start"] = pd.to_datetime(df["week_start"])

print("\nFORECASTING DATA PREPARATION")
print("Original Shape:", df.shape)


# ==========================================
# 2. VALIDATE DATA
# ==========================================

print("\nCHECKING MISSING VALUES")

print(df.isnull().sum())

print("\nCHECKING DUPLICATES")

print(
    df.duplicated(
        subset=["hospital_id", "week_start"]
    ).sum()
)


# ==========================================
# 3. CHECK WEEKLY FREQUENCY
# ==========================================

print("\nCHECKING WEEKLY FREQUENCY")

for hospital in df["hospital_id"].unique():

    hospital_df = df[
        df["hospital_id"] == hospital
    ].sort_values("week_start")

    expected_weeks = pd.date_range(
        start=hospital_df["week_start"].min(),
        end=hospital_df["week_start"].max(),
        freq="W-MON"
    )

    actual_weeks = pd.DatetimeIndex(
        hospital_df["week_start"]
    )

    missing_weeks = expected_weeks.difference(
        actual_weeks
    )

    print(
        hospital,
        "| Missing Weeks:",
        len(missing_weeks)
    )


# ==========================================
# 4. TRAIN TEST SPLIT
# ==========================================

print("\nCREATING TRAIN TEST SPLIT")

HORIZON = 13

train_list = []
test_list = []

for hospital in df["hospital_id"].unique():

    hospital_df = (
        df[df["hospital_id"] == hospital]
        .sort_values("week_start")
        .reset_index(drop=True)
    )

    train = hospital_df.iloc[:-HORIZON].copy()

    test = hospital_df.iloc[-HORIZON:].copy()

    train_list.append(train)
    test_list.append(test)

    print("\nHospital:", hospital)
    print("Training Records:", len(train))
    print("Testing Records:", len(test))

train_df = pd.concat(
    train_list,
    ignore_index=True
)

test_df = pd.concat(
    test_list,
    ignore_index=True
)


# ==========================================
# 5. SAVE DATASETS
# ==========================================

train_df.to_csv(
    f"{OUTPUT_DIR}/forecast_train.csv",
    index=False
)

test_df.to_csv(
    f"{OUTPUT_DIR}/forecast_test.csv",
    index=False
)

print("\n================================")
print("FORECASTING DATA READY")
print("================================")

print("Training Shape:", train_df.shape)
print("Testing Shape:", test_df.shape)

print("Saved: forecast_train.csv")
print("Saved: forecast_test.csv")