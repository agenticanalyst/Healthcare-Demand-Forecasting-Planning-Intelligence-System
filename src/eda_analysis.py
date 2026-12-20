import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. LOAD DATA
# ==========================================

INPUT_FILE = "data/processed/weekly_hospital_demand.csv"

OUTPUT_DIR = "reports/eda"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

df["week_start"] = pd.to_datetime(df["week_start"])

sns.set_theme(style="whitegrid")

print("\nEDA STARTED")

print("Dataset Shape:", df.shape)


# ==========================================
# 2. DESCRIPTIVE STATISTICS
# ==========================================

print("\nDESCRIPTIVE STATISTICS")

print(
    df[
        ["opd_visits", "admissions", "lab_tests", "total_billing"]
    ].describe()
)


# ==========================================
# 3. HOSPITAL-WISE DEMAND
# ==========================================

hospital_demand = (
    df.groupby("hospital_id")["opd_visits"]
    .sum()
    .sort_values(ascending=False)
)

print("\nHOSPITAL-WISE OPD DEMAND")

print(hospital_demand)

plt.figure(figsize=(10, 6))

hospital_demand.plot(kind="bar")

plt.title("Total OPD Visits by Hospital")
plt.xlabel("Hospital")
plt.ylabel("Total OPD Visits")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/hospital_opd_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 4. WEEKLY OPD TREND
# ==========================================

plt.figure(figsize=(14, 6))

for hospital in df["hospital_id"].unique():

    hospital_df = df[
        df["hospital_id"] == hospital
    ]

    plt.plot(
        hospital_df["week_start"],
        hospital_df["opd_visits"],
        label=hospital
    )

plt.title("Weekly OPD Demand by Hospital")
plt.xlabel("Week")
plt.ylabel("OPD Visits")
plt.legend()

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/weekly_opd_trend.png",
    dpi=300
)

plt.close()


# ==========================================
# 5. WEEKLY ADMISSIONS TREND
# ==========================================

plt.figure(figsize=(14, 6))

for hospital in df["hospital_id"].unique():

    hospital_df = df[
        df["hospital_id"] == hospital
    ]

    plt.plot(
        hospital_df["week_start"],
        hospital_df["admissions"],
        label=hospital
    )

plt.title("Weekly Hospital Admissions")
plt.xlabel("Week")
plt.ylabel("Admissions")
plt.legend()

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/weekly_admissions_trend.png",
    dpi=300
)

plt.close()


# ==========================================
# 6. WEEKLY LAB TEST TREND
# ==========================================

plt.figure(figsize=(14, 6))

for hospital in df["hospital_id"].unique():

    hospital_df = df[
        df["hospital_id"] == hospital
    ]

    plt.plot(
        hospital_df["week_start"],
        hospital_df["lab_tests"],
        label=hospital
    )

plt.title("Weekly Laboratory Test Demand")
plt.xlabel("Week")
plt.ylabel("Lab Tests")
plt.legend()

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/weekly_lab_tests.png",
    dpi=300
)

plt.close()


# ==========================================
# 7. REVENUE ANALYSIS
# ==========================================

revenue = (
    df.groupby("hospital_id")["total_billing"]
    .sum()
    .sort_values(ascending=False)
)

print("\nHOSPITAL-WISE REVENUE")

print(revenue)

plt.figure(figsize=(10, 6))

revenue.plot(kind="bar")

plt.title("Total Billing by Hospital")
plt.xlabel("Hospital")
plt.ylabel("Total Billing")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/hospital_revenue.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. MONTHLY SEASONALITY
# ==========================================

df["month"] = df["week_start"].dt.month

monthly_demand = (
    df.groupby("month")["opd_visits"]
    .mean()
)

print("\nMONTHLY AVERAGE OPD DEMAND")

print(monthly_demand)

plt.figure(figsize=(10, 6))

monthly_demand.plot(kind="bar")

plt.title("Average OPD Demand by Month")
plt.xlabel("Month")
plt.ylabel("Average Weekly OPD Visits")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/monthly_seasonality.png",
    dpi=300
)

plt.close()


# ==========================================
# 9. CORRELATION ANALYSIS
# ==========================================

correlation = df[
    ["opd_visits", "admissions", "lab_tests", "total_billing"]
].corr()

print("\nCORRELATION MATRIX")

print(correlation)

plt.figure(figsize=(9, 6))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Healthcare Demand Correlation")

plt.tight_layout()

plt.savefig(
    f"{OUTPUT_DIR}/correlation_heatmap.png",
    dpi=300
)

plt.close()


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

print("\n================================")
print("EDA COMPLETED SUCCESSFULLY")
print("================================")

print("Charts saved in:", OUTPUT_DIR)