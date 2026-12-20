import os
import numpy as np
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

np.random.seed(42)

TOTAL_RECORDS = 100_000

START_DATE = "2024-01-01"
END_DATE = "2026-12-13"

OUTPUT_PATH = "data/raw/healthcare_data.csv"

os.makedirs("data/raw", exist_ok=True)

print("\nStarting Healthcare Dataset Generation...")

# ==========================================
# 2. HOSPITAL INFORMATION
# ==========================================

hospitals = [
    "PUNE_HOSPITAL_01",
    "PUNE_HOSPITAL_02",
    "PUNE_HOSPITAL_03",
    "PUNE_HOSPITAL_04"
]

hospital_weights = [0.35, 0.30, 0.20, 0.15]

# ==========================================
# 3. DATE GENERATION
# ==========================================

dates = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="D"
)

# Weekly pattern
weekday_effect = np.array([
    0.65, 1.12, 1.15, 1.12, 1.08, 1.05, 0.78
])

weights = weekday_effect[dates.day_of_week]

# Dengue seasonal effect
dengue_season = dates.month.isin([6, 7, 8, 9])

weights *= np.where(
    dengue_season,
    1.55,
    1.0
)

# Gradual growth
trend = np.linspace(1.0, 1.15, len(dates))

weights *= trend

# Illustrative holiday dates
holidays = pd.to_datetime([
    "2024-03-25",
    "2024-11-01",
    "2025-03-14",
    "2025-10-20",
    "2026-03-04",
    "2026-11-08"
])

holiday_mask = dates.isin(holidays)

weights *= np.where(
    holiday_mask,
    0.65,
    1.0
)

# Normalize date probabilities
probabilities = weights / weights.sum()

# Sample visit dates
visit_dates = pd.to_datetime(
    np.random.choice(
        dates.to_numpy(),
        size=TOTAL_RECORDS,
        p=probabilities
    )
)

print("Visit dates generated.")

# ==========================================
# 4. HOSPITAL ASSIGNMENT
# ==========================================

hospital_ids = np.random.choice(
    hospitals,
    size=TOTAL_RECORDS,
    p=hospital_weights
)

# ==========================================
# 5. DIAGNOSIS GENERATION
# ==========================================

diagnoses = [
    "Fever and viral infection",
    "Dengue suspected",
    "Dengue fever",
    "Malaria symptoms",
    "Respiratory infection",
    "Seasonal flu",
    "Diabetes follow-up",
    "Hypertension",
    "Stomach infection",
    "General health checkup",
    "Typhoid suspected",
    "Body pain and weakness"
]

is_dengue_season = visit_dates.month.isin([6, 7, 8, 9])

diagnosis = np.empty(
    TOTAL_RECORDS,
    dtype=object
)

normal_indices = np.where(~is_dengue_season)[0]
season_indices = np.where(is_dengue_season)[0]

normal_weights = np.array([
    0.20, 0.025, 0.015, 0.04,
    0.13, 0.12, 0.11, 0.10,
    0.08, 0.07, 0.05, 0.04
], dtype=float)

season_weights = np.array([
    0.14, 0.12, 0.10, 0.09,
    0.10, 0.08, 0.08, 0.07,
    0.06, 0.05, 0.07, 0.045
], dtype=float)

# IMPORTANT: Normalize probabilities
normal_weights /= normal_weights.sum()
season_weights /= season_weights.sum()

diagnosis[normal_indices] = np.random.choice(
    diagnoses,
    size=len(normal_indices),
    p=normal_weights
)

diagnosis[season_indices] = np.random.choice(
    diagnoses,
    size=len(season_indices),
    p=season_weights
)

# ==========================================
# 6. PATIENT AGE AND DOB
# ==========================================

ages = np.random.randint(
    1,
    90,
    size=TOTAL_RECORDS
)

birth_dates = (
    visit_dates
    - pd.to_timedelta(
        ages * 365.25,
        unit="D"
    )
)

# ==========================================
# 7. OPD VISITS AND ADMISSIONS
# ==========================================

opd_visits = np.ones(
    TOTAL_RECORDS,
    dtype=int
)

admission_probability = np.full(
    TOTAL_RECORDS,
    0.12
)

dengue_mask = np.isin(
    diagnosis,
    ["Dengue suspected", "Dengue fever"]
)

admission_probability[dengue_mask] = 0.35

admissions = np.random.binomial(
    1,
    admission_probability
)

# ==========================================
# 8. LAB TESTS
# ==========================================

lab_tests = np.random.poisson(
    lam=2.2,
    size=TOTAL_RECORDS
)

lab_tests[dengue_mask] += np.random.randint(
    1,
    5,
    size=dengue_mask.sum()
)

# ==========================================
# 9. BILLING
# ==========================================

billing_amount = np.random.gamma(
    shape=2.5,
    scale=850,
    size=TOTAL_RECORDS
)

billing_amount += admissions * np.random.uniform(
    2000,
    12000,
    size=TOTAL_RECORDS
)

# Dengue season billing effect
billing_amount[dengue_mask] *= 1.10

# ==========================================
# 10. DISCHARGE DATES
# ==========================================

length_of_stay = np.random.randint(
    1,
    15,
    size=TOTAL_RECORDS
)

discharge_dates = (
    visit_dates
    + pd.to_timedelta(
        length_of_stay,
        unit="D"
    )
)

# ==========================================
# 11. MISSING VALUES
# ==========================================

missing_dob = (
    np.random.rand(TOTAL_RECORDS) < 0.08
)

missing_discharge = (
    np.random.rand(TOTAL_RECORDS) < 0.20
)

missing_billing = (
    np.random.rand(TOTAL_RECORDS) < 0.03
)

birth_dates = pd.Series(
    birth_dates
).mask(missing_dob)

discharge_dates = pd.Series(
    discharge_dates
).mask(missing_discharge)

billing_amount[missing_billing] = np.nan

# ==========================================
# 12. BILLING OUTLIERS
# ==========================================

outlier_indices = np.random.choice(
    TOTAL_RECORDS,
    size=int(TOTAL_RECORDS * 0.005),
    replace=False
)

billing_amount[outlier_indices] *= 8

# ==========================================
# 13. CREATE DATAFRAME
# ==========================================

df = pd.DataFrame({

    "patient_id": [
        f"PAT_{i:07d}"
        for i in range(TOTAL_RECORDS)
    ],

    "hospital_id": hospital_ids,

    "visit_date": visit_dates,

    "date_of_birth": birth_dates,

    "diagnosis": diagnosis,

    "opd_visits": opd_visits,

    "admissions": admissions,

    "lab_tests": lab_tests,

    "billing_amount": billing_amount,

    "discharge_date": discharge_dates

})

# ==========================================
# 14. SHUFFLE DATA
# ==========================================

df = df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# ==========================================
# 15. SAVE DATASET
# ==========================================

df.to_csv(
    OUTPUT_PATH,
    index=False
)

# ==========================================
# 16. GENERATION REPORT
# ==========================================

print("\n===================================")
print("HEALTHCARE DATASET GENERATED")
print("===================================")

print("Total Records:", len(df))

print(
    "Total Hospitals:",
    df["hospital_id"].nunique()
)

print(
    "Date Range:",
    df["visit_date"].min(),
    "to",
    df["visit_date"].max()
)

print("\nHospital Distribution:")

print(
    df["hospital_id"].value_counts()
)

print("\nDiagnosis Distribution:")

print(
    df["diagnosis"].value_counts()
)

print("\nMissing Values:")

print(
    df.isnull().sum()
)

print("\nDataset Shape:", df.shape)

print("\nSaved Location:", OUTPUT_PATH)

print("\nDATA GENERATION COMPLETED SUCCESSFULLY!")
