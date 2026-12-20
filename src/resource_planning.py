import os
import numpy as np
import pandas as pd


# =====================================================
# 1. CONFIGURATION
# =====================================================

FORECAST_FILE = (
    "data/forecasts/final_13_week_forecasts.csv"
)

OUTPUT_DIR = "data/forecasts"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Planning assumptions (illustrative, not actual capacity)

BEDS_PER_ADMISSION = 1.0

AVERAGE_LENGTH_OF_STAY = 3.0

BED_UTILIZATION_TARGET = 0.85

OPD_VISITS_PER_DOCTOR_PER_DAY = 25

WORKING_DAYS_PER_WEEK = 6

LAB_TESTS_PER_TECHNICIAN_PER_DAY = 40

SAFETY_STAFF_BUFFER = 0.15


# =====================================================
# 2. LOAD FORECASTS
# =====================================================

def load_forecasts():

    print("\nLOADING FINAL FORECASTS")

    if not os.path.exists(FORECAST_FILE):

        raise FileNotFoundError(
            FORECAST_FILE
        )

    df = pd.read_csv(FORECAST_FILE)

    df["week_start"] = pd.to_datetime(
        df["week_start"]
    )

    print("Forecast Records:", len(df))

    return df


# =====================================================
# 3. PIVOT FORECAST DATA
# =====================================================

def prepare_weekly_data(df):

    weekly = df.pivot_table(

        index=[
            "hospital_id",
            "week_start"
        ],

        columns="target",

        values="forecast"

    ).reset_index()

    weekly.columns.name = None

    return weekly


# =====================================================
# 4. RESOURCE CALCULATIONS
# =====================================================

def calculate_resources(weekly):

    results = []

    for _, row in weekly.iterrows():

        hospital = row["hospital_id"]

        week = row["week_start"]

        opd = row["opd_visits"]

        admissions = row["admissions"]

        lab_tests = row["lab_tests"]

        billing = row["total_billing"]

        # ---------------------------------------------
        # BED PLANNING
        # ---------------------------------------------

        expected_patient_days = (
            admissions
            * AVERAGE_LENGTH_OF_STAY
        )

        required_beds = np.ceil(
            expected_patient_days
            / (
                WORKING_DAYS_PER_WEEK
                * BED_UTILIZATION_TARGET
            )
        )

        # ---------------------------------------------
        # DOCTOR PLANNING
        # ---------------------------------------------

        daily_opd = (
            opd / WORKING_DAYS_PER_WEEK
        )

        required_doctors = np.ceil(
            daily_opd
            / OPD_VISITS_PER_DOCTOR_PER_DAY
            * (1 + SAFETY_STAFF_BUFFER)
        )

        # ---------------------------------------------
        # LAB TECHNICIAN PLANNING
        # ---------------------------------------------

        daily_lab_tests = (
            lab_tests / WORKING_DAYS_PER_WEEK
        )

        required_lab_technicians = np.ceil(
            daily_lab_tests
            / LAB_TESTS_PER_TECHNICIAN_PER_DAY
            * (1 + SAFETY_STAFF_BUFFER)
        )

        # ---------------------------------------------
        # REVENUE PLANNING
        # ---------------------------------------------

        weekly_revenue = billing

        # ---------------------------------------------
        # DEMAND CLASSIFICATION
        # ---------------------------------------------

        if opd > 250:

            demand_level = "HIGH"

        elif opd > 150:

            demand_level = "MEDIUM"

        else:

            demand_level = "LOW"

        # ---------------------------------------------
        # SAVE RECORD
        # ---------------------------------------------

        results.append({

            "hospital_id": hospital,

            "week_start": week,

            "forecast_opd": round(opd, 2),

            "forecast_admissions": round(
                admissions, 2
            ),

            "forecast_lab_tests": round(
                lab_tests, 2
            ),

            "forecast_billing": round(
                billing, 2
            ),

            "estimated_patient_days": round(
                expected_patient_days, 2
            ),

            "estimated_beds_required": int(
                required_beds
            ),

            "estimated_doctors_required": int(
                required_doctors
            ),

            "estimated_lab_technicians": int(
                required_lab_technicians
            ),

            "demand_level": demand_level

        })

    return pd.DataFrame(results)


# =====================================================
# 5. CREATE ALERTS
# =====================================================

def generate_alerts(planning):

    alerts = []

    for _, row in planning.iterrows():

        if row["demand_level"] == "HIGH":

            alerts.append({

                "hospital_id": row["hospital_id"],

                "week_start": row["week_start"],

                "alert_type": "HIGH OPD DEMAND",

                "severity": "HIGH",

                "recommendation":
                "Review OPD staffing and appointment capacity."

            })

        if row["estimated_beds_required"] >= 20:

            alerts.append({

                "hospital_id": row["hospital_id"],

                "week_start": row["week_start"],

                "alert_type": "BED CAPACITY REVIEW",

                "severity": "MEDIUM",

                "recommendation":
                "Review available beds and expected admissions."

            })

        if row["estimated_lab_technicians"] >= 5:

            alerts.append({

                "hospital_id": row["hospital_id"],

                "week_start": row["week_start"],

                "alert_type": "LAB WORKLOAD",

                "severity": "MEDIUM",

                "recommendation":
                "Review laboratory workload and technician shifts."

            })

    return pd.DataFrame(alerts)


# =====================================================
# 6. HOSPITAL SUMMARY
# =====================================================

def generate_hospital_summary(planning):

    summary = (

        planning.groupby("hospital_id")

        .agg({

            "forecast_opd": "sum",

            "forecast_admissions": "sum",

            "forecast_lab_tests": "sum",

            "forecast_billing": "sum",

            "estimated_beds_required": "max",

            "estimated_doctors_required": "max",

            "estimated_lab_technicians": "max"

        })

        .reset_index()

    )

    summary = summary.rename({

        "estimated_beds_required":
        "peak_estimated_beds",

        "estimated_doctors_required":
        "peak_estimated_doctors",

        "estimated_lab_technicians":
        "peak_estimated_lab_technicians"

    }, axis=1)

    return summary


# =====================================================
# 7. SAVE OUTPUTS
# =====================================================

def save_outputs(planning, alerts, summary):

    outputs = {

        "weekly_resource_planning.csv":
        planning,

        "resource_alerts.csv":
        alerts,

        "hospital_resource_summary.csv":
        summary

    }

    for filename, dataframe in outputs.items():

        path = os.path.join(
            OUTPUT_DIR,
            filename
        )

        dataframe.to_csv(
            path,
            index=False
        )

        print("Saved:", path)


# =====================================================
# 8. MAIN
# =====================================================

def main():

    print("\n======================================")

    print("HEALTHCARE RESOURCE PLANNING ENGINE")

    print("======================================")

    forecasts = load_forecasts()

    weekly = prepare_weekly_data(
        forecasts
    )

    planning = calculate_resources(
        weekly
    )

    alerts = generate_alerts(
        planning
    )

    summary = generate_hospital_summary(
        planning
    )

    save_outputs(
        planning,
        alerts,
        summary
    )

    print("\nHOSPITAL RESOURCE SUMMARY")

    print(
        summary.round(2).to_string(index=False)
    )

    print("\nTOTAL PLANNING RECORDS:", len(planning))

    print("TOTAL ALERTS:", len(alerts))

    print("\nRESOURCE PLANNING COMPLETED")


if __name__ == "__main__":

    main()