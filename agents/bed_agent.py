import pandas as pd
import os
import numpy as np


FORECAST_FILE = (
    "data/forecasts/final_13_week_forecasts.csv"
)

RESOURCE_FILE = (
    "data/forecasts/weekly_resource_planning.csv"
)


class BedManagementAgent:

    def __init__(self):

        self.name = "Bed Management Agent"

        # Illustrative hospital capacity assumptions.
        # Replace with actual capacity data when available.

        self.hospital_capacity = {

            "PUNE_HOSPITAL_01": 25,

            "PUNE_HOSPITAL_02": 22,

            "PUNE_HOSPITAL_03": 18,

            "PUNE_HOSPITAL_04": 15

        }

    def analyze(self, hospital_id):

        if not os.path.exists(FORECAST_FILE):

            raise FileNotFoundError(FORECAST_FILE)

        if not os.path.exists(RESOURCE_FILE):

            raise FileNotFoundError(RESOURCE_FILE)

        forecasts = pd.read_csv(
            FORECAST_FILE
        )

        resources = pd.read_csv(
            RESOURCE_FILE
        )

        hospital_forecast = forecasts[
            (forecasts["hospital_id"] == hospital_id)
            & (forecasts["target"] == "admissions")
        ]

        hospital_resources = resources[
            resources["hospital_id"] == hospital_id
        ]

        if hospital_forecast.empty:

            return {
                "agent": self.name,
                "error": "Hospital not found"
            }

        if hospital_resources.empty:

            return {
                "agent": self.name,
                "error": "Resource data not found"
            }

        capacity = self.hospital_capacity.get(
            hospital_id
        )

        if capacity is None:

            return {
                "agent": self.name,
                "error": "Hospital capacity not configured"
            }

        average_stay = 3

        utilization_target = 0.85

        results = []

        for _, row in hospital_resources.iterrows():

            admissions = hospital_forecast[
                pd.to_datetime(
                    hospital_forecast["week_start"]
                ) == pd.to_datetime(row["week_start"])
            ]["forecast"]

            if admissions.empty:
                continue

            admissions = float(admissions.iloc[0])

            patient_days = (
                admissions * average_stay
            )

            required_beds = int(
                np.ceil(
                    patient_days
                    / (
                        7 * utilization_target
                    )
                )
            )

            available_planning_capacity = int(
                capacity * utilization_target
            )

            shortage = max(
                required_beds - available_planning_capacity,
                0
            )

            if shortage > 0:

                status = "CAPACITY SHORTAGE"

                recommendation = (
                    "Escalate for authorized capacity review."
                )

            elif required_beds >= (
                available_planning_capacity * 0.85
            ):

                status = "HIGH UTILIZATION"

                recommendation = (
                    "Review bed availability and admission planning."
                )

            else:

                status = "NORMAL"

                recommendation = (
                    "Current assumed capacity appears sufficient."
                )

            results.append({

                "hospital_id": hospital_id,

                "week_start": row["week_start"],

                "forecast_admissions": round(
                    admissions, 2
                ),

                "estimated_required_beds": required_beds,

                "assumed_total_bed_capacity": capacity,

                "planning_capacity_at_target_utilization":
                    available_planning_capacity,

                "estimated_shortage": shortage,

                "status": status,

                "recommendation": recommendation

            })

        return {

            "agent": self.name,

            "hospital_id": hospital_id,

            "results": results,

            "analysis_status": "Completed"

        }


if __name__ == "__main__":

    agent = BedManagementAgent()

    report = agent.analyze(
        "PUNE_HOSPITAL_01"
    )

    print("\nBED MANAGEMENT AGENT REPORT")

    print("Hospital:", report["hospital_id"])

    print("Status:", report["analysis_status"])

    for item in report["results"]:

        print("\n", item)