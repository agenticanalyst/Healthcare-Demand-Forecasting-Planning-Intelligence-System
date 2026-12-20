import pandas as pd
import math
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent

RESOURCE_FILE = (
    BASE_DIR / "data" / "forecasts" / "weekly_resource_planning.csv"
)


class LabOperationsAgent:

    def __init__(self):

        self.tests_per_technician_per_day = 40
        self.working_days = 6
        self.safety_buffer = 0.15

        # Illustrative weekly lab capacity assumptions
        self.lab_capacity = {
            "PUNE_HOSPITAL_01": 4,
            "PUNE_HOSPITAL_02": 3,
            "PUNE_HOSPITAL_03": 2,
            "PUNE_HOSPITAL_04": 2
        }

    def analyze(self, hospital_id):

        df = pd.read_csv(RESOURCE_FILE)

        hospital_data = df[
            df["hospital_id"] == hospital_id
        ].copy()

        if hospital_data.empty:
            raise ValueError("Hospital ID not found.")

        available_technicians = self.lab_capacity.get(hospital_id)

        if available_technicians is None:
            raise ValueError("Lab capacity not configured for this hospital.")

        results = []

        for _, row in hospital_data.iterrows():

            weekly_tests = float(row["forecast_lab_tests"])

            daily_tests = weekly_tests / self.working_days

            required_technicians = math.ceil(
                (daily_tests * (1 + self.safety_buffer))
                / self.tests_per_technician_per_day
            )

            shortage = max(
                0,
                required_technicians - available_technicians
            )

            if shortage > 0:
                status = "LAB CAPACITY SHORTAGE"
                recommendation = (
                    f"Arrange {shortage} additional lab technician(s) "
                    "or consider approved workload redistribution."
                )

            elif daily_tests > self.tests_per_technician_per_day * available_technicians:
                status = "HIGH LAB WORKLOAD"
                recommendation = (
                    "Lab workload is approaching capacity. "
                    "Monitor daily demand and shift allocation."
                )

            else:
                status = "LAB CAPACITY SUFFICIENT"
                recommendation = (
                    "Available assumed lab capacity is sufficient."
                )

            results.append({
                "hospital_id": hospital_id,
                "week_start": row["week_start"],
                "forecast_lab_tests": round(weekly_tests, 2),
                "daily_lab_tests": round(daily_tests, 2),
                "required_technicians": required_technicians,
                "available_technicians": available_technicians,
                "technician_shortage": shortage,
                "status": status,
                "recommendation": recommendation
            })

        return pd.DataFrame(results)


if __name__ == "__main__":

    agent = LabOperationsAgent()

    report = agent.analyze("PUNE_HOSPITAL_01")

    print("\nLAB OPERATIONS AGENT REPORT")
    print("Hospital: PUNE_HOSPITAL_01")
    print("Status: Analysis Completed\n")

    print(report.to_string(index=False))