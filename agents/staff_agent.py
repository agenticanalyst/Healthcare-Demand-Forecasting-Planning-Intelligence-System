import pandas as pd
import os
import numpy as np


RESOURCE_FILE = (
    "data/forecasts/weekly_resource_planning.csv"
)


class StaffSchedulingAgent:

    def __init__(self):

        self.name = "Staff Scheduling Agent"

        # Illustrative staffing capacity assumptions.
        self.doctor_capacity = 25

        self.lab_technician_capacity = 40

        self.working_days = 6

        self.safety_buffer = 0.15

        self.hospital_staff = {

            "PUNE_HOSPITAL_01": {
                "doctors": 3,
                "lab_technicians": 4
            },

            "PUNE_HOSPITAL_02": {
                "doctors": 3,
                "lab_technicians": 3
            },

            "PUNE_HOSPITAL_03": {
                "doctors": 2,
                "lab_technicians": 2
            },

            "PUNE_HOSPITAL_04": {
                "doctors": 2,
                "lab_technicians": 2
            }

        }

    def analyze(self, hospital_id):

        if not os.path.exists(RESOURCE_FILE):

            raise FileNotFoundError(
                RESOURCE_FILE
            )

        df = pd.read_csv(
            RESOURCE_FILE
        )

        hospital_data = df[
            df["hospital_id"] == hospital_id
        ].copy()

        if hospital_data.empty:

            return {
                "agent": self.name,
                "error": "Hospital not found"
            }

        staff = self.hospital_staff.get(
            hospital_id
        )

        if staff is None:

            return {
                "agent": self.name,
                "error": "Staff configuration missing"
            }

        results = []

        for _, row in hospital_data.iterrows():

            opd = float(
                row["forecast_opd"]
            )

            lab_tests = float(
                row["forecast_lab_tests"]
            )

            # Doctor requirement

            daily_opd = (
                opd / self.working_days
            )

            required_doctors = int(
                np.ceil(
                    daily_opd
                    / self.doctor_capacity
                    * (1 + self.safety_buffer)
                )
            )

            # Lab technician requirement

            daily_lab = (
                lab_tests / self.working_days
            )

            required_technicians = int(
                np.ceil(
                    daily_lab
                    / self.lab_technician_capacity
                    * (1 + self.safety_buffer)
                )
            )

            doctor_shortage = max(
                required_doctors - staff["doctors"],
                0
            )

            technician_shortage = max(
                required_technicians - staff["lab_technicians"],
                0
            )

            if doctor_shortage > 0 or technician_shortage > 0:

                status = "STAFF SHORTAGE"

                recommendation = (
                    "Review staffing capacity and request "
                    "authorized shift adjustments."
                )

            else:

                status = "STAFF CAPACITY SUFFICIENT"

                recommendation = (
                    "Current assumed staffing capacity "
                    "appears sufficient."
                )

            results.append({

                "hospital_id": hospital_id,

                "week_start": row["week_start"],

                "forecast_opd": round(opd, 2),

                "forecast_lab_tests": round(
                    lab_tests, 2
                ),

                "required_doctors": required_doctors,

                "available_doctors": staff["doctors"],

                "doctor_shortage": doctor_shortage,

                "required_lab_technicians":
                    required_technicians,

                "available_lab_technicians":
                    staff["lab_technicians"],

                "technician_shortage":
                    technician_shortage,

                "status": status,

                "recommendation": recommendation

            })

        return {

            "agent": self.name,

            "hospital_id": hospital_id,

            "analysis_status": "Completed",

            "results": results

        }


if __name__ == "__main__":

    agent = StaffSchedulingAgent()

    report = agent.analyze(
        "PUNE_HOSPITAL_01"
    )

    print("\nSTAFF SCHEDULING AGENT REPORT")

    print("Hospital:", report["hospital_id"])

    print("Status:", report["analysis_status"])

    for item in report["results"]:

        print("\n", item)