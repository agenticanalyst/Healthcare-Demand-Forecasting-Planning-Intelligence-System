import pandas as pd
import os


FORECAST_FILE = (
    "data/forecasts/final_13_week_forecasts.csv"
)


class DemandAgent:

    def __init__(self):

        self.name = "Demand Monitoring Agent"

    def analyze(self, hospital_id):

        if not os.path.exists(FORECAST_FILE):
            raise FileNotFoundError(FORECAST_FILE)

        df = pd.read_csv(FORECAST_FILE)

        hospital_data = df[
            df["hospital_id"] == hospital_id
        ]

        if hospital_data.empty:
            return {
                "agent": self.name,
                "error": "Hospital not found"
            }

        opd = hospital_data[
            hospital_data["target"] == "opd_visits"
        ]["forecast"].sum()

        admissions = hospital_data[
            hospital_data["target"] == "admissions"
        ]["forecast"].sum()

        labs = hospital_data[
            hospital_data["target"] == "lab_tests"
        ]["forecast"].sum()

        billing = hospital_data[
            hospital_data["target"] == "total_billing"
        ]["forecast"].sum()

        result = {

            "agent": self.name,

            "hospital_id": hospital_id,

            "forecast_opd": round(opd, 2),

            "forecast_admissions": round(
                admissions, 2
            ),

            "forecast_lab_tests": round(
                labs, 2
            ),

            "forecast_billing": round(
                billing, 2
            ),

            "status": "Analysis Completed"

        }

        return result


if __name__ == "__main__":

    agent = DemandAgent()

    result = agent.analyze(
        "PUNE_HOSPITAL_01"
    )

    print("\nDEMAND AGENT REPORT")

    print(result)