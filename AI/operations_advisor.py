import json
import ollama
import pandas as pd

from agents.demand_agent import DemandAgent
from agents.bed_agent import BedManagementAgent
from agents.staff_agent import StaffSchedulingAgent
from agents.lab_agent import LabOperationsAgent


class OperationsAdvisor:
    """Collect agent reports and create a Python-verified operations report."""

    def __init__(self, model="llama3.2:1b"):
        self.model = model

    def collect_reports(self, hospital_id):
        print("\nCOLLECTING AGENT REPORTS...")
        agents = {
            "demand": DemandAgent(),
            "bed": BedManagementAgent(),
            "staff": StaffSchedulingAgent(),
            "lab": LabOperationsAgent(),
        }
        reports = {}
        for name, agent in agents.items():
            try:
                result = agent.analyze(hospital_id)
                if isinstance(result, pd.DataFrame):
                    result = {"results": result.to_dict(orient="records")}
                reports[name] = result
                print(f"{name.upper()} AGENT: SUCCESS")
            except Exception as error:
                reports[name] = {"error": str(error)}
                print(f"{name.upper()} AGENT: FAILED - {error}")
        return reports

    @staticmethod
    def _results_dataframe(report):
        if isinstance(report, pd.DataFrame):
            return report.copy()
        if isinstance(report, dict):
            if report.get("error"):
                return pd.DataFrame()
            rows = report.get("results", [])
            return pd.DataFrame(rows if isinstance(rows, list) else [])
        if isinstance(report, list):
            return pd.DataFrame(report)
        return pd.DataFrame()

    @staticmethod
    def _max_value(df, column):
        if column not in df.columns or df.empty:
            return None
        values = pd.to_numeric(df[column], errors="coerce").dropna()
        return int(values.max()) if not values.empty else None

    @staticmethod
    def _count_positive(df, column):
        if column not in df.columns or df.empty:
            return None
        values = pd.to_numeric(df[column], errors="coerce").fillna(0)
        return int((values > 0).sum())

    def build_verified_summary(self, reports):
        demand = reports.get("demand", {})
        if not isinstance(demand, dict):
            demand = {}
        bed_df = self._results_dataframe(reports.get("bed", {}))
        staff_df = self._results_dataframe(reports.get("staff", {}))
        lab_df = self._results_dataframe(reports.get("lab", {}))

        summary = {
            "hospital_id": demand.get("hospital_id", "UNKNOWN"),
            "forecast": {
                "opd_visits_13_weeks": demand.get("forecast_opd"),
                "admissions_13_weeks": demand.get("forecast_admissions"),
                "lab_tests_13_weeks": demand.get("forecast_lab_tests"),
                "billing_13_weeks": demand.get("forecast_billing"),
            },
            "forecast_period": "13 weeks",
            "bed_planning": {},
            "staff_planning": {},
            "lab_planning": {},
            "agent_status": {
                name: "FAILED" if isinstance(result, dict) and result.get("error") else "SUCCESS"
                for name, result in reports.items()
            },
            "limitations": [
                "Dataset contains synthetic hospital data.",
                "Bed capacities and staffing figures are assumed planning inputs.",
                "Forecast values are estimates, not actual hospital demand.",
                "13-week demand values are totals, not weekly values.",
                "Human review is required before operational decisions.",
            ],
        }

        if not bed_df.empty and {
            "assumed_total_bed_capacity", "estimated_required_beds", "estimated_shortage"
        }.issubset(bed_df.columns):
            summary["bed_planning"] = {
                "assumed_total_bed_capacity": self._max_value(bed_df, "assumed_total_bed_capacity"),
                "maximum_estimated_required_beds": self._max_value(bed_df, "estimated_required_beds"),
                "maximum_estimated_bed_shortage": self._max_value(bed_df, "estimated_shortage"),
                "weeks_with_shortage": self._count_positive(bed_df, "estimated_shortage"),
            }

        staff_columns = {
            "required_doctors", "available_doctors", "doctor_shortage",
            "required_lab_technicians", "available_lab_technicians", "technician_shortage",
        }
        if not staff_df.empty and staff_columns.issubset(staff_df.columns):
            summary["staff_planning"] = {
                "maximum_required_doctors": self._max_value(staff_df, "required_doctors"),
                "available_doctors": self._max_value(staff_df, "available_doctors"),
                "maximum_doctor_shortage": self._max_value(staff_df, "doctor_shortage"),
                "maximum_required_lab_technicians": self._max_value(staff_df, "required_lab_technicians"),
                "available_lab_technicians": self._max_value(staff_df, "available_lab_technicians"),
                "maximum_technician_shortage": self._max_value(staff_df, "technician_shortage"),
                "weeks_with_doctor_shortage": self._count_positive(staff_df, "doctor_shortage"),
                "weeks_with_technician_shortage": self._count_positive(staff_df, "technician_shortage"),
            }

        lab_columns = {
            "forecast_lab_tests", "daily_lab_tests", "required_technicians",
            "available_technicians", "technician_shortage",
        }
        if not lab_df.empty and lab_columns.issubset(lab_df.columns):
            summary["lab_planning"] = {
                "peak_weekly_tests": self._max_value(lab_df, "forecast_lab_tests"),
                "peak_daily_tests": self._max_value(lab_df, "daily_lab_tests"),
                "maximum_required_technicians": self._max_value(lab_df, "required_technicians"),
                "available_technicians": self._max_value(lab_df, "available_technicians"),
                "maximum_technician_shortage": self._max_value(lab_df, "technician_shortage"),
                "weeks_with_technician_shortage": self._count_positive(lab_df, "technician_shortage"),
            }
        return summary

    @staticmethod
    def _fmt(value, prefix=""):
        if value is None:
            return "Unavailable"
        if isinstance(value, (int, float)):
            return f"{prefix}{value:,.2f}" if isinstance(value, float) and not value.is_integer() else f"{prefix}{value:,.0f}"
        return str(value)

    def create_verified_report(self, data):
        """Build all factual statements in Python so the LLM cannot corrupt metrics."""
        f = data["forecast"]
        b = data["bed_planning"]
        s = data["staff_planning"]
        l = data["lab_planning"]
        lines = [
            "=" * 68,
            "HOSPITALOPS AI | OPERATIONS INTELLIGENCE REPORT",
            "=" * 68,
            f"Hospital: {data['hospital_id']}",
            "Forecast horizon: 13 weeks",
            "",
            "1. EXECUTIVE SUMMARY",
            f"Forecast demand: {self._fmt(f.get('opd_visits_13_weeks'))} OPD visits, "
            f"{self._fmt(f.get('admissions_13_weeks'))} admissions and "
            f"{self._fmt(f.get('lab_tests_13_weeks'))} laboratory tests across the full 13-week period.",
            f"Forecast billing: {self._fmt(f.get('billing_13_weeks'), 'INR ')} for the full 13-week period.",
            "",
            "2. BED CAPACITY",
        ]
        if b:
            lines += [
                f"Assumed total bed capacity: {self._fmt(b.get('assumed_total_bed_capacity'))} beds.",
                f"Maximum estimated bed requirement: {self._fmt(b.get('maximum_estimated_required_beds'))} beds.",
                f"Maximum estimated bed shortage: {self._fmt(b.get('maximum_estimated_bed_shortage'))} beds.",
                f"Weeks with a bed shortage: {self._fmt(b.get('weeks_with_shortage'))}.",
            ]
        else:
            lines.append("Bed planning results are unavailable.")
        lines += ["", "3. STAFF PLANNING"]
        if s:
            lines += [
                f"Maximum required doctors: {self._fmt(s.get('maximum_required_doctors'))}; "
                f"available doctors (reported): {self._fmt(s.get('available_doctors'))}.",
                f"Maximum doctor shortage: {self._fmt(s.get('maximum_doctor_shortage'))}; "
                f"weeks with shortage: {self._fmt(s.get('weeks_with_doctor_shortage'))}.",
                f"Maximum required lab technicians: {self._fmt(s.get('maximum_required_lab_technicians'))}; "
                f"available lab technicians (reported): {self._fmt(s.get('available_lab_technicians'))}.",
                f"Maximum technician shortage: {self._fmt(s.get('maximum_technician_shortage'))}; "
                f"weeks with shortage: {self._fmt(s.get('weeks_with_technician_shortage'))}.",
            ]
        else:
            lines.append("Staff planning results are unavailable.")
        lines += ["", "4. LABORATORY WORKLOAD"]
        if l:
            lines += [
                f"Peak weekly laboratory workload: {self._fmt(l.get('peak_weekly_tests'))} tests.",
                f"Peak daily laboratory workload: {self._fmt(l.get('peak_daily_tests'))} tests.",
                f"Maximum required technicians: {self._fmt(l.get('maximum_required_technicians'))}; "
                f"available technicians (reported): {self._fmt(l.get('available_technicians'))}.",
                f"Maximum laboratory technician shortage: {self._fmt(l.get('maximum_technician_shortage'))}; "
                f"weeks with shortage: {self._fmt(l.get('weeks_with_technician_shortage'))}.",
            ]
        else:
            lines.append("Laboratory planning results are unavailable.")

        shortage_values = [
            b.get("weeks_with_shortage"), s.get("weeks_with_doctor_shortage"),
            s.get("weeks_with_technician_shortage"), l.get("weeks_with_technician_shortage"),
        ]
        known_shortages = [x for x in shortage_values if isinstance(x, (int, float))]
        lines += ["", "5. PYTHON-GENERATED OPERATIONAL OBSERVATION"]
        if len(known_shortages) == 4 and all(x == 0 for x in known_shortages):
            lines.append("No bed, doctor or laboratory technician shortages were identified in the supplied agent results.")
            lines.append("Continue routine monitoring and validate assumptions against actual operational data.")
        elif any(x > 0 for x in known_shortages):
            lines.append("One or more resource-shortage indicators were identified. Review the affected weekly agent records.")
            lines.append("Escalate for human review; this report does not authorize staffing or capacity changes.")
        else:
            lines.append("A complete resource assessment is unavailable because one or more agent sections are missing.")
        lines += [
            "", "6. DATA LIMITATIONS",
            "The dataset is synthetic and does not represent real patient or hospital records.",
            "Bed capacities and staffing figures are assumed planning inputs, not verified live capacity.",
            "Forecasts are estimates. Forecast totals refer to the full 13-week period unless explicitly labelled peak weekly/daily workload.",
            "This tool is for educational/planning demonstration only, not clinical decision-making.",
            "Human review and validation are required before any operational action.",
            "=" * 68,
        ]
        return "\n".join(lines)

    def generate_ai_commentary(self, verified):
        """Ask the small local model for qualitative commentary, not factual metrics."""
        prompt = f"""
You are writing a concise professional commentary for an educational hospital operations analytics demo.

Verified data (the only source of truth):
{json.dumps(verified, indent=2)}

Write only these two short sections:
OPERATIONAL INTERPRETATION
NEXT REVIEW POINTS

Strict rules:
- Do not repeat or write ANY numbers, percentages, dates, money amounts, or quantities.
- Do not invent shortages, risks, policies, staffing levels, capacities, or hospital facts.
- If all reported shortage counts are zero, say only that the supplied estimates show no identified resource shortage and recommend routine monitoring.
- If any section is missing, explicitly say that section needs review; do not guess.
- Mention that the dataset and resource assumptions are synthetic/illustrative.
- Do not use the phrase "bed shortage of doctors" or mix resource categories.
- Do not give clinical advice or claim that actions have been performed.
- Keep the response under 100 words, clear and professional.
"""
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": "You are a cautious report editor. Follow the requested format exactly. Never add unsupported facts."},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0, "num_predict": 140},
        )
        return response["message"]["content"].strip()

    def generate_recommendations(self, hospital_id):
        reports = self.collect_reports(hospital_id)
        verified = self.build_verified_summary(reports)
        return verified, self.create_verified_report(verified)


if __name__ == "__main__":
    advisor = OperationsAdvisor()
    hospital_id = "PUNE_HOSPITAL_01"
    verified, report = advisor.generate_recommendations(hospital_id)

    print("\n" + report)
    print("\nGENERATING AI COMMENTARY...")
    try:
        commentary = advisor.generate_ai_commentary(verified)
    except Exception as error:
        commentary = f"AI commentary unavailable: {error}"

    print("\n" + "=" * 68)
    print("LOCAL LLAMA COMMENTARY (NON-AUTHORITATIVE)")
    print("=" * 68)
    print(commentary)
    print("\nPYTHON-GENERATED METRICS AND OBSERVATIONS ARE AUTHORITATIVE.")
    print("HUMAN REVIEW REQUIRED BEFORE OPERATIONAL ACTIONS.")
