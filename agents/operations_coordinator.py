from agents.demand_agent import DemandAgent
from agents.bed_agent import BedManagementAgent
from agents.staff_agent import StaffSchedulingAgent
from agents.lab_agent import LabOperationsAgent


class OperationsCoordinator:

    def __init__(self):

        self.demand_agent = DemandAgent()
        self.bed_agent = BedManagementAgent()
        self.staff_agent = StaffSchedulingAgent()
        self.lab_agent = LabOperationsAgent()

    def run(self, hospital_id):

        print("\n" + "=" * 60)
        print("HOSPITAL OPERATIONS AI COORDINATOR")
        print("=" * 60)

        print(f"\nHospital: {hospital_id}")

        reports = {}

        # ---------------------------------
        # 1. DEMAND AGENT
        # ---------------------------------

        print("\nRunning Demand Agent...")

        try:
            reports["demand"] = self.demand_agent.analyze(hospital_id)
            print("Demand: SUCCESS")

        except Exception as error:
            reports["demand"] = {"error": str(error)}
            print("Demand: FAILED", error)

        # ---------------------------------
        # 2. BED MANAGEMENT AGENT
        # ---------------------------------

        print("\nRunning Bed Management Agent...")

        try:
            reports["bed"] = self.bed_agent.analyze(hospital_id)
            print("Bed Management: SUCCESS")

        except Exception as error:
            reports["bed"] = {"error": str(error)}
            print("Bed Management: FAILED", error)

        # ---------------------------------
        # 3. STAFF SCHEDULING AGENT
        # ---------------------------------

        print("\nRunning Staff Scheduling Agent...")

        try:
            reports["staff"] = self.staff_agent.analyze(hospital_id)
            print("Staff Scheduling: SUCCESS")

        except Exception as error:
            reports["staff"] = {"error": str(error)}
            print("Staff Scheduling: FAILED", error)

        # ---------------------------------
        # 4. LAB OPERATIONS AGENT
        # ---------------------------------

        print("\nRunning Lab Operations Agent...")

        try:
            reports["lab"] = self.lab_agent.analyze(hospital_id)
            print("Lab Operations: SUCCESS")

        except Exception as error:
            reports["lab"] = {"error": str(error)}
            print("Lab Operations: FAILED", error)

        # ---------------------------------
        # CENTRAL OPERATIONS SUMMARY
        # ---------------------------------

        self.display_summary(reports)

        return reports

    # ---------------------------------
    # DISPLAY CENTRAL REPORT
    # ---------------------------------

    def display_summary(self, reports):

        print("\n" + "=" * 60)
        print("CENTRAL OPERATIONS SUMMARY")
        print("=" * 60)

        for agent_name, report in reports.items():

            print("\n" + "-" * 60)
            print(agent_name.upper())
            print("-" * 60)

            if isinstance(report, dict):

                for key, value in report.items():

                    if key == "results" and isinstance(value, list):

                        print(f"\nTotal Records: {len(value)}")

                        for row in value:
                            print(row)

                    else:
                        print(f"{key}: {value}")

            else:
                print(report)

        # ---------------------------------
        # FINAL STATUS
        # ---------------------------------

        successful_agents = sum(
            1 for report in reports.values()
            if not (
                isinstance(report, dict)
                and "error" in report
            )
        )

        failed_agents = len(reports) - successful_agents

        print("\n" + "=" * 60)
        print("FINAL COORDINATOR STATUS")
        print("=" * 60)

        print(f"Successful Agents: {successful_agents}")
        print(f"Failed Agents: {failed_agents}")

        if failed_agents == 0:
            print("Status: ALL AGENTS COMPLETED")
        else:
            print("Status: PARTIAL EXECUTION")

        print("\nNote: Recommendations are planning estimates.")
        print("Human review is required before operational decisions.")

        print("=" * 60)


# ---------------------------------
# MAIN EXECUTION
# ---------------------------------

if __name__ == "__main__":

    coordinator = OperationsCoordinator()

    hospital_id = "PUNE_HOSPITAL_01"

    reports = coordinator.run(hospital_id)