import pandas as pd

from agents.demand_agent import DemandAgent
from agents.bed_agent import BedManagementAgent
from agents.staff_agent import StaffSchedulingAgent
from agents.lab_agent import LabOperationsAgent

from Rag.retrieval.semantic_retriever import SemanticRetriever
from Rag.generation.rag_generator import RAGGenerator


class AgenticOperationsAssistant:

    def __init__(self):

        print("\nInitializing HospitalOps AI...")

        self.demand_agent = DemandAgent()
        self.bed_agent = BedManagementAgent()
        self.staff_agent = StaffSchedulingAgent()
        self.lab_agent = LabOperationsAgent()

        self.retriever = SemanticRetriever(
            top_k=3,
            similarity_threshold=0.30
        )

        self.generator = RAGGenerator()

        print("HospitalOps AI initialized successfully.")

    # ==================================================
    # STEP 1: INTENT ROUTING
    # ==================================================

    def identify_agents(self, question):

        query = question.lower()

        selected = []

        # Specific laboratory intent first.
        lab_keywords = [
            "laboratory",
            "lab workload",
            "lab tests",
            "lab test",
            "laboratory workload",
            "technician requirement",
            "lab technician",
            "testing capacity"
        ]

        # Staff-specific intent.
        staff_keywords = [
            "staff scheduling",
            "staff availability",
            "staff shortage",
            "doctor requirement",
            "doctor availability",
            "workforce",
            "shift planning",
            "staff capacity"
        ]

        # Bed-specific intent.
        bed_keywords = [
            "bed capacity",
            "bed availability",
            "bed shortage",
            "bed occupancy",
            "required beds",
            "bed management"
        ]

        # Demand-specific intent.
        demand_keywords = [
            "demand forecast",
            "demand forecasting",
            "forecast demand",
            "opd forecast",
            "opd visits",
            "admission forecast",
            "billing forecast",
            "patient demand"
        ]

        # Multi-agent operational questions.
        if any(term in query for term in demand_keywords):
            selected.append("demand")

        if any(term in query for term in bed_keywords):
            selected.append("bed")

        # Lab-specific questions should not automatically
        # trigger the Staff Agent.
        is_lab_query = any(
            term in query for term in lab_keywords
        )

        if is_lab_query:
            selected.append("lab")

        elif any(term in query for term in staff_keywords):
            selected.append("staff")

        # Explicit combined staff + lab query.
        combined_staff_lab = (
            ("staff" in query or "staffing" in query)
            and is_lab_query
        )

        if combined_staff_lab and "staff" not in selected:
            selected.append("staff")

        return selected

    # ==================================================
    # STEP 2: EXECUTE AGENTS
    # ==================================================

    def execute_agents(self, hospital_id, selected_agents):

        reports = {}

        agent_map = {
            "demand": self.demand_agent,
            "bed": self.bed_agent,
            "staff": self.staff_agent,
            "lab": self.lab_agent
        }

        for name in selected_agents:

            print(f"\nExecuting {name.upper()} Agent...")

            try:

                result = agent_map[name].analyze(
                    hospital_id
                )

                if isinstance(result, pd.DataFrame):

                    result = result.to_dict(
                        orient="records"
                    )

                reports[name] = {
                    "status": "SUCCESS",
                    "data": result
                }

                print(f"{name.upper()} Agent: SUCCESS")

            except Exception as error:

                reports[name] = {
                    "status": "FAILED",
                    "error": str(error)
                }

                print(f"{name.upper()} Agent: FAILED")
                print(error)

        return reports

    # ==================================================
    # STEP 3: RAG RETRIEVAL
    # ==================================================

    def retrieve_sop(self, question):

        print("\nSearching Hospital Knowledge Base...")

        try:

            documents = self.retriever.retrieve(
                question
            )

            if not documents:

                return {
                    "answer": (
                        "No relevant SOP information "
                        "was found in the knowledge base."
                    ),
                    "sources": [],
                    "generation_method": "No retrieval"
                }

            result = self.generator.generate_answer(
                question,
                documents
            )

            return result

        except Exception as error:

            print("\nRAG error:", error)

            return {
                "answer": (
                    "SOP retrieval could not be completed."
                ),
                "sources": [],
                "generation_method": "Retrieval error"
            }

    # ==================================================
    # STEP 4: DISPLAY AGENT RESULTS
    # ==================================================

    def display_agent_reports(self, reports):

        print("\n" + "=" * 65)
        print("OPERATIONAL INTELLIGENCE REPORT")
        print("=" * 65)

        for name, report in reports.items():

            print("\n" + "-" * 60)
            print(name.upper(), "AGENT")
            print("-" * 60)

            if report["status"] == "FAILED":

                print("Status: FAILED")
                print("Error:", report["error"])

                continue

            print("Status: SUCCESS")

            data = report["data"]

            # Demand Agent
            if name == "demand":

                for key, value in data.items():

                    print(f"{key}: {value}")

            # Bed Agent
            elif name == "bed":

                print("Hospital:", data.get("hospital_id"))

                records = data.get("results", [])

                print("Forecast weeks:", len(records))

                for row in records[:3]:

                    print("\nWeek:", row["week_start"])
                    print(
                        "Forecast Admissions:",
                        row["forecast_admissions"]
                    )
                    print(
                        "Estimated Required Beds:",
                        row["estimated_required_beds"]
                    )
                    print(
                        "Assumed Bed Capacity:",
                        row["assumed_total_bed_capacity"]
                    )
                    print(
                        "Estimated Shortage:",
                        row["estimated_shortage"]
                    )
                    print("Status:", row["status"])

            # Staff Agent
            elif name == "staff":

                print("Hospital:", data.get("hospital_id"))

                records = data.get("results", [])

                print("Forecast weeks:", len(records))

                for row in records[:3]:

                    print("\nWeek:", row["week_start"])

                    print(
                        "Required Doctors:",
                        row["required_doctors"]
                    )

                    print(
                        "Available Doctors:",
                        row["available_doctors"]
                    )

                    print(
                        "Doctor Shortage:",
                        row["doctor_shortage"]
                    )

                    print(
                        "Required Lab Technicians:",
                        row["required_lab_technicians"]
                    )

                    print(
                        "Available Lab Technicians:",
                        row["available_lab_technicians"]
                    )

                    print(
                        "Technician Shortage:",
                        row["technician_shortage"]
                    )

                    print("Status:", row["status"])

            # Laboratory Agent
            elif name == "lab":

                print("Forecast weeks:", len(data))

                for row in data[:3]:

                    print("\nWeek:", row["week_start"])

                    print(
                        "Weekly Tests:",
                        row["forecast_lab_tests"]
                    )

                    print(
                        "Daily Tests:",
                        row["daily_lab_tests"]
                    )

                    print(
                        "Required Technicians:",
                        row["required_technicians"]
                    )

                    print(
                        "Available Technicians:",
                        row["available_technicians"]
                    )

                    print(
                        "Technician Shortage:",
                        row["technician_shortage"]
                    )

                    print("Status:", row["status"])

            print("\nShowing maximum 3 weekly records.")

    # ==================================================
    # STEP 5: DISPLAY SOP GUIDANCE
    # ==================================================

    def display_sop_response(self, result):

        print("\n" + "=" * 65)
        print("SOP KNOWLEDGE AND GUIDANCE")
        print("=" * 65)

        print("\n", result["answer"])

        print("\nSOURCE REFERENCES:")

        sources = result.get("sources", [])

        if not sources:

            print("No relevant source found.")

        else:

            for source in sources:

                print(
                    "Document:",
                    source.get("filename")
                )

                print(
                    "Section:",
                    source.get("section")
                )

        print(
            "\nGeneration Method:",
            result.get("generation_method")
        )

    # ==================================================
    # STEP 6: MAIN ASSISTANT
    # ==================================================

    def ask(self, hospital_id, question):

        print("\n" + "=" * 65)
        print("HOSPITALOPS AI - AGENTIC ASSISTANT V2")
        print("=" * 65)

        print("Hospital:", hospital_id)
        print("Question:", question)

        # Identify operational intent.
        selected_agents = self.identify_agents(
            question
        )

        print("\nSelected Agents:", selected_agents)

        # Execute relevant agents.
        reports = self.execute_agents(
            hospital_id,
            selected_agents
        )

        # Retrieve SOP guidance.
        sop_result = self.retrieve_sop(
            question
        )

        # Display operational data separately.
        if reports:

            self.display_agent_reports(
                reports
            )

        else:

            print("\nNo operational agent selected.")

        # Display SOP information separately.
        self.display_sop_response(
            sop_result
        )

        print("\n" + "=" * 65)

        print("SYSTEM DISCLOSURE")

        print(
            "Forecasts and operational estimates use "
            "synthetic demonstration data."
        )

        print(
            "Capacity and staffing figures are illustrative assumptions."
        )

        print(
            "Human review is required before operational decisions."
        )

        print("=" * 65)

        return {
            "hospital_id": hospital_id,
            "selected_agents": selected_agents,
            "agent_reports": reports,
            "sop_response": sop_result
        }


# ======================================================
# MAIN EXECUTION
# ======================================================

if __name__ == "__main__":

    assistant = AgenticOperationsAssistant()

    hospital_id = "PUNE_HOSPITAL_01"

    print("\nHOSPITALOPS AI - AGENTIC OPERATIONS ASSISTANT")

    print("Type 'exit' to stop.")

    while True:

        question = input(
            "\nAsk your operational question: "
        ).strip()

        if question.lower() == "exit":

            print("\nHospitalOps AI stopped.")

            break

        if not question:

            print("Please enter a question.")

            continue

        assistant.ask(
            hospital_id,
            question
        )

