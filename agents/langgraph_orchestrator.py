from typing import TypedDict, Any
import importlib
import inspect
import pandas as pd

from langgraph.graph import StateGraph, START, END


# -----------------------------
# 1. SHARED STATE
# -----------------------------

class HospitalState(TypedDict, total=False):

    hospital_id: str

    demand_report: Any
    bed_report: Any
    staff_report: Any
    lab_report: Any

    execution_log: list
    errors: list

    alerts: list
    attention_required: bool
    final_decision: str


# -----------------------------
# 2. LOAD AGENTS
# -----------------------------

def load_agent(module_name):

    module = importlib.import_module(module_name)

    for _, obj in inspect.getmembers(module, inspect.isclass):

        if (
            obj.__module__ == module.__name__
            and callable(getattr(obj, "analyze", None))
        ):
            return obj()

    raise RuntimeError(f"No agent found in {module_name}")


# -----------------------------
# 3. EXECUTE AGENTS
# -----------------------------

def execute_agent(state, module_name, report_key, agent_name):

    try:

        agent = load_agent(module_name)

        result = agent.analyze(state["hospital_id"])

        print(f"{agent_name}: SUCCESS")

        return {
            report_key: result,
            "execution_log": state.get("execution_log", [])
            + [f"{agent_name}: SUCCESS"]
        }

    except Exception as error:

        print(f"{agent_name}: FAILED - {error}")

        return {
            report_key: None,
            "errors": state.get("errors", [])
            + [f"{agent_name}: {str(error)}"],
            "execution_log": state.get("execution_log", [])
            + [f"{agent_name}: FAILED"]
        }


def demand_node(state):

    return execute_agent(
        state, "agents.demand_agent",
        "demand_report", "Demand Agent"
    )


def bed_node(state):

    return execute_agent(
        state, "agents.bed_agent",
        "bed_report", "Bed Management Agent"
    )


def staff_node(state):

    return execute_agent(
        state, "agents.staff_agent",
        "staff_report", "Staff Scheduling Agent"
    )


def lab_node(state):

    return execute_agent(
        state, "agents.lab_agent",
        "lab_report", "Lab Operations Agent"
    )


# -----------------------------
# 4. SHORTAGE DETECTION
# -----------------------------

def inspect_report(report, agent_name):

    alerts = []

    if report is None:
        alerts.append(f"{agent_name} report unavailable")
        return alerts

    if isinstance(report, pd.DataFrame):

        if report.empty:
            alerts.append(f"{agent_name} report is empty")
            return alerts

        for column in report.columns:

            if "shortage" in column.lower():

                if pd.to_numeric(
                    report[column], errors="coerce"
                ).fillna(0).max() > 0:

                    alerts.append(
                        f"{agent_name}: {column} detected"
                    )

        if "status" in report.columns:

            for status in report["status"].dropna().unique():

                if (
                    "SHORTAGE" in str(status).upper()
                    or "HIGH" in str(status).upper()
                ):
                    alerts.append(
                        f"{agent_name}: {status}"
                    )

    elif isinstance(report, dict):

        # Handle bed agent's nested weekly results
        nested_results = report.get("results", [])

        if isinstance(nested_results, list):

            for result in nested_results:

                if isinstance(result, dict):

                    alerts.extend(
                        inspect_report(result, agent_name)
                    )

        # Check direct shortage fields
        for key, value in report.items():

            if "shortage" in key.lower():

                try:
                    if float(value) > 0:
                        alerts.append(
                            f"{agent_name}: {key} detected"
                        )
                except (ValueError, TypeError):
                    pass

            if key == "status":

                if (
                    "SHORTAGE" in str(value).upper()
                    or "HIGH" in str(value).upper()
                ):
                    alerts.append(
                        f"{agent_name}: {value}"
                    )

    return alerts


# -----------------------------
# 5. CENTRAL DECISION ENGINE
# -----------------------------

def decision_engine(state):

    print("\nDECISION ENGINE RUNNING...")

    alerts = []

    reports = {
        "Bed Management": state.get("bed_report"),
        "Staff Scheduling": state.get("staff_report"),
        "Lab Operations": state.get("lab_report")
    }

    for agent_name, report in reports.items():

        alerts.extend(
            inspect_report(report, agent_name)
        )

    # Failed agents also require attention
    errors = state.get("errors", [])

    alerts.extend(errors)

    attention_required = len(alerts) > 0

    if attention_required:

        decision = "OPERATIONAL ATTENTION REQUIRED"

    else:

        decision = "NORMAL OPERATIONS"

    print("Decision:", decision)

    return {
        "alerts": sorted(set(alerts)),
        "attention_required": attention_required,
        "final_decision": decision
    }


# -----------------------------
# 6. CONDITIONAL ROUTING
# -----------------------------

def route_decision(state):

    if state.get("attention_required", False):
        return "attention"

    return "normal"


def attention_node(state):

    print("\nATTENTION WORKFLOW TRIGGERED")

    for alert in state.get("alerts", []):

        print("ALERT:", alert)

    print("Human review required before action.")

    return {}


def normal_node(state):

    print("\nNORMAL OPERATIONS WORKFLOW")

    print("No operational shortages detected.")

    return {}


# -----------------------------
# 7. BUILD LANGGRAPH
# -----------------------------

workflow = StateGraph(HospitalState)

workflow.add_node("demand", demand_node)
workflow.add_node("bed", bed_node)
workflow.add_node("staff", staff_node)
workflow.add_node("lab", lab_node)

workflow.add_node("decision", decision_engine)

workflow.add_node("attention", attention_node)
workflow.add_node("normal", normal_node)


workflow.add_edge(START, "demand")
workflow.add_edge("demand", "bed")
workflow.add_edge("bed", "staff")
workflow.add_edge("staff", "lab")
workflow.add_edge("lab", "decision")


workflow.add_conditional_edges(
    "decision",
    route_decision,
    {
        "attention": "attention",
        "normal": "normal"
    }
)

workflow.add_edge("attention", END)
workflow.add_edge("normal", END)


hospital_graph = workflow.compile()


# -----------------------------
# 8. RUN SYSTEM
# -----------------------------

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("HOSPITAL OPERATIONS AI - CONDITIONAL WORKFLOW")
    print("=" * 60)

    initial_state = {
        "hospital_id": "PUNE_HOSPITAL_01",
        "execution_log": [],
        "errors": [],
        "alerts": []
    }

    final_state = hospital_graph.invoke(initial_state)

    print("\n" + "=" * 60)
    print("FINAL OPERATIONS REPORT")
    print("=" * 60)

    print("Hospital:", final_state["hospital_id"])

    print("Successful Agents:",
          sum(
              "SUCCESS" in item
              for item in final_state.get("execution_log", [])
          ))

    print("Failed Agents:", len(final_state.get("errors", [])))

    print("Decision:", final_state.get("final_decision"))

    print("Attention Required:",
          final_state.get("attention_required"))

    if final_state.get("alerts"):

        print("\nAlerts:")

        for alert in final_state["alerts"]:
            print("-", alert)

    print("\nHuman approval required for operational actions.")
    print("=" * 60)