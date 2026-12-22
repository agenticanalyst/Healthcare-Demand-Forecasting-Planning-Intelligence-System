<div align="center">

# HospitalOps AI

### Agentic Healthcare Operations & Intelligence Platform

**Demand forecasting, resource planning, multi-agent AI, LangGraph orchestration and RAG-based SOP retrieval for hospital operations, built on synthetic data for educational and portfolio purposes.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-Data%20Engineering-E25A1C?logo=apachespark&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-1C3C3C)
![Ollama](https://img.shields.io/badge/Ollama-Llama%203.2%201B-000000)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Data](https://img.shields.io/badge/Data-Synthetic%20Only-lightgrey)

</div>

> [!IMPORTANT]
> **HospitalOps AI is an educational project built entirely on synthetic data.** It is not a clinical decision support system, it has not been validated for use in a real hospital, and it does not make medical or autonomous operational decisions. All hospitals, patient counts, capacities and staffing figures are fictional or illustrative. Outputs must not override approved hospital policy.

---

## Table of Contents

- [Project Description](#project-description)
- [Problem Statement](#problem-statement)
- [Project Objectives](#project-objectives)
- [Key Features](#key-features)
- [Project Status](#project-status)
- [Architecture](#architecture)
- [Technology Stack](#technology-stack)
- [Folder Structure](#folder-structure)
- [Data Engineering Pipeline](#data-engineering-pipeline)
- [Dataset Description](#dataset-description)
- [Forecasting Methodology](#forecasting-methodology)
- [Model Evaluation Methodology](#model-evaluation-methodology)
- [Resource Planning Assumptions](#resource-planning-assumptions)
- [Multi-Agent Architecture](#multi-agent-architecture)
- [LangGraph Workflow](#langgraph-workflow)
- [RAG Architecture](#rag-architecture)
- [Agentic Operations Assistant](#agentic-operations-assistant)
- [AI Operations Advisor](#ai-operations-advisor)
- [Dashboard Features](#dashboard-features)
- [Installation](#installation)
- [Ollama Setup](#ollama-setup)
- [Execution Commands](#execution-commands)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Description

HospitalOps AI is an end-to-end healthcare operations intelligence project. It generates synthetic hospital data, processes it with PySpark, forecasts demand, converts the forecasts into resource estimates, and then uses a set of operational agents, a LangGraph workflow, a retrieval-augmented knowledge assistant and a local language model to present the results.

The project combines traditional data science (time-series forecasting, exploratory analysis, capacity estimation) with agentic AI components, all running locally on a laptop-class machine with no dedicated GPU.

## Problem Statement

Hospital operations teams have to plan ahead with limited information. Typical questions include:

- How many OPD patients should be expected in the coming weeks?
- How many admissions are likely, and how many beds will they need?
- How many doctors and laboratory technicians are needed to cover the expected workload?
- How heavy will the laboratory workload be?
- Is any hospital at risk of a resource shortage?
- Where can staff find the relevant operating procedure when they need it?

HospitalOps AI explores how forecasting, analytics, resource estimation and AI-assisted retrieval can support these planning questions in a single platform, using synthetic data to demonstrate the approach.

## Project Objectives

1. Build a reproducible data pipeline that generates, cleans and aggregates synthetic hospital data with PySpark.
2. Explore demand patterns across hospitals, months and service lines.
3. Forecast OPD visits, admissions, laboratory tests and total billing over a 13-week horizon.
4. Translate forecasts into illustrative bed, doctor and laboratory technician requirements.
5. Detect potential resource shortages and raise operational alerts.
6. Coordinate specialised agents through a LangGraph workflow with conditional routing and human review.
7. Provide source-referenced answers from a standard operating procedure (SOP) document using a local RAG assistant.
8. Present results through an interactive Streamlit dashboard.

## Key Features

| Area | Features |
|------|----------|
| **Data engineering** | 100,000 synthetic records, four fictional Pune hospitals, PySpark ingestion and processing, weekly hospital-level aggregation |
| **Analysis** | EDA covering OPD, admissions, laboratory tests, billing, hospital comparison, monthly seasonality and correlations |
| **Forecasting** | Seasonal Naive, Exponential Smoothing (ETS) and Fourier Regression over a 13-week horizon, compared with MAE, RMSE, MAPE and Forecast Bias |
| **Resource planning** | Weekly estimates of beds, doctors and lab technicians against illustrative hospital capacities, with shortage alerts |
| **Multi-agent AI** | Demand, Bed Management, Staff Scheduling and Lab Operations agents |
| **Orchestration** | LangGraph workflow with shared state, execution logs, error handling, shortage detection, conditional routing and human review alerts |
| **RAG assistant** | Local SOP retrieval with Nomic embeddings, a JSON vector store, source references, Llama 3.2 1B generation and refusal of unsupported topics |
| **Agentic assistant** | Keyword-based routing of user questions to the relevant agents and the RAG assistant |
| **AI advisor** | Python-generated metrics with supplementary LLM commentary and a synthetic-data disclosure |
| **Dashboard** | Five-page Streamlit dashboard with a dark theme |

## Project Status

| Component | Status |
|-----------|--------|
| Synthetic data generation, PySpark ingestion, weekly aggregation | Implemented |
| Exploratory data analysis and charts | Implemented |
| Seasonal Naive, ETS and Fourier forecasting | Implemented |
| Forecast evaluation protocol | **Being re-validated.** See [Model Evaluation Methodology](#model-evaluation-methodology) |
| Prophet | **Not executed.** CmdStan was blocked by a Windows security restriction, so Prophet is not part of the model comparison |
| Resource planning | Implemented |
| Four operational agents and coordinator | Implemented; the four agents ran successfully during development |
| LangGraph orchestration | Implemented; a development run completed with 4 successful agents and 0 failures |
| RAG ingestion and retrieval | Implemented; the SOP was ingested as six chunks |
| Agentic Operations Assistant | Implemented; five test routes ran successfully during development |
| AI Operations Advisor | Implemented |
| Streamlit dashboard | Implemented (five pages) |

---

## Architecture

```mermaid
flowchart TD
    A["Synthetic Data<br/>100,000 records, 4 fictional Pune hospitals"] --> B["PySpark Processing"]
    B --> C["Weekly Aggregation<br/>616 hospital-week records"]
    C --> D["Forecasting Models<br/>Seasonal Naive, ETS, Fourier Regression"]
    D --> E["Resource Planning<br/>beds, doctors, lab technicians"]
    E --> F["Four Operational Agents<br/>Demand, Bed, Staff, Lab"]
    F --> G["LangGraph Orchestration"]
    G --> H["Decision Engine"]
    H --> I{"Attention required?"}
    I -->|"Yes"| J["Human Review Workflow"]
    I -->|"No"| K["Normal Operations Workflow"]

    D --> P["Streamlit Dashboard"]
    E --> P

    R[("RAG Knowledge Base<br/>SOP, Nomic embeddings, JSON vector store")]
    L["Local LLM<br/>Llama 3.2 1B via Ollama"]
    M["Agentic Operations Assistant"]
    N["AI Operations Advisor"]

    F -.-> M
    R -.-> M
    L -.-> M
    D -.-> N
    E -.-> N
    L -.-> N
```

The solid path is the core analytics and orchestration pipeline. The dotted lines show the supporting components: the RAG knowledge base and the local LLM feed the Agentic Operations Assistant and the AI Operations Advisor.

---

## Technology Stack

| Layer | Tools |
|-------|-------|
| Language | Python 3.14 |
| Data engineering | PySpark, Pandas, NumPy |
| Visualisation | Matplotlib, Seaborn, Plotly |
| Forecasting | Seasonal Naive, Exponential Smoothing (ETS), Fourier Regression |
| Agent orchestration | LangGraph |
| Local LLM and embeddings | Ollama, `llama3.2:1b`, `nomic-embed-text` |
| Document handling | pypdf |
| Dashboard | Streamlit |
| Development environment | Windows, VS Code, Python `venv` |

---

## Folder Structure

```text
HospitalOps-AI/
│
├── agents/
│   ├── demand_agent.py              # Demand Agent
│   ├── bed_agent.py                 # Bed Management Agent
│   ├── staff_agent.py               # Staff Scheduling Agent
│   ├── lab_agent.py                 # Lab Operations Agent
│   ├── operations_coordinator.py    # Coordinates the four agents
│   └── langgraph_orchestrator.py    # LangGraph workflow and decision engine
│
├── AI/
│   ├── llm_engine.py                # Ollama LLM interface
│   └── operations_advisor.py        # AI Operations Advisor
│
├── dashboards/
│   └── app.py                       # Streamlit dashboard
│
├── data/
│   ├── raw/                         # Generated synthetic data
│   ├── processed/                   # Cleaned and aggregated data
│   └── forecasts/                   # Forecast outputs
│
├── knowledge_base/
├── notebook/
│
├── Rag/
│   ├── documents/
│   │   └── hospital_operations_sop_educational.txt
│   ├── embeddings/
│   │   ├── ollama_embeddings.py
│   │   └── vector_database.json     # JSON vector store
│   ├── generation/
│   │   ├── rag_generator.py
│   │   └── answer_validator.py
│   ├── retrieval/
│   │   ├── vector_store.py
│   │   └── semantic_retriever.py
│   ├── document_loader.py
│   ├── chunker.py
│   ├── ingest_documents.py
│   ├── knowledge_assistant.py
│   └── agentic_operations_assistant.py
│
├── report/
├── reports/
│   ├── eda/                         # EDA charts
│   └── model_comparison/            # Forecast model comparison outputs
│
├── src/
│   ├── generate_dataset.py
│   ├── data_ingestion.py
│   ├── weekly_aggregation.py
│   ├── eda_analysis.py
│   ├── seasonal_naive.py
│   ├── ets_forecasting.py
│   ├── fourier_forecasting.py
│   ├── model_comparison.py
│   ├── rolling_backtest.py
│   ├── prepare_forecasting_data.py
│   ├── final_forecasting.py
│   └── resource_planning.py
│
└── README.md
```

---

## Data Engineering Pipeline

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `src/generate_dataset.py` | Generates 100,000 synthetic healthcare records for four fictional Pune hospitals, covering 2024 to December 2026 |
| 2 | `src/data_ingestion.py` | Cleans, preprocesses and ingests the data with PySpark |
| 3 | `src/weekly_aggregation.py` | Aggregates the data weekly per hospital, giving 616 records (154 weekly records for each of the four hospitals) |
| 4 | `src/eda_analysis.py` | Produces exploratory charts, saved to `reports/eda/` |

> [!NOTE]
> Spark output is converted to Pandas and saved as CSV. PyArrow Parquet functionality is restricted in the development environment, so this Spark → Pandas → CSV approach is used deliberately.

**EDA coverage:** OPD demand trends, admission trends, laboratory test trends, hospital-wise comparison, revenue analysis, monthly seasonality and correlation analysis.

## Dataset Description

| Item | Detail |
|------|--------|
| Source | Synthetic, generated by `src/generate_dataset.py` |
| Size | 100,000 records |
| Hospitals | Four fictional hospitals in Pune (Hospital 01 to Hospital 04) |
| Date range | 2024 to December 2026 |
| Weekly aggregate | 616 records (4 hospitals × 154 weeks) |
| Forecast targets | OPD Visits, Admissions, Laboratory Tests, Total Billing |

The dataset contains **no real patient data and no personal information**. Refer to `src/generate_dataset.py` for the exact generated fields.

---

## Forecasting Methodology

Weekly hospital-level series for four targets (OPD Visits, Admissions, Laboratory Tests and Total Billing) are forecast over a **13-week horizon** using three models.

| Model | Script | Idea |
|-------|--------|------|
| Seasonal Naive | `src/seasonal_naive.py` | Baseline that repeats the value from the same point in the previous seasonal cycle |
| Exponential Smoothing (ETS) | `src/ets_forecasting.py` | Smooths level, trend and seasonality using exponentially weighted averages |
| Fourier Regression | `src/fourier_forecasting.py` | Regression with Fourier terms to capture seasonal patterns |

`src/prepare_forecasting_data.py` prepares the series, `src/model_comparison.py` compares the models, `src/rolling_backtest.py` runs the rolling backtest and `src/final_forecasting.py` produces the final forecasts.

> [!NOTE]
> Prophet-related CSV files exist in `data/forecasts/`, but Prophet did not run successfully in the development environment (CmdStan was blocked by Windows security restrictions). Prophet is not part of the reported model comparison.

## Model Evaluation Methodology

**Metrics**

| Metric | Meaning |
|--------|---------|
| MAE | Mean absolute error, in the units of the target |
| RMSE | Root mean squared error, which penalises large misses more heavily |
| MAPE | Mean absolute percentage error |
| Forecast Bias | Average signed error, showing systematic over- or under-forecasting |

**Intended evaluation protocol**

1. The final 13 weeks are kept as an independent holdout and are never used for model selection.
2. Models are compared with a rolling-origin backtest that uses **training data only**.
3. The selected model is evaluated on the holdout once.
4. Backtest results and holdout results are reported separately.

> [!WARNING]
> An earlier version of the rolling backtest included the held-out test period. It is being corrected to follow the protocol above. **This README does not report accuracy figures** until the corrected backtest and the single holdout evaluation have been completed and documented.

---

## Resource Planning Assumptions

`src/resource_planning.py` converts forecasts into weekly estimates of beds, doctors and laboratory technicians, compares them with hospital capacity, and raises shortage alerts. The values below are **illustrative assumptions, not real hospital staffing policies**. The calculation itself is defined in `src/resource_planning.py`.

| Parameter | Assumption |
|-----------|------------|
| Average length of stay | 3 days |
| Bed utilisation | 85% |
| OPD patients per doctor per day | 25 |
| Working days per week | 6 |
| Lab tests per technician per day | 40 |
| Planning buffer | 15% |

**Illustrative hospital capacities**

| Hospital | Beds | Doctors | Lab technicians |
|----------|-----:|--------:|----------------:|
| Hospital 01 | 25 | 3 | 4 |
| Hospital 02 | 22 | 3 | 3 |
| Hospital 03 | 18 | 2 | 2 |
| Hospital 04 | 15 | 2 | 2 |

---

## Multi-Agent Architecture

| Agent | File | Responsibility |
|-------|------|----------------|
| Demand Agent | `agents/demand_agent.py` | Analyses forecast results and retrieves OPD, admissions, lab test and billing metrics |
| Bed Management Agent | `agents/bed_agent.py` | Analyses estimated bed requirements and identifies shortages against available capacity |
| Staff Scheduling Agent | `agents/staff_agent.py` | Analyses estimated doctor requirements and identifies gaps against staff availability |
| Lab Operations Agent | `agents/lab_agent.py` | Analyses laboratory workload and estimates technician requirements |
| Operations Coordinator | `agents/operations_coordinator.py` | Coordinates the four agents |

## LangGraph Workflow

The workflow in `agents/langgraph_orchestrator.py` runs the four agents in sequence over a shared state, passes the results to a decision engine, and routes to one of two workflows.

```mermaid
flowchart TD
    S(["START"]) --> A1["Demand Agent"]
    A1 --> A2["Bed Management Agent"]
    A2 --> A3["Staff Scheduling Agent"]
    A3 --> A4["Lab Operations Agent"]
    A4 --> DE["Decision Engine"]
    DE --> R{"Conditional Routing"}
    R -->|"Shortage detected"| AW["Attention Workflow<br/>human review alert"]
    R -->|"No shortage"| NW["Normal Workflow"]
    AW --> E(["END"])
    NW --> E
```

**Features:** shared state, agent execution logs, error handling, shortage detection, conditional routing and human review alerts.

**Sample output from a development run:**

```text
Demand Agent: SUCCESS
Bed Management Agent: SUCCESS
Staff Scheduling Agent: SUCCESS
Lab Operations Agent: SUCCESS

DECISION ENGINE RUNNING...
Decision: NORMAL OPERATIONS

Successful Agents: 4
Failed Agents: 0
Attention Required: False
```

---

## RAG Architecture

The RAG assistant answers questions from an educational SOP document. It runs fully locally through Ollama.

```mermaid
flowchart LR
    subgraph Ingestion
        D["SOP document<br/>(6 sections)"] --> L["document_loader.py"]
        L --> C["chunker.py<br/>section-aware chunks"]
        C --> E["nomic-embed-text<br/>via Ollama"]
        E --> V[("vector_database.json")]
    end
    subgraph Query
        Q["User question"] --> QE["Query embedding"]
        QE --> SR["Semantic retrieval"]
        V --> SR
        SR --> G["Llama 3.2 1B<br/>answer generation"]
        G --> AV["Answer validator"]
        AV --> OUT["Answer with source references"]
        SR --> RF["Refusal for emergency, clinical<br/>or unsupported topics"]
    end
```

| Component | File |
|-----------|------|
| Document loading | `Rag/document_loader.py` |
| Chunking | `Rag/chunker.py` |
| Embeddings | `Rag/embeddings/ollama_embeddings.py` |
| Vector store | `Rag/embeddings/vector_database.json`, `Rag/retrieval/vector_store.py` |
| Semantic retrieval | `Rag/retrieval/semantic_retriever.py` |
| Generation | `Rag/generation/rag_generator.py` |
| Answer validation | `Rag/generation/answer_validator.py` |
| Ingestion entry point | `Rag/ingest_documents.py` |
| Assistant entry point | `Rag/knowledge_assistant.py` |

**The SOP covers six sections:** Bed Capacity Monitoring; Staffing and Shift Planning; Laboratory Workload Monitoring; Patient Admission and Demand Planning; Resource Allocation Review; and AI Output, Source Traceability, and Human Review. Ingestion produced six chunks.

**Behaviour and safeguards:** answers include source references; emergency, clinical and unsupported procedures are refused; an extractive fallback exists if generation is not usable.

> [!WARNING]
> The answer validator checks **lexical overlap**, not semantic entailment, and a 1B-parameter model can still hallucinate. RAG guidance must not override approved hospital policy.

## Agentic Operations Assistant

`Rag/agentic_operations_assistant.py` links the four agents and the RAG assistant. It reads the keywords in a user's question, runs the relevant agents, shows the operational report, retrieves related SOP guidance and adds a human review disclaimer.

Five test queries ran successfully during development: demand forecasting, bed capacity, staff scheduling, laboratory workload, and a combined demand and bed capacity question.

> [!NOTE]
> Intent routing is **keyword-based**. It is not autonomous LLM planning.

## AI Operations Advisor

`AI/operations_advisor.py` (with `AI/llm_engine.py`) summarises operational metrics, forecasting insights and the resource plan, and adds commentary generated by Llama 3.2 1B through Ollama. It also includes a synthetic-data disclosure.

**Python-generated metrics are the authoritative figures. LLM commentary is supplementary** and should be read as an interpretation, not as a calculated result.

## Dashboard Features

`dashboards/app.py` is a Streamlit dashboard with a dark theme and five pages:

| Page | Purpose |
|------|---------|
| Executive Overview | High-level summary of operational indicators |
| Demand Forecasting | Forecasts for OPD visits, admissions, laboratory tests and billing |
| Hospital Comparison | Side-by-side view of the four hospitals |
| Resource Planning | Estimated bed, doctor and technician requirements against capacity |
| Model Performance | Comparison of the forecasting models |

---

## Installation

**Prerequisites**

- Python 3.14 (the version used in development) and Git
- A Java runtime supported by your PySpark version (Spark 4.x requires Java 17 or later)
- [Ollama](https://ollama.com/), installed separately (see [Ollama Setup](#ollama-setup))

**Steps (Windows PowerShell)**

```powershell
git clone https://github.com/saurabhbuilds59/HospitalOps-AI.git
cd HospitalOps-AI

python -m venv venv
.\venv\Scripts\Activate.ps1

python -m pip install numpy pandas matplotlib seaborn plotly streamlit langgraph ollama pypdf pyspark
```

> [!NOTE]
> Use `python -m pip` rather than the `pip` executable. On the development machine, Windows Device Guard blocked the standalone `pip` executable. For the same reason, the dashboard is launched with `python -m streamlit`.

**Windows environment notes**

- Windows Application Control may block some compiled binaries. This project does not try to bypass security restrictions.
- PyArrow Parquet is restricted in the development environment, so Spark output is saved as CSV through Pandas.
- The project was developed with PySpark 4.3.0.

## Ollama Setup

Ollama runs as a **separate local service** and is not installed by `pip`. The `ollama` Python package only talks to it.

1. Install Ollama for Windows from [ollama.com](https://ollama.com/).
2. Pull the two models used by the project:

```powershell
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

3. Confirm they are available:

```powershell
ollama list
```

Keep Ollama running while you use the RAG assistant, the Agentic Operations Assistant or the AI Operations Advisor.

## Execution Commands

Run everything from the repository root with the virtual environment active.

**1. Data pipeline and EDA**

```powershell
python src/generate_dataset.py
python src/data_ingestion.py
python src/weekly_aggregation.py
python src/eda_analysis.py
```

**2. Forecasting**

```powershell
python src/prepare_forecasting_data.py
python src/seasonal_naive.py
python src/ets_forecasting.py
python src/fourier_forecasting.py
python src/model_comparison.py
python src/rolling_backtest.py
python src/final_forecasting.py
```

**3. Resource planning**

```powershell
python src/resource_planning.py
```

**4. Agents and LangGraph orchestration**

```powershell
python agents/langgraph_orchestrator.py
```

**5. RAG assistant (requires Ollama)**

```powershell
python Rag/ingest_documents.py
python Rag/knowledge_assistant.py
python Rag/agentic_operations_assistant.py
```

**6. AI Operations Advisor (requires Ollama)**

```powershell
python AI/operations_advisor.py
```

**7. Dashboard**

```powershell
python -m streamlit run dashboards/app.py
```

---

## Limitations

- **Synthetic data only.** Patterns in the data are generated, so results show how the system works, not how a real hospital behaves.
- **Not clinically validated.** The project is not a clinical decision support system and is not suitable for real hospital deployment.
- **Illustrative assumptions.** Length of stay, utilisation, staffing ratios and hospital capacities are example values, not real policies.
- **Evaluation protocol under correction.** The rolling backtest is being re-run on training data only, and no accuracy figures are published yet.
- **Prophet not executed.** CmdStan was blocked by Windows security restrictions.
- **Small local LLM.** Llama 3.2 1B can hallucinate. The answer validator uses lexical overlap rather than semantic entailment.
- **Limited knowledge base.** The RAG assistant covers one educational SOP document with six chunks, stored in a simple JSON vector file.
- **Keyword-based routing.** The Agentic Operations Assistant does not use autonomous LLM planning.
- **Environment constraints.** Spark output is saved through Pandas to CSV because PyArrow Parquet is restricted. The project was developed and run on Windows only.

## Future Improvements

- Complete and document the corrected training-only rolling backtest and the single holdout evaluation.
- Add Prophet or other models if the environment allows them to run.
- Replace the lexical answer validator with a semantic or entailment-based check.
- Move from keyword routing to LLM-assisted intent classification, keeping human review in place.
- Use a dedicated vector database as the knowledge base grows.
- Add automated tests and a pinned `requirements.txt`.
- Add dashboard screenshots to this README.
- Extend the SOP knowledge base with additional documents.

---

## Author

**Saurabh Sen**

- GitHub: [agenticanalyst](https://github.com/agenticanalyst)
- Portfolio: [Saurabh-Portfolio](https://saurabh-sen-portfolio.vercel.app/)
- LinkedIn: [Saurabh Sen](https://www.linkedin.com/in/saurabh-sen-a25768330/)

---

<div align="center">

*HospitalOps AI is an educational portfolio project. All data is synthetic.*

</div>
