import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Healthcare Intelligence",
    page_icon="🏥",
    layout="wide"
)

# ==========================================
# PATHS
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FORECAST_FILE = os.path.join(
    BASE_DIR,
    "data/forecasts/final_13_week_forecasts.csv"
)

RESOURCE_FILE = os.path.join(
    BASE_DIR,
    "data/forecasts/weekly_resource_planning.csv"
)

BACKTEST_FILE = os.path.join(
    BASE_DIR,
    "data/forecasts/rolling_backtest_summary.csv"
)

# ==========================================
# LOAD DATA
# ==========================================

@st.cache_data
def load_data():

    forecasts = pd.read_csv(FORECAST_FILE)
    resources = pd.read_csv(RESOURCE_FILE)
    backtest = pd.read_csv(BACKTEST_FILE)

    forecasts["week_start"] = pd.to_datetime(
        forecasts["week_start"]
    )

    resources["week_start"] = pd.to_datetime(
        resources["week_start"]
    )

    return forecasts, resources, backtest


forecasts, resources, backtest = load_data()

# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("🏥 Healthcare Intelligence")

st.sidebar.caption(
    "Demand Forecasting & Planning System"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Demand Forecasting",
        "Hospital Comparison",
        "Resource Planning",
        "Model Performance"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Forecast Horizon: 13 Weeks\n\n"
    "Hospitals: 4\n\n"
    "Models: Seasonal Naive, ETS, Fourier"
)

# ==========================================
# HEADER
# ==========================================

st.title("Healthcare Demand Forecasting")
st.caption(
    "AI-powered Healthcare Demand Forecasting & "
    "Resource Planning Intelligence"
)

st.divider()

# ==========================================
# FILTERS
# ==========================================

hospitals = sorted(
    forecasts["hospital_id"].unique()
)

selected_hospital = st.sidebar.selectbox(
    "Select Hospital",
    ["All Hospitals"] + hospitals
)

if selected_hospital == "All Hospitals":

    filtered_forecasts = forecasts.copy()

    filtered_resources = resources.copy()

else:

    filtered_forecasts = forecasts[
        forecasts["hospital_id"] == selected_hospital
    ]

    filtered_resources = resources[
        resources["hospital_id"] == selected_hospital
    ]

# ==========================================
# EXECUTIVE OVERVIEW
# ==========================================

if page == "Executive Overview":

    st.subheader("Executive Overview")

    opd = filtered_forecasts[
        filtered_forecasts["target"] == "opd_visits"
    ]["forecast"].sum()

    admissions = filtered_forecasts[
        filtered_forecasts["target"] == "admissions"
    ]["forecast"].sum()

    labs = filtered_forecasts[
        filtered_forecasts["target"] == "lab_tests"
    ]["forecast"].sum()

    billing = filtered_forecasts[
        filtered_forecasts["target"] == "total_billing"
    ]["forecast"].sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Forecast OPD Visits",
        f"{opd:,.0f}"
    )

    col2.metric(
        "Expected Admissions",
        f"{admissions:,.0f}"
    )

    col3.metric(
        "Expected Lab Tests",
        f"{labs:,.0f}"
    )

    col4.metric(
        "Forecast Billing",
        f"₹{billing / 100000:.2f} L"
    )

    st.divider()

    st.subheader("Hospital Demand Distribution")

    hospital_summary = (
        forecasts.groupby(
            ["hospital_id", "target"]
        )["forecast"]
        .sum()
        .reset_index()
    )

    selected_metric = st.selectbox(
        "Select Demand Metric",
        [
            "opd_visits",
            "admissions",
            "lab_tests",
            "total_billing"
        ]
    )

    chart_data = hospital_summary[
        hospital_summary["target"] == selected_metric
    ]

    fig = px.bar(
        chart_data,
        x="hospital_id",
        y="forecast",
        color="hospital_id",
        title=f"13-Week {selected_metric.replace('_', ' ').title()} Forecast",
        text_auto=".2s"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Forecast Distribution")

    fig2 = px.pie(
        chart_data,
        names="hospital_id",
        values="forecast",
        hole=0.45
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

# ==========================================
# DEMAND FORECASTING
# ==========================================

elif page == "Demand Forecasting":

    st.subheader("13-Week Demand Forecast")

    target = st.selectbox(
        "Choose Demand Category",
        [
            "opd_visits",
            "admissions",
            "lab_tests",
            "total_billing"
        ]
    )

    chart_data = filtered_forecasts[
        filtered_forecasts["target"] == target
    ].copy()

    fig = px.line(
        chart_data,
        x="week_start",
        y="forecast",
        color="hospital_id",
        markers=True,
        title="Weekly Demand Forecast"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Prediction Intervals")

    hospital_for_interval = st.selectbox(
        "Select Hospital for Interval Analysis",
        sorted(chart_data["hospital_id"].unique())
    )

    interval_data = chart_data[
        chart_data["hospital_id"] == hospital_for_interval
    ].sort_values("week_start")

    fig2 = go.Figure()

    fig2.add_trace(
        go.Scatter(
            x=interval_data["week_start"],
            y=interval_data["upper_95"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            name="95% Upper"
        )
    )

    fig2.add_trace(
        go.Scatter(
            x=interval_data["week_start"],
            y=interval_data["lower_95"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(100,149,237,0.15)",
            line=dict(width=0),
            name="95% Interval"
        )
    )

    fig2.add_trace(
        go.Scatter(
            x=interval_data["week_start"],
            y=interval_data["forecast"],
            mode="lines+markers",
            name="Forecast"
        )
    )

    fig2.update_layout(
        title="Forecast with Approximate 95% Interval",
        xaxis_title="Week",
        yaxis_title=target
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.caption(
        "Intervals are approximate residual-based estimates, "
        "not calibrated coverage guarantees."
    )

    st.subheader("Forecast Data")

    st.dataframe(
        chart_data,
        use_container_width=True
    )

    csv = chart_data.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Forecast CSV",
        csv,
        file_name="healthcare_forecast.csv",
        mime="text/csv"
    )

# ==========================================
# HOSPITAL COMPARISON
# ==========================================

elif page == "Hospital Comparison":

    st.subheader("Hospital Performance Comparison")

    comparison = (
        forecasts.groupby(
            ["hospital_id", "target"]
        )["forecast"]
        .sum()
        .reset_index()
    )

    fig = px.bar(
        comparison,
        x="hospital_id",
        y="forecast",
        color="target",
        barmode="group",
        title="Hospital-wise Demand Comparison"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        comparison,
        use_container_width=True
    )

# ==========================================
# RESOURCE PLANNING
# ==========================================

elif page == "Resource Planning":

    st.subheader("Hospital Resource Planning")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Peak Beds",
        int(
            filtered_resources.groupby(
                "hospital_id"
            )["estimated_beds_required"]
            .max()
            .sum()
        )
    )

    col2.metric(
        "Peak Doctors",
        int(
            filtered_resources.groupby(
                "hospital_id"
            )["estimated_doctors_required"]
            .max()
            .sum()
        )
    )

    col3.metric(
        "Peak Lab Technicians",
        int(
            filtered_resources.groupby(
                "hospital_id"
            )["estimated_lab_technicians"]
            .max()
            .sum()
        )
    )

    st.divider()

    st.subheader("Weekly Resource Requirements")

    resource_type = st.selectbox(
        "Select Resource",
        [
            "estimated_beds_required",
            "estimated_doctors_required",
            "estimated_lab_technicians"
        ]
    )

    fig = px.line(
        filtered_resources,
        x="week_start",
        y=resource_type,
        color="hospital_id",
        markers=True,
        title="Weekly Resource Requirements"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Resource Planning Table")

    st.dataframe(
        filtered_resources,
        use_container_width=True
    )

# ==========================================
# MODEL PERFORMANCE
# ==========================================

elif page == "Model Performance":

    st.subheader("Forecast Model Evaluation")

    comparison = backtest.copy()

    selected_target = st.selectbox(
        "Select Target",
        sorted(comparison["target"].unique())
    )

    target_data = comparison[
        comparison["target"] == selected_target
    ]

    fig = px.bar(
        target_data,
        x="model",
        y="MAPE",
        color="model",
        barmode="group",
        title=f"Model MAPE Comparison: {selected_target}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Detailed Model Metrics")

    st.dataframe(
        target_data,
        use_container_width=True
    )

    best_model = (
        target_data.sort_values("MAPE")
        .groupby("model")["MAPE"]
        .mean()
        .sort_values()
    )

    st.success(
        f"Best average MAPE model: {best_model.index[0]}"
    )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "Healthcare Demand Forecasting & Planning Intelligence | "
    "Academic Prototype | Synthetic Dataset"
)