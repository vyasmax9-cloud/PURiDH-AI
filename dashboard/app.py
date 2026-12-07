
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from datetime import datetime, timezone

# ============================================================
# PURIDH AI - ENTERPRISE PREDICTIVE MAINTENANCE DASHBOARD
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA = PROJECT_ROOT / "data/raw/PURIDH_AI_Engine_Predictive_Maintenance.csv"

RESULTS = PROJECT_ROOT / "reports/results"

MODEL_PATH = PROJECT_ROOT / "deployment/model_registry/1.0.0/puridh_ai_model.pkl"

st.set_page_config(
    page_title="PURIDH AI | Predictive Maintenance",
    page_icon="⚙️",
    layout="wide"
)

# ============================================================
# CUSTOM DASHBOARD DESIGN
# ============================================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 1.5rem;
}
.metric-card {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e6eaf0;
}
</style>
""", unsafe_allow_html=True)

st.title("⚙️ PURIDH AI")
st.subheader("Performance-Optimised Predictive Maintenance")
st.caption(
    "Automated MLOps | High-Performance Computing | "
    "Engine Condition Classification"
)

st.divider()

# ============================================================
# LOAD DATA
# ============================================================

@st.cache_data
def load_dataset():
    if not RAW_DATA.exists():
        return None
    return pd.read_csv(RAW_DATA)

df = load_dataset()

if df is None:
    st.error("Original project CSV was not found. Check the data/raw folder.")
    st.stop()

required_features = [
    "Engine_RPM",
    "Lub_Oil_Pressure",
    "Fuel_Pressure",
    "Coolant_Pressure",
    "Lub_Oil_Temperature",
    "Coolant_Temperature"
]

target = "Engine_Condition"

if not all(col in df.columns for col in required_features + [target]):
    st.error("Dataset structure does not match the expected project schema.")
    st.stop()

# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("PURIDH AI Navigation")

page = st.sidebar.radio(
    "Select Dashboard Section",
    [
        "Executive Overview",
        "Sensor Analytics",
        "Engine Condition Analysis",
        "Model Performance",
        "API Performance",
        "Live Engine Prediction",
        "Data Explorer"
    ]
)

st.sidebar.divider()
st.sidebar.write("Project: PURIDH AI")
st.sidebar.write("Dataset records:", f"{len(df):,}")
st.sidebar.write("Sensor features:", len(required_features))

# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

if page == "Executive Overview":

    st.header("Executive Overview")

    total_records = len(df)
    healthy = int((df[target] == 0).sum())
    faulty = int((df[target] == 1).sum())
    fault_percentage = faulty / total_records * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Engine Records", f"{total_records:,}")
    c2.metric("Healthy Records", f"{healthy:,}")
    c3.metric("Faulty Records", f"{faulty:,}")
    c4.metric("Faulty Class Share", f"{fault_percentage:.2f}%")

    st.divider()

    left, right = st.columns(2)

    with left:
        condition_data = pd.DataFrame({
            "Condition": ["Healthy", "Faulty"],
            "Records": [healthy, faulty]
        })

        fig = px.pie(
            condition_data,
            names="Condition",
            values="Records",
            hole=0.55,
            title="Engine Condition Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        sensor_means = df[required_features].mean().reset_index()
        sensor_means.columns = ["Sensor", "Mean Value"]

        fig = px.bar(
            sensor_means,
            x="Sensor",
            y="Mean Value",
            title="Average Sensor Measurements"
        )

        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "This dashboard classifies the recorded engine condition. "
        "It does not estimate remaining useful life or time to failure."
    )

# ============================================================
# SENSOR ANALYTICS
# ============================================================

elif page == "Sensor Analytics":

    st.header("Sensor Analytics")

    selected_sensor = st.selectbox(
        "Select sensor",
        required_features
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Mean", f"{df[selected_sensor].mean():.3f}")
    c2.metric("Median", f"{df[selected_sensor].median():.3f}")
    c3.metric("Minimum", f"{df[selected_sensor].min():.3f}")
    c4.metric("Maximum", f"{df[selected_sensor].max():.3f}")

    fig = px.histogram(
        df,
        x=selected_sensor,
        color=target,
        marginal="box",
        title=f"{selected_sensor} Distribution by Engine Condition",
        barmode="overlay",
        opacity=0.65
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sensor Statistics")
    st.dataframe(
        df[required_features].describe().round(3),
        use_container_width=True
    )

# ============================================================
# ENGINE CONDITION ANALYSIS
# ============================================================

elif page == "Engine Condition Analysis":

    st.header("Engine Condition Analysis")

    class_stats = df.groupby(target)[required_features].mean().T
    class_stats.columns = ["Healthy", "Faulty"]

    class_stats["Difference"] = (
        class_stats["Faulty"] - class_stats["Healthy"]
    )

    st.subheader("Average Sensor Values by Condition")
    st.dataframe(class_stats.round(4), use_container_width=True)

    fig = go.Figure()

    for condition in ["Healthy", "Faulty"]:
        fig.add_trace(
            go.Bar(
                x=class_stats.index,
                y=class_stats[condition],
                name=condition
            )
        )

    fig.update_layout(
        title="Sensor Comparison: Healthy vs Faulty",
        barmode="group",
        xaxis_title="Sensor",
        yaxis_title="Average Measurement",
        xaxis_tickangle=-30
    )

    st.plotly_chart(fig, use_container_width=True)

    correlation = df[required_features + [target]].corr()

    fig = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title="Sensor and Engine Condition Correlation"
    )

    st.plotly_chart(fig, use_container_width=True)

# ============================================================
# MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.header("Model Performance")

    validation_file = RESULTS / "automated_model_validation_report.json"

    if validation_file.exists():

        with open(validation_file, "r") as file:
            report = json.load(file)

        st.subheader("Automated Model Validation")

        metrics = report.get("metrics", {})
        metric_groups = [
            ("Accuracy", "accuracy", "{:.2%}"),
            ("Precision", "precision", "{:.2%}"),
            ("Recall", "recall", "{:.2%}"),
            ("F1 Score", "f1_score", "{:.2%}"),
            ("Balanced Accuracy", "balanced_accuracy", "{:.2%}"),
            ("ROC-AUC", "roc_auc", "{:.3f}"),
            ("Prediction Time", "prediction_time_seconds", "{:.4f} sec")
        ]

        metric_cols = st.columns(4)
        for index, (label, key, display_format) in enumerate(metric_groups):
            value = metrics.get(key)
            if value is not None:
                metric_cols[index % 4].metric(
                    label,
                    display_format.format(value)
                )

        status_col1, status_col2, status_col3 = st.columns(3)
        if report.get("technical_validation_passed"):
            status_col1.success("Technical validation: PASSED")
        else:
            status_col1.error("Technical validation: FAILED")

        if report.get("performance_validation_passed"):
            status_col2.success("Performance validation: PASSED")
        else:
            status_col2.error("Performance validation: FAILED")

        if report.get("deployment_ready"):
            status_col3.success("Deployment status: APPROVED")
        else:
            status_col3.warning("Deployment status: NOT APPROVED")

        with st.expander("View validation details"):
            st.write("**Model:**", report.get("model_name", "Not specified"))
            st.write("**Validation records:**", report.get("validation_rows", "Not specified"))
            st.write("**Feature scaling required:**", report.get("requires_scaling", "Not specified"))

            st.markdown("**Input features**")
            st.write(", ".join(report.get("features", [])))

            checks_left, checks_right = st.columns(2)
            with checks_left:
                st.markdown("**Technical checks**")
                technical_checks = report.get("technical_checks", {})
                for check_name, passed in technical_checks.items():
                    label = check_name.replace("_", " ").title()
                    st.write(("✓ " if passed else "✗ ") + label)

            with checks_right:
                st.markdown("**Performance thresholds**")
                thresholds = report.get("quality_thresholds", {})
                for metric_name, threshold in thresholds.items():
                    st.write(
                        metric_name.replace("_", " ").title()
                        + ": " + f"{threshold:.2f}"
                    )

    else:
        st.warning("Automated model validation report not found.")

    comparison_candidates = [
        RESULTS / "model_comparison.csv",
        RESULTS / "model_comparison_report.csv",
        RESULTS / "baseline_model_comparison.csv"
    ]
    comparison_file = next(
        (candidate for candidate in comparison_candidates if candidate.exists()),
        None
    )

    if comparison_file.exists():
        model_df = pd.read_csv(comparison_file)

        st.subheader("Model Comparison")
        st.dataframe(model_df, use_container_width=True)

        numeric_columns = model_df.select_dtypes(
            include=np.number
        ).columns.tolist()

        if numeric_columns:
            selected_metric = st.selectbox(
                "Select comparison metric",
                numeric_columns
            )

            fig = px.bar(
                model_df,
                x=model_df.columns[0],
                y=selected_metric,
                title=f"Model Comparison - {selected_metric}"
            )

            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning(
            "Model comparison CSV not found. "
            "Other dashboard sections remain available."
        )

# ============================================================
# API PERFORMANCE
# ============================================================

elif page == "API Performance":

    st.header("API Performance Monitoring")

    api_file = RESULTS / "api_performance_summary.csv"

    if api_file.exists():

        api_df = pd.read_csv(api_file)

        st.subheader("API Benchmark Results")
        st.dataframe(api_df, use_container_width=True)

        if "average_latency_ms" in api_df.columns:

            fig = px.bar(
                api_df,
                x="test_name",
                y="average_latency_ms",
                title="Average API Response Time"
            )

            st.plotly_chart(fig, use_container_width=True)

        if "throughput_requests_per_second" in api_df.columns:

            fig = px.bar(
                api_df,
                x="test_name",
                y="throughput_requests_per_second",
                title="API Throughput"
            )

            st.plotly_chart(fig, use_container_width=True)

        if "success_rate_percent" in api_df.columns:

            fig = px.bar(
                api_df,
                x="test_name",
                y="success_rate_percent",
                title="API Request Success Rate"
            )

            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning(
            "API performance report not found. "
            "Run Cell 21 to generate benchmark data."
        )

# ============================================================
# LIVE ENGINE PREDICTION
# ============================================================

elif page == "Live Engine Prediction":

    import requests

    st.header("Live Engine Condition Prediction")
    st.write(
        "Enter engine sensor readings to receive a prediction "
        "from the publicly deployed PURIDH AI XGBoost model."
    )

    API_URL = "https://puridh-ai.onrender.com/predict"

    with st.form("live_prediction_form"):

        c1, c2 = st.columns(2)

        with c1:
            engine_rpm = st.number_input(
                "Engine RPM", min_value=0.0,
                max_value=10000.0, value=700.0
            )
            lub_oil_pressure = st.number_input(
                "Lubricating Oil Pressure",
                min_value=0.0, max_value=100.0,
                value=2.493592
            )
            fuel_pressure = st.number_input(
                "Fuel Pressure", min_value=0.0,
                max_value=100.0, value=11.790927
            )

        with c2:
            coolant_pressure = st.number_input(
                "Coolant Pressure", min_value=0.0,
                max_value=100.0, value=3.178981
            )
            lub_oil_temperature = st.number_input(
                "Lubricating Oil Temperature",
                min_value=-50.0, max_value=300.0,
                value=84.144163
            )
            coolant_temperature = st.number_input(
                "Coolant Temperature",
                min_value=-50.0, max_value=300.0,
                value=81.632187
            )

        submitted = st.form_submit_button(
            "Predict Engine Condition",
            use_container_width=True
        )

    if submitted:

        payload = {
            "Engine_RPM": engine_rpm,
            "Lub_Oil_Pressure": lub_oil_pressure,
            "Fuel_Pressure": fuel_pressure,
            "Coolant_Pressure": coolant_pressure,
            "Lub_Oil_Temperature": lub_oil_temperature,
            "Coolant_Temperature": coolant_temperature
        }

        try:
            with st.spinner(
                "Connecting to PURIDH AI prediction API..."
            ):
                response = requests.post(
                    API_URL,
                    json=payload,
                    timeout=120
                )

            if response.status_code == 200:

                result = response.json()

                st.success("Prediction completed successfully.")

                condition = result["predicted_condition"]

                if condition == "Faulty":
                    st.error("Predicted Engine Condition: FAULTY")
                else:
                    st.success("Predicted Engine Condition: HEALTHY")

                healthy_probability = (
                    result["class_probabilities"]["0"] * 100
                )
                faulty_probability = (
                    result["class_probabilities"]["1"] * 100
                )

                m1, m2 = st.columns(2)

                m1.metric(
                    "Healthy Class Probability",
                    f"{healthy_probability:.2f}%"
                )
                m2.metric(
                    "Faulty Class Probability",
                    f"{faulty_probability:.2f}%"
                )

                st.write("**Model:**", result["model_name"])
                st.write("**Model Version:**", result["model_version"])
                st.write(
                    "**API Processing Time:**",
                    f"{result['processing_time_seconds']:.6f} seconds"
                )

                st.info(
                    "Probabilities are model outputs and are not "
                    "calibrated real-world failure risks. This result "
                    "classifies the supplied sensor readings only."
                )

            else:
                st.error(
                    f"Prediction API returned HTTP "
                    f"{response.status_code}: {response.text}"
                )

        except requests.exceptions.Timeout:
            st.error(
                "The prediction API timed out. The free hosting "
                "service may be waking up. Please try again."
            )

        except requests.exceptions.RequestException as error:
            st.error(f"Could not connect to the prediction API: {error}")

        except (KeyError, ValueError) as error:
            st.error(f"Unexpected API response: {error}")

# ============================================================
# DATA EXPLORER
# ============================================================

elif page == "Data Explorer":

    st.header("Engine Dataset Explorer")

    st.write("Original project dataset")

    search_limit = st.slider(
        "Number of rows to display",
        min_value=5,
        max_value=min(500, len(df)),
        value=50,
        step=5
    )

    st.dataframe(
        df.head(search_limit),
        use_container_width=True
    )

    st.subheader("Dataset Information")

    information = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str).values,
        "Missing Values": df.isnull().sum().values,
        "Unique Values": df.nunique().values
    })

    st.dataframe(information, use_container_width=True)

    st.download_button(
        "Download displayed dataset rows",
        data=df.head(search_limit).to_csv(index=False),
        file_name="puridh_ai_dataset_preview.csv",
        mime="text/csv"
    )

# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "PURIDH AI | Intelligence That Moves You Forward | "
    "Predictive Maintenance and Automated MLOps"
)
