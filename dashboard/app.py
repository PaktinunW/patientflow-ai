"""PatientFlow AI - Public Analytics Dashboard."""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(
    page_title="PatientFlow AI",
    page_icon="📊",
    layout="wide",
)

DATA_DIR = Path(__file__).resolve().parent / "data"

BLUE = "#2563EB"
TEAL = "#0D9488"


@st.cache_data
def load_report(filename):
    return pd.read_csv(DATA_DIR / filename)


experiments = load_report("experiment_results.csv")
final = load_report("final_test_metrics.csv").iloc[0]
thresholds = load_report("threshold_results.csv")
patients = load_report("patient_generalizability.csv")
fairness = load_report("fairness_disparities.csv")
shap = load_report("shap_original_feature_importance.csv")
roi = load_report("roi_scenarios.csv")

base = roi.loc[roi["scenario"] == "Base Case"].iloc[0]

random_expected = (
    final["outreach_count"] * final["positive_rate"]
)

lift = final["true_positive"] / random_expected


def show_chart(fig):
    fig.update_layout(
        template="plotly_white",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


st.sidebar.title("PatientFlow AI")
st.sidebar.caption("Healthcare Intelligence Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Executive Overview",
        "Model Performance",
        "Explainable AI",
        "Responsible AI",
        "Business Impact & ROI",
        "Data Architecture",
    ],
)

st.sidebar.divider()
st.sidebar.info(
    "Research portfolio | Retrospective analysis "
    "| Not for clinical deployment"
)

st.title("PatientFlow AI")
st.caption(
    "Predictive Analytics for Healthcare Operations"
)

st.divider()


# SECTION 1: EXECUTIVE OVERVIEW

if page == "Executive Overview":

    st.header("Executive Overview")

    st.markdown(
        "An AI-powered research project exploring "
        "how appointment no-show prediction could "
        "support targeted patient outreach."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Test Appointments",
        f"{int(final['total_records']):,}",
    )

    c2.metric(
        "Targeted Outreach",
        f"{int(final['outreach_count']):,}",
    )

    c3.metric(
        "Targeting Lift",
        f"{lift:.2f}x",
    )

    c4.metric(
        "Simulated Net Benefit",
        f"${base['estimated_net_benefit']:,.0f}",
    )

    comparison = pd.DataFrame({
        "Strategy": [
            "Random Outreach (Expected)",
            "AI-driven Outreach",
        ],
        "No-shows Identified": [
            random_expected,
            final["true_positive"],
        ],
    })

    fig = px.bar(
        comparison,
        x="Strategy",
        y="No-shows Identified",
        color="Strategy",
        text_auto=".0f",
        title="Targeting Performance",
        color_discrete_sequence=[BLUE, TEAL],
    )

    show_chart(fig)

    st.subheader("Key Findings")

    st.markdown(
        f"""
        - AI targeting identified **{(lift-1)*100:.1f}%**
          more no-shows than expected random outreach.
        - Test outreach covered
          **{final['outreach_rate']:.2%}** of appointments.
        - Model recall was **{final['recall']:.2%}**,
          indicating limited detection coverage.
        - Financial benefits are simulated,
          not realized hospital revenue.
        """
    )


# SECTION 2: MODEL PERFORMANCE

elif page == "Model Performance":

    st.header("Model Performance")

    st.subheader("Final Model: Extended XGBoost")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("ROC AUC", f"{final['roc_auc']:.3f}")
    c2.metric(
        "Average Precision",
        f"{final['average_precision']:.3f}",
    )
    c3.metric("Precision", f"{final['precision']:.2%}")
    c4.metric("Recall", f"{final['recall']:.2%}")

    fig = px.bar(
        experiments.sort_values("average_precision"),
        x="average_precision",
        y="experiment_id",
        color="feature_set",
        orientation="h",
        hover_data=["model_name"],
        title="Validation Experiment Comparison",
        color_discrete_sequence=[BLUE, TEAL],
    )

    show_chart(fig)

    st.subheader("Final Test Confusion Matrix")

    matrix = [
        [
            int(final["true_negative"]),
            int(final["false_positive"]),
        ],
        [
            int(final["false_negative"]),
            int(final["true_positive"]),
        ],
    ]

    fig = px.imshow(
        matrix,
        x=["Predicted Attend", "Predicted No-show"],
        y=["Actual Attend", "Actual No-show"],
        text_auto=True,
        color_continuous_scale="Blues",
    )

    show_chart(fig)

    st.subheader("Validation Threshold Analysis")

    fig = px.line(
        thresholds,
        x="threshold",
        y=["precision", "recall", "f1", "outreach_rate"],
        markers=True,
    )

    fig.add_vline(
        x=float(final["threshold"]),
        line_dash="dash",
        annotation_text="Locked threshold",
    )

    show_chart(fig)

    st.info(
        "Threshold 0.40 was selected using validation "
        "data under an approximately 20% outreach "
        "capacity assumption. It was not retuned "
        "using the test dataset."
    )

    st.dataframe(experiments, hide_index=True)


# SECTION 3: EXPLAINABLE AI

elif page == "Explainable AI":

    st.header("Explainable AI")

    st.markdown(
        "SHAP analysis summarizes how recorded "
        "features contribute to model predictions."
    )

    fig = px.bar(
        shap.sort_values("mean_abs_shap"),
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title="Global SHAP Feature Importance",
        color_discrete_sequence=[BLUE],
    )

    show_chart(fig)

    st.subheader("Interpretation")

    st.markdown(
        """
        - Age and waiting days were the leading
          features in the SHAP analysis.
        - Neighbourhood may reflect differences
          in healthcare access.
        - Sensitive demographic and health-related
          features require additional review.
        """
    )

    st.warning(
        "SHAP describes model behavior. "
        "It does not establish causality."
    )

    st.dataframe(shap, hide_index=True)


# SECTION 4: RESPONSIBLE AI

elif page == "Responsible AI":

    st.header("Responsible AI")

    st.subheader("Patient Generalizability")

    fig = px.bar(
        patients,
        x="group",
        y=["average_precision", "roc_auc"],
        barmode="group",
        color_discrete_sequence=[BLUE, TEAL],
    )

    show_chart(fig)

    st.dataframe(patients, hide_index=True)

    st.subheader("Fairness Disparities")

    fig = px.bar(
        fairness,
        x="dimension",
        y=[
            "recall_gap",
            "precision_gap",
            "false_positive_rate_gap",
            "outreach_rate_gap",
        ],
        barmode="group",
        title="Observed Subgroup Metric Gaps",
    )

    show_chart(fig)

    st.dataframe(fairness, hide_index=True)

    st.warning(
        "Substantial disparities were observed across "
        "some demographic and socioeconomic groups. "
        "Small-sample groups were excluded from "
        "disparity calculations. These findings "
        "do not establish that the model is fair."
    )

    st.markdown(
        """
        **Deployment safeguards required**

        - Human oversight
        - Independent fairness assessment
        - Prospective validation
        - Privacy and governance review
        - No denial of care based on predictions
        """
    )


# SECTION 5: BUSINESS IMPACT

elif page == "Business Impact & ROI":

    st.header("Business Impact & ROI")

    st.caption(
        "Hypothetical financial scenarios — "
        "not observed clinical or financial outcomes."
    )

    scenario = st.selectbox(
        "Select business scenario",
        roi["scenario"].tolist(),
        index=1,
    )

    selected = roi.loc[
        roi["scenario"] == scenario
    ].iloc[0]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Expected Recovered Appointments",
        f"{selected['expected_recovered_appointments']:.1f}",
    )

    c2.metric(
        "Outreach Cost",
        f"${selected['total_outreach_cost']:,.0f}",
    )

    c3.metric(
        "Simulated Net Benefit",
        f"${selected['estimated_net_benefit']:,.0f}",
    )

    c4.metric(
        "Outreach-only ROI",
        f"{selected['outreach_only_roi_pct']:,.1f}%",
    )

    fig = px.bar(
        roi,
        x="scenario",
        y=[
            "estimated_net_benefit",
            "random_net_benefit",
        ],
        barmode="group",
        title="AI vs. Random Outreach: Simulated Benefit",
        color_discrete_sequence=[TEAL, BLUE],
    )

    show_chart(fig)

    st.subheader("Interactive Scenario Simulator")

    appointment_value = st.slider(
        "Value per recovered appointment ($)",
        50, 500, 250, 10,
    )

    outreach_cost = st.slider(
        "Cost per outreach ($)",
        1, 20, 5,
    )

    effectiveness = st.slider(
        "Assumed intervention effectiveness (%)",
        0, 50, 20,
    ) / 100

    recovered = final["true_positive"] * effectiveness

    cost = final["outreach_count"] * outreach_cost

    benefit = recovered * appointment_value - cost

    simulated_roi = benefit / cost * 100

    c1, c2, c3 = st.columns(3)

    c1.metric("Expected Recoveries", f"{recovered:.1f}")
    c2.metric("Net Benefit", f"${benefit:,.0f}")
    c3.metric("Outreach-only ROI", f"{simulated_roi:.1f}%")

    st.warning(
        "Intervention effectiveness is assumed, "
        "not clinically validated. AI infrastructure, "
        "integration and maintenance costs are excluded."
    )


# SECTION 6: DATA ARCHITECTURE

elif page == "Data Architecture":

    st.header("Data Architecture")

    st.graphviz_chart(
        """
        digraph PatientFlow {
            rankdir=TB;
            node [shape=box, style="rounded"];

            Source [label="Historical Appointment Data"];
            Warehouse [label="Snowflake Data Warehouse"];
            Transform [label="dbt Transformation & Tests"];
            Eligible [label="Prediction Eligibility"];
            Split [label="Temporal Dataset Split"];
            ML [label="Python / XGBoost"];
            Evaluate [label="Evaluation / SHAP / Fairness"];
            Reports [label="Aggregate Public Reports"];
            Dashboard [label="Streamlit Dashboard"];

            Source -> Warehouse;
            Warehouse -> Transform;
            Transform -> Eligible;
            Eligible -> Split;
            Split -> ML;
            ML -> Evaluate;
            Evaluate -> Reports;
            Reports -> Dashboard;
        }
        """
    )

    st.subheader("Dataset Reconciliation")

    c1, c2, c3 = st.columns(3)

    c1.metric("Source ML Records", "110,521")
    c2.metric("Final ML Dataset", "62,194")
    c3.metric("Dataset Coverage", "56.27%")

    split_data = pd.DataFrame({
        "Partition": [
            "Training",
            "Validation",
            "Testing",
            "Boundary Gap",
            "Late Booking",
        ],
        "Appointments": [
            40872, 7820, 13502, 5143, 43184
        ],
    })

    fig = px.bar(
        split_data,
        x="Partition",
        y="Appointments",
        color="Partition",
        text_auto=True,
        title="Temporal Dataset Assignment",
    )

    show_chart(fig)

    st.subheader("Prediction Design")

    st.markdown(
        """
        - Prediction reference: 08:00 AM on the day
          before the appointment.
        - Training, validation and testing use
          chronological partitions.
        - Boundary gaps support temporal isolation.
        - Late bookings are excluded from ML experiments.
        - The public dashboard reads aggregate reports
          without connecting to Snowflake.
        - Historical feature availability and source
          timezone cannot be independently verified.
        """
    )


st.divider()

st.caption(
    "PatientFlow AI | Healthcare Analytics Portfolio "
    "| Historical research data | Proof of concept"
)