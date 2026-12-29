
# PatientFlow AI

### Healthcare Intelligence | Predictive Analytics | Responsible AI

An end-to-end healthcare analytics and machine learning portfolio project exploring how predictive intelligence can support patient appointment management, targeted outreach, and operational efficiency.

[Live Interactive Dashboard](https://patientflow-ai.streamlit.app/) | [GitHub Repository](https://github.com/PaktinunW/patientflow-ai)

---

## 1. Executive Summary

Missed medical appointments create operational challenges for healthcare organizations, including underutilized clinical capacity, scheduling inefficiencies, financial impact, and reduced patient access to care.

PatientFlow AI integrates data engineering, analytics engineering, machine learning, explainable AI, responsible AI, and business intelligence into a unified healthcare analytics workflow.

### Key Results

| Metric | Result |
|---|---:|
| Original ML dataset | 110,521 appointments |
| Final eligible ML dataset | 62,194 appointments |
| ML experiments | 8 |
| Python tests passed | 308 |
| Final test appointments | 13,502 |
| Targeted outreach | 1,724 |
| Identified no-shows | 654 |
| Targeting lift vs. random outreach | 1.42x |
| Simulated base-case net benefit | $24,080 |

These results represent retrospective research and hypothetical financial simulations, not verified clinical or financial outcomes.

## 2. Business Problem

Healthcare organizations must balance limited clinical capacity with patient demand and operational costs.

Missed appointments can contribute to:

- Underutilized clinical resources
- Lost appointment opportunities
- Scheduling inefficiencies
- Increased administrative workload
- Reduced patient access to healthcare
- Potential financial losses

### Business Objectives

- Identify patterns associated with appointment no-shows.
- Predict appointment no-show risk.
- Prioritize outreach under limited operational capacity.
- Evaluate model performance and subgroup disparities.
- Explain model predictions.
- Estimate potential operational and financial benefits.
- Communicate analytical findings through an executive dashboard.

## 3. Solution Architecture

The project implements a layered architecture:

```text
Public Appointment Dataset
          |
Data Profiling and Cleaning
          |
Snowflake Cloud Data Warehouse
          |
dbt Staging and Feature Engineering
          |
Fact Tables and Analytical Data Marts
          |
Prediction Eligibility and Temporal Splitting
          |
Machine Learning Pipeline
          |
Model Evaluation and Threshold Selection
          |
Fairness, SHAP and Business Impact Analysis
          |
Streamlit Executive Dashboard
```

### dbt Data Lineage

![PatientFlow AI dbt Lineage Graph](docs/images/dbt_lineage_graph.png)

The lineage graph illustrates dependencies across the
analytics engineering pipeline, including all 13 dbt
models and one data source.

The updated architecture includes prediction eligibility
validation and temporal dataset partitioning designed
to mitigate temporal data leakage.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data processing and machine learning |
| Pandas | Data manipulation and analytical reporting |
| NumPy | Numerical computation |
| SQL | Data transformation and analysis |
| Snowflake | Cloud data warehouse |
| dbt | Analytics engineering and data quality |
| YAML | Configuration and documentation |
| Scikit-learn | ML pipelines and model evaluation |
| XGBoost | Gradient-boosted classification |
| SHAP | Model explainability |
| Pytest | Automated software testing |
| Joblib | Model artifact serialization |
| Streamlit | Interactive analytics dashboard |
| Plotly | Interactive data visualization |
| Graphviz | Architecture visualization |
| Git and GitHub | Version control |
| VS Code | Development environment |

## 5. Data Source

The project uses the publicly available Medical Appointment No Shows dataset from Kaggle, containing historical medical appointments from Brazil in 2016.

Available information includes appointment scheduling, patient characteristics, health indicators, SMS reminder indicators, and attendance outcomes.

The dataset is not sourced from Dana-Farber Cancer Institute or any organization targeted by this portfolio.

No real-time clinical integration is implemented.

## 6. Analytics Engineering

The dbt project contains 13 data models.

| Model | Purpose |
|---|---|
| stg_appointments | Standardized appointment data |
| int_appointment_features | Feature engineering |
| fct_appointments | Central appointment fact table |
| mart_appointment_kpis | Executive operational KPIs |
| mart_daily_operations | Daily appointment performance |
| mart_patient_segmentation | Historical attendance segmentation |
| mart_sms_reminder_analysis | SMS reminder analysis |
| mart_sms_adjusted_analysis | Waiting-time-stratified SMS analysis |
| mart_waiting_time_analysis | Scheduling lead-time analysis |
| mart_business_impact | Business impact simulation |
| mart_ml_training_dataset | ML dataset preparation |
| mart_ml_prediction_eligibility | Prediction eligibility assessment |
| mart_ml_dataset_split | Temporal ML dataset partitioning |

## 7. Data Quality and Governance

Automated validation includes:

- Uniqueness and not-null checks
- Accepted-value validation
- Business-rule validation
- Dataset reconciliation
- Prediction timestamp validation
- Temporal label isolation
- Point-in-time integrity
- Patient exposure reconciliation
- Feature leakage prevention

### Validation Results

| Validation | Result |
|---|---:|
| dbt models | 13 |
| SQL analyses | 12 |
| Registered dbt data tests | 198 |
| Latest targeted dbt data tests passed | 38 |
| Python tests passed | 308 |

The latest targeted dbt build completed successfully with two table models and 38 data tests.

## 8. Prediction Design and Leakage Prevention

The model estimates appointment no-show risk at 8:00 AM on the day before the scheduled appointment.

Appointments booked after the prediction timestamp are excluded from the ML cohort and would require a separate operational workflow.

Same-day appointment indicators and SMS reminder indicators are excluded from model features.

### Dataset Reconciliation

| Partition | Appointments |
|---|---:|
| Training | 40,872 |
| Validation | 7,820 |
| Testing | 13,502 |
| Boundary gap | 5,143 |
| Late booking | 43,184 |
| Total | 110,521 |

The final ML cohort contains 62,194 appointments, approximately 56.27% of the original ML dataset.

Temporal boundary gaps reduce the risk of using outcomes that would not yet be available at prediction time.

Label availability is approximated using appointment dates because actual outcome-recording timestamps are unavailable.

## 9. Machine Learning Framework

Eight experiments compare four classification algorithms across two feature sets.

### Algorithms

- Dummy Classifier
- Logistic Regression
- Random Forest
- XGBoost

### Feature Sets

| Feature Set | Original Features | Transformed Features |
|---|---:|---:|
| Scheduling baseline | 3 | 8 |
| Extended | 13 | 101 |

Preprocessing is fitted exclusively on training data. Validation and testing use the fitted transformation pipeline.

### Validation Experiment Results

| Rank | Model | Feature Set | Average Precision |
|---:|---|---|---:|
| 1 | XGBoost | Extended | 0.3419 |
| 2 | Random Forest | Extended | 0.3342 |
| 3 | Logistic Regression | Extended | 0.3222 |
| 4 | XGBoost | Scheduling | 0.3055 |
| 5 | Random Forest | Scheduling | 0.2913 |
| 6 | Logistic Regression | Scheduling | 0.2894 |
| 7 | Dummy | Scheduling | 0.2733 |
| 8 | Dummy | Extended | 0.2733 |

Average precision was selected as the primary model-ranking metric because no-shows represent the minority outcome.

## 10. Final Model Evaluation

**Selected model:** Extended XGBoost (EXP-08)

**Locked decision threshold:** 0.40

The model and threshold were selected using validation data before final test evaluation.

| Metric | Test Result |
|---|---:|
| Accuracy | 70.28% |
| Precision | 37.94% |
| Recall | 18.18% |
| F1 Score | 0.2458 |
| ROC-AUC | 0.5991 |
| Average Precision | 0.3399 |
| Brier Score | 0.1923 |
| Outreach rate | 12.77% |

### Confusion Matrix

| Actual / Predicted | Attendance | No-show |
|---|---:|---:|
| Attendance | 8,835 | 1,070 |
| No-show | 2,943 | 654 |

The model demonstrates modest predictive discrimination and improved targeting relative to random selection.

Its limited recall and accuracy below the majority-class baseline prevent claims of strong general predictive performance.

The model is a research prototype, not a clinically validated prediction system.

## 11. Operational Threshold Optimization

The decision threshold was evaluated against precision, recall, F1 score, and outreach capacity.

A threshold of 0.40 was selected under an assumed outreach capacity of approximately 20% of validation appointments.

| Metric | Validation | Testing |
|---|---:|---:|
| Outreach volume | 1,577 | 1,724 |
| Outreach rate | 20.17% | 12.77% |
| Precision | 36.72% | 37.94% |
| Recall | 27.09% | 18.18% |

The change in outreach rate demonstrates that a fixed probability threshold does not guarantee a fixed operational workload.

No threshold tuning or model retraining was performed during final test evaluation.

## 12. Explainable AI

SHAP analysis was implemented to examine feature contributions to model predictions.

The leading original features by mean absolute SHAP contribution were:

| Rank | Feature |
|---:|---|
| 1 | Age |
| 2 | Waiting days |
| 3 | Neighbourhood |
| 4 | Scheduled hour |
| 5 | Appointment weekday |

SHAP analysis includes global feature importance, transformed feature mapping, original feature aggregation, and additivity validation.

Feature importance