
# PatientFlow AI

### Healthcare Analytics & AI-Powered Patient No-Show Prediction

## 1. Project Overview

PatientFlow AI is a healthcare analytics and machine learning
project designed to analyze patient appointment attendance,
identify no-show risk factors, and support data-driven
hospital operational decisions.

The project integrates data engineering, analytics engineering,
business intelligence, and machine learning preparation
within a centralized Snowflake data warehouse.

## 2. Business Problem

Missed medical appointments create significant operational
challenges for healthcare organizations, including:

- Underutilized clinical capacity
- Inefficient resource allocation
- Lost appointment opportunities
- Potential financial impact
- Reduced patient access to healthcare
- Scheduling inefficiencies

PatientFlow AI explores how healthcare organizations can
use data analytics and predictive modeling to better
understand and potentially reduce these challenges.

## 3. Business Objectives

- Identify patterns associated with patient no-shows.
- Monitor appointment attendance and operational KPIs.
- Analyze the relationship between scheduling lead time
  and appointment attendance.
- Evaluate associations between SMS reminders and attendance.
- Segment patients based on historical attendance patterns.
- Estimate potential operational and financial impact
  under hypothetical no-show reduction scenarios.
- Prepare structured datasets for machine learning.

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Data profiling and preprocessing |
| Pandas | Data cleaning and transformation |
| SQL | Data analysis and transformation |
| Snowflake | Cloud data warehouse |
| dbt | Analytics engineering and data modeling |
| YAML | Model documentation and data testing |
| GitHub | Version control and project portfolio |
| VS Code | Development environment |

## 5. Data Source

The project uses the publicly available Medical Appointment
No Shows dataset from Kaggle (May 2016).

The dataset contains historical medical appointment records,
patient characteristics, scheduling information,
SMS reminder indicators, and appointment attendance outcomes.

The dataset is not sourced from Dana-Farber Cancer Institute
or any other organization targeted by this portfolio.

## 6. Data Architecture

The project follows a layered analytics engineering
architecture:

Raw Data
→ Data Cleaning
→ Snowflake Raw Layer
→ dbt Staging Layer
→ Intermediate Feature Engineering
→ Fact Table
→ Analytical Data Marts
→ Machine Learning Dataset

### dbt Data Lineage

![PatientFlow AI dbt Lineage Graph](docs/images/dbt_lineage_graph.png)

The lineage graph illustrates dependencies between source
data, staging models, feature engineering, fact tables,
business analytics marts, and machine learning datasets.

## 7. Data Modeling

The dbt project contains 12 data models.

| Model | Business or Technical Purpose |
|---|---|
| stg_appointments | Standardized appointment data |
| int_appointment_features | Appointment feature engineering |
| fct_appointments | Central appointment fact table |
| mart_appointment_kpis | Executive operational KPIs |
| mart_daily_operations | Daily appointment performance |
| mart_patient_segmentation | Historical attendance segmentation |
| mart_sms_reminder_analysis | SMS reminder analysis |
| mart_sms_adjusted_analysis | SMS analysis stratified by waiting time |
| mart_waiting_time_analysis | Scheduling lead-time analysis |
| mart_business_impact | Business impact simulation |
| mart_ml_training_dataset | Machine learning dataset preparation |
| mart_ml_dataset_split | Machine learning dataset partitioning |

## 8. Data Quality and Governance

The project implements automated dbt data tests
and comprehensive model documentation.

| Quality Metric | Result |
|---|---:|
| Data Models | 12 |
| SQL Analyses | 12 |
| Data Tests Executed | 175 |
| Data Tests Passed | 175 |
| Failed Data Tests | 0 |
| Data Test Pass Rate | 100% |
| Total Model Columns | 180 |
| Documented Columns | 180 |
| Documentation Coverage | 100% |

Data validation includes:

- Uniqueness checks
- Not-null checks
- Accepted-value validation
- Business-rule validation

These controls support data reliability, transparency,
traceability, and reproducibility.

## 9. Business Analytics

### Executive Appointment KPIs

- Total appointments
- Total unique patients
- Total attended appointments
- Total missed appointments
- No-show rate
- Attendance rate
- Average scheduling lead time

### Daily Operations Analytics

- Daily appointment volume
- Daily attendance performance
- Day-of-week analysis
- Weekend appointment indicators
- Same-day appointment metrics

### Waiting Time Analysis

Appointments are categorized by scheduling lead time:

| Segment | Waiting Days |
|---|---|
| Same Day | 0 |
| Very Short | 1–3 |
| Short | 4–7 |
| Medium | 8–14 |
| Long | 15–30 |
| Very Long | 31 or more |

### SMS Reminder Analysis

The project compares appointment attendance across
SMS reminder groups and scheduling lead-time segments.

Observed associations should not be interpreted as
causal evidence of reminder effectiveness.

### Patient Segmentation

Patients are categorized based on historical appointment
attendance patterns:

- Limited History
- Consistent Attendance
- Low No-Show
- Moderate No-Show
- High No-Show

Segmentation is intended to support operational analysis
and should not be used to restrict patient access to care.

## 10. Business Impact Simulation

The project estimates potential appointment recovery
under three hypothetical no-show reduction scenarios.

| Scenario | Relative No-Show Reduction |
|---|---:|
| Conservative | 5% |
| Moderate | 10% |
| Optimistic | 20% |

The simulation estimates:

- Potential recovered appointments
- Projected attended appointments
- Projected missed appointments
- Projected no-show rates
- Potential gross appointment value

Financial estimates are scenario-based and do not
represent realized revenue, profit, or verified savings.

## 11. Machine Learning

The analytics engineering layer prepares structured
datasets for patient no-show prediction.

Current components include:

- Feature engineering
- Training dataset preparation
- Dataset partitioning

Planned components include:

- Baseline classification model
- Model comparison
- Predictive performance evaluation
- Feature importance and explainability
- Data leakage assessment
- Fairness and bias assessment
- Operational decision-support integration

Machine learning performance has not yet been validated.

## 12. Project Structure

    patientflow-ai/
    ├── docs/
    │   └── images/
    │       └── dbt_lineage_graph.png
    ├── patientflow_dbt/
    │   ├── analyses/
    │   ├── macros/
    │   ├── models/
    │   ├── seeds/
    │   ├── snapshots/
    │   └── tests/
    ├── data_cleaning.py
    ├── data_profiling.py
    └── README.md

## 13. Reproducibility

The project requires:

- Python environment
- Required Python dependencies
- Snowflake account and database access
- Configured dbt Snowflake profile
- Source appointment dataset

Run the following commands from the dbt project directory
after configuring the environment and loading source data:

    dbt debug
    dbt run
    dbt test
    dbt docs generate
    dbt docs serve

Snowflake credentials and private authentication keys
must not be committed to the repository.

## 14. Limitations and Responsible AI

- The dataset represents historical appointment records.
- Findings may not generalize to other healthcare systems.
- Observational relationships do not establish causality.
- Financial projections depend on hypothetical assumptions.
- Predictive models require independent validation.
- Patient-level predictions should support human
  decision-making rather than replace clinical judgment.
- Fairness, privacy, and patient access must be considered
  before any real-world implementation.

## 15. Project Status

| Component | Status |
|---|---|
| Data Profiling | Completed |
| Data Cleaning | Completed |
| Snowflake Integration | Completed |
| dbt Data Modeling | Completed |
| Data Quality Testing | Completed |
| Model Documentation | Completed |
| Data Lineage | Completed |
| Business Analytics Data Marts | Completed |
| Business Impact Simulation | Implemented |
| ML Dataset Preparation | Completed |
| ML Model Training | Planned |
| ML Model Evaluation | Planned |
| Business Intelligence Dashboard | Planned |
| Application Deployment | Planned |

## 16. Author

Paktinun Worawittayarass

Healthcare Analytics | Business Analytics |
Analytics Engineering | Artificial Intelligence
