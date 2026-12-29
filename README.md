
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
| Graphviz DOT | Architecture visualization via Streamlit |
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
| Data sources | 1 |
| Registered dbt data tests | 198 |
| dbt data tests passed | 198 |
| dbt data tests failed | 0 |
| dbt data test pass rate | 100% |
| Python tests passed | 308 |
| Python tests failed | 0 |
| Total automated tests passed | 506 |
| Documented dbt models | 13/13 |
| Model documentation coverage | 100% |
| Total model columns | 206 |
| Documented model columns | 206 |
| Undocumented model columns | 0 |
| Column documentation coverage | 100% |
| Documentation metadata audit | Passed |

The latest full dbt data test execution completed
successfully with all 198 data tests passing.

The Python regression test suite also completed
successfully with all 308 tests passing.

Together, these results demonstrate successful
automated validation across the analytics engineering
and machine learning components.

Passing automated tests does not establish clinical
validity, model fairness, or production readiness.

### Documentation Coverage

All 13 dbt models and all 206 model columns
have documented descriptions.

Documentation coverage was verified programmatically
by comparing the latest dbt manifest and catalog
metadata.

The documentation audit confirmed:

- 100% model documentation coverage
- 100% column documentation coverage
- Zero missing catalog models
- Zero undocumented model columns

This documentation framework supports data
discoverability, lineage transparency, maintainability,
and analytics governance.

Documentation completeness does not independently
establish semantic accuracy, clinical validity,
or regulatory compliance.

## 8. Prediction Design and Leakage Prevention

The model estimates appointment no-show risk at
8:00 AM on the day before the scheduled appointment.

Appointments booked after the prediction timestamp
are excluded from the ML cohort and would require
a separate operational workflow.

Same-day appointment indicators and SMS reminder
indicators are excluded from model features.

### Dataset Reconciliation

| Partition | Appointments |
|---|---:|
| Training | 40,872 |
| Validation | 7,820 |
| Testing | 13,502 |
| Boundary gap | 5,143 |
| Late booking | 43,184 |
| Total | 110,521 |

The final ML cohort contains 62,194 appointments,
approximately 56.27% of the original ML dataset.

Temporal boundary gaps reduce the risk of using
outcomes that would not yet be available at
prediction time.

Label availability is approximated using appointment
dates because actual outcome-recording timestamps
are unavailable.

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

Feature importance reflects the model's reliance on
individual features when generating predictions.

SHAP values explain model behavior but do not establish
causal relationships between patient characteristics
and appointment attendance.

The explainability framework supports:

- Global model interpretability
- Original feature-level importance
- Transformed feature traceability
- Model transparency
- Responsible AI review

Age, scheduling lead time, and neighbourhood were
among the most influential features in the selected
XGBoost model.

These findings should be interpreted alongside fairness
assessments, data limitations, and operational context.

Feature importance should not be used to justify
restricting patient access to healthcare.

## 13. Responsible AI and Fairness

PatientFlow AI incorporates subgroup performance
evaluation to identify potential disparities in
predictive performance and outreach allocation.

### Fairness Evaluation Dimensions

- Age group
- Gender
- Handicap status
- Neighbourhood
- Scholarship status

### Fairness Evaluation Metrics

- Recall gap
- Precision gap
- False positive rate gap
- Outreach rate gap

### Fairness Assessment Results

| Dimension | Evaluated Groups | Excluded Groups | Recall Gap |
|---|---:|---:|---:|
| Age group | 5 | 0 | 29.81% |
| Gender | 2 | 0 | 1.66% |
| Handicap | 2 | 2 | 18.44% |
| Neighbourhood | 44 | 35 | 54.78% |
| Scholarship | 2 | 0 | 30.04% |

Recall gaps represent absolute differences between
the highest and lowest evaluated subgroup recall rates.

The results indicate substantial performance disparities
across several demographic and socioeconomic dimensions.

Neighbourhood demonstrated the largest observed
recall disparity among the evaluated dimensions.

Excluded groups were not included in disparity
calculations. Their exclusion does not establish
that the model performs fairly for those groups.

### Responsible AI Principles

- Human oversight
- Patient privacy
- Algorithmic transparency
- Equitable access to healthcare
- Subgroup performance monitoring
- Continuous model evaluation

The fairness assessment identifies potential risks
but does not certify the model as fair or unbiased.

The model is intended for retrospective research
and operational decision-support exploration.

Predictions must not be used to deny, delay,
or restrict patient access to healthcare.

Independent validation, fairness mitigation,
and institutional governance review would be
required before real-world deployment.

## 14. Patient Generalizability

Patient-level generalizability was evaluated to examine
model performance across patients with different
levels of exposure to the training dataset.

The final test dataset was divided into two mutually
exclusive patient exposure groups:

- Seen in Training: patients whose identifiers appeared
  in the training dataset.
- Unseen in Training: patients whose identifiers did
  not appear in the training dataset.

### Patient Generalizability Results

| Patient Group | Appointments | Average Precision | ROC-AUC |
|---|---:|---:|---:|
| All Appointments | 13,502 | 0.3399 | 0.5991 |
| Seen in Training | 5,532 | 0.3515 | 0.6009 |
| Unseen in Training | 7,970 | 0.3319 | 0.5977 |

### Key Findings

- Approximately 59.03% of test appointments belonged
  to patients unseen during training.
- Predictive performance was slightly lower for
  patients unseen during training.
- ROC-AUC was similar across both patient groups.
- Overall discrimination remained modest.

Patient identifiers were used for exposure group
assignment but were excluded from model features.

This evaluation provides evidence of within-dataset
generalizability across patient exposure groups.

However, similar performance across groups does not
establish strong predictive performance or guarantee
generalizability to other healthcare organizations.

External validation using independent healthcare
datasets would be required before operational or
clinical deployment.

## 15. Business Impact and ROI

PatientFlow AI evaluates how predictive analytics
could support targeted patient outreach and improve
the allocation of operational resources.

### Targeted Outreach Performance

| Metric | Result |
|---|---:|
| Test appointments | 13,502 |
| Targeted appointments | 1,724 |
| Outreach rate | 12.77% |
| No-shows identified by AI | 654 |
| Expected no-shows identified by random outreach | 459 |
| Targeting lift | 1.42x |

The selected model identified approximately 42%
more no-show appointments than expected from random
outreach under the same outreach capacity.

### Business Impact Simulation

Three hypothetical scenarios were evaluated to
estimate potential operational and financial benefits.

| Assumption | Conservative | Base Case | Optimistic |
|---|---:|---:|---:|
| Appointment value | $150 | $250 | $400 |
| Outreach cost per appointment | $8 | $5 | $3 |
| Intervention effectiveness | 10% | 20% | 30% |
| Expected recovered appointments | 65.4 | 130.8 | 196.2 |
| Recovered appointment value | $9,810 | $32,700 | $78,480 |
| Total outreach cost | $13,792 | $8,620 | $5,172 |
| Estimated net benefit | -$3,982 | $24,080 | $73,308 |

### Business Value

The proposed analytical framework could support:

- More efficient patient outreach prioritization
- Improved appointment capacity utilization
- Better allocation of administrative resources
- Reduced missed appointment opportunities
- Data-driven operational planning
- Financial scenario analysis

### Financial Interpretation

Estimated net benefit is calculated as the expected
recovered appointment value minus total outreach cost.

The conservative scenario demonstrates that targeted
outreach may not generate positive financial returns
under all operating assumptions.

All financial estimates are hypothetical simulations
rather than realized revenue, verified savings,
or actual hospital profitability.

Intervention effectiveness has not been established
through a prospective clinical or operational trial.

Real-world implementation would require validation
of outreach costs, intervention effectiveness,
patient experience, and organizational constraints.

## 16. Interactive Analytics Dashboard

PatientFlow AI includes a publicly deployed interactive
analytics dashboard built with Streamlit and Plotly.

**Live Application:**

https://patientflow-ai.streamlit.app/

### Dashboard Modules

| Module | Purpose |
|---|---|
| Executive Overview | Executive KPIs and outreach performance |
| Model Performance | Model comparison and predictive evaluation |
| Explainable AI | SHAP-based feature importance |
| Responsible AI | Fairness and patient generalizability |
| Business Impact & ROI | Operational and financial scenario analysis |
| Data Architecture | Data pipeline and temporal prediction design |

### Deployment Architecture

The public dashboard uses exported aggregate analytical
reports rather than a live Snowflake connection.

The dashboard is designed to operate independently
of the private data warehouse and model training
environment.

This architecture separates public presentation
from private analytical infrastructure.

### Dashboard Technology

- Streamlit
- Plotly
- Pandas
- Streamlit Community Cloud
- GitHub

### Dashboard Design Objectives

- Executive-level decision support
- Interactive analytical visualization
- Transparent model performance reporting
- Explainable and responsible AI communication
- Business impact interpretation
- Accessible technical portfolio demonstration

The dashboard presents retrospective research results.

It is not a live patient monitoring system,
clinical decision-support application, or
production healthcare deployment.

## 17. Project Structure

```text
patientflow-ai/
|-- dashboard/
|   |-- data/
|   |-- app.py
|   |-- export_dashboard_data.py
|   `-- requirements.txt
|-- docs/
|   `-- images/
|       `-- dbt_lineage_graph.png
|-- ml/
|   |-- config/
|   |-- src/
|   `-- tests/
|-- patientflow_dbt/
|   |-- analyses/
|   |-- macros/
|   |-- models/
|   |   |-- staging/
|   |   |-- intermediate/
|   |   `-- marts/
|   `-- tests/
|-- data_cleaning.py
|-- data_profiling.py
|-- generate_keys.py
|-- requirements-baseline.txt
|-- requirements.txt
|-- .gitignore
`-- README.md
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| Data Profiling | Source data exploration and quality assessment |
| Data Cleaning | Source data preparation and validation |
| patientflow_dbt | SQL transformations, data modeling, and testing |
| ml/config | Feature definitions and experiment configuration |
| ml/src | Machine learning and analytical workflows |
| ml/tests | Automated Python regression tests |
| dashboard | Interactive analytics and visualization |
| dashboard/data | Exported aggregate analytical reports |
| docs | Architecture and technical documentation |

The modular project structure separates data preparation,
analytics engineering, machine learning, validation,
and presentation responsibilities.

This separation supports maintainability, reproducibility,
testing, and future project extensions.

Private authentication keys, credentials, raw patient
records, and generated model artifacts are not intended
for inclusion in the public repository.

## 18. Reproducibility and Installation

PatientFlow AI separates the public dashboard
environment from the full analytics and machine
learning development environment.

The project was developed and tested using
Python 3.10.11 on Windows.

### 18.1 Clone the Repository

```powershell
git clone https://github.com/PaktinunW/patientflow-ai.git
cd patientflow-ai
```

### 18.2 Run the Dashboard Locally

Create and activate a dedicated virtual environment.

```powershell
python -m venv .venv-dashboard
.\.venv-dashboard\Scripts\Activate.ps1
python -m pip install -r dashboard/requirements.txt
python -m pip check
```

Launch the Streamlit application.

```powershell
python -m streamlit run dashboard/app.py
```

The dashboard uses exported aggregate reports
included in the repository.

Snowflake credentials and raw appointment records
are not required to run the public dashboard.

### 18.3 Full Analytics Environment

Create a separate virtual environment using
Python 3.10.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

The full analytics workflow requires:

- Access to the original public appointment dataset
- A configured Snowflake account
- Appropriate database and schema permissions
- A configured dbt Snowflake profile
- Secure authentication configuration
- Source data preparation and loading

Authentication credentials and private keys
must remain outside the public repository.

### 18.4 Analytics Engineering Validation

After configuring Snowflake and loading the
source data, run the following commands.

```powershell
cd patientflow_dbt
dbt debug
dbt build
dbt docs generate
dbt docs serve
```

The dbt documentation provides model descriptions,
column documentation, and data lineage.

### 18.5 Machine Learning Regression Tests

From the repository root, run:

```powershell
python -m pytest ml/tests -q --tb=short
```

### 18.6 Validation Results

| Validation Component | Result |
|---|---:|
| Python regression tests | 308 passed |
| dbt data tests | 198 passed |
| Total automated tests passed | 506 |
| Failed tests | 0 |
| Dependency consistency check | Passed |
| Local dashboard verification | Passed |
| Public dashboard verification | Passed |

These results reflect the tested development
environment and project version.

Reproducing the complete analytical workflow
requires equivalent source data, configuration,
dependencies, and warehouse access.

Passing automated tests does not establish
clinical validity or production readiness.

## 19. Limitations and Future Enhancements

### 19.1 Data Limitations

- The dataset represents historical medical appointments
  collected in 2016.
- The dataset does not represent the current operations
  of any specific healthcare organization.
- Historical feature availability and source timezone
  cannot be independently verified.
- Patient characteristics may not fully capture
  socioeconomic or healthcare access barriers.
- Observational associations do not establish causality.

### 19.2 Machine Learning Limitations

- Overall model discrimination remains modest.
- Predictive performance may vary across patient groups.
- Subgroup fairness disparities remain unresolved.
- Late bookings are excluded from the day-before
  prediction workflow.
- A fixed probability threshold does not guarantee
  a fixed outreach workload.
- External validation has not been performed.

### 19.3 Business and Operational Limitations

- Financial benefits are based on hypothetical scenarios.
- Intervention effectiveness has not been independently
  established.
- Actual outreach costs may differ across organizations.
- The proposed workflow has not been evaluated through
  a prospective operational trial.
- The dashboard does not provide real-time predictions.

### 19.4 Future Enhancements

Potential extensions include:

| Enhancement | Objective |
|---|---|
| External validation | Evaluate performance across healthcare systems |
| Probability calibration | Improve probability reliability |
| Capacity-based targeting | Align outreach volume with available resources |
| Fairness mitigation | Investigate and reduce subgroup disparities |
| Data drift monitoring | Detect changes in patient and scheduling patterns |
| Model monitoring | Track predictive performance over time |
| Automated data pipelines | Improve workflow orchestration |
| CI/CD | Automate testing and deployment validation |
| Model registry | Support model versioning and governance |
| Prospective evaluation | Assess real-world intervention effectiveness |

### 19.5 Research and Deployment Disclaimer

PatientFlow AI is an independent educational and
research portfolio project.

It is not affiliated with Dana-Farber Cancer Institute
or any other healthcare organization.

The project is not intended for clinical diagnosis,
treatment recommendations, or autonomous patient
management.

Any real-world implementation would require
independent validation, privacy and security assessment,
institutional governance, and appropriate human oversight.

## 20. Author

**Paktinun Worawittayarass**

Healthcare Analytics | Business Analytics |
Analytics Engineering | Artificial Intelligence

### Technical Competencies Demonstrated

- Python and SQL
- Snowflake Cloud Data Warehouse
- dbt Analytics Engineering
- Data Quality and Governance
- Machine Learning and Predictive Analytics
- Explainable AI and SHAP
- Responsible AI and Fairness Evaluation
- Business Impact and Financial Simulation
- Interactive Dashboard Development
- Git and GitHub
- Application Deployment

### Project Links

- [Live Interactive Dashboard](https://patientflow-ai.streamlit.app/)
- [GitHub Repository](https://github.com/PaktinunW/patientflow-ai)
- [GitHub Profile](https://github.com/PaktinunW)

---

PatientFlow AI | Healthcare Intelligence |
Predictive Analytics | Responsible AI