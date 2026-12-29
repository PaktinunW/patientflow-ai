"""Export aggregate reports for the public PatientFlow AI dashboard."""

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_ID = (
    "20261229T020602611726Z_"
    "c6cc25e3e0e546b390a5f98604326afc"
)

SOURCE_DIR = PROJECT_ROOT / "ml" / "reports" / RUN_ID
OUTPUT_DIR = PROJECT_ROOT / "dashboard" / "data"

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "average_precision",
    "brier_score",
]

REPORTS = {
    "experiment_results.csv": [
        "rank",
        "experiment_id",
        "feature_set",
        "model_name",
        *METRICS,
    ],

    "final_test_metrics.csv": [
        "experiment_id",
        "model_name",
        "feature_set",
        "evaluation_split",
        *METRICS,
        "threshold",
        "total_records",
        "positive_rate",
        "true_negative",
        "false_positive",
        "false_negative",
        "true_positive",
        "outreach_count",
        "outreach_rate",
    ],

    "threshold_results.csv": [
        "threshold",
        "precision",
        "recall",
        "f1",
        "outreach_count",
        "outreach_rate",
    ],

    "patient_generalizability.csv": [
        "group",
        "total_records",
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "outreach_rate",
    ],

    "fairness_disparities.csv": [
        "dimension",
        "evaluated_groups",
        "excluded_groups",
        "recall_gap",
        "precision_gap",
        "false_positive_rate_gap",
        "outreach_rate_gap",
    ],

    "shap/shap_original_feature_importance.csv": [
        "feature",
        "transformed_columns",
        "mean_abs_shap",
        "mean_shap",
    ],

    "business/roi_scenarios.csv": [
        "scenario",
        "appointment_value",
        "outreach_unit_cost",
        "intervention_effectiveness",
        "expected_recovered_appointments",
        "expected_random_recovered_appointments",
        "recovered_contribution",
        "total_outreach_cost",
        "estimated_net_benefit",
        "random_net_benefit",
        "incremental_benefit_vs_random",
        "outreach_only_roi_pct",
        "break_even_effectiveness_pct",
        "simulation_only",
    ],
}

ALLOWED_TEXT = {
    "experiment_id": {
        f"EXP-{i:02d}" for i in range(1, 9)
    },
    "feature_set": {
        "scheduling_baseline", "extended"
    },
    "model_name": {
        "dummy",
        "logistic_regression",
        "random_forest",
        "xgboost",
    },
    "evaluation_split": {"Testing"},
    "group": {
    "All Appointments",
    "Seen in Training",
    "Unseen in Training",
    },

    "dimension": {
        "AGE_GROUP",
        "GENDER",
        "HANDICAP",
        "NEIGHBOURHOOD",
        "SCHOLARSHIP",
    },
    "feature": {
        "AGE",
        "WAITING_DAYS",
        "NEIGHBOURHOOD",
        "SCHEDULED_HOUR",
        "APPOINTMENT_WEEKDAY",
        "SCHOLARSHIP",
        "ALCOHOLISM",
        "CHRONIC_CONDITION_COUNT",
        "DIABETES",
        "GENDER",
        "HYPERTENSION",
        "HANDICAP",
        "HAS_CHRONIC_CONDITION",
    },
    "scenario": {
        "Conservative",
        "Base Case",
        "Optimistic",
    },
}


def validate_report(df, filename):

    if df.empty:
        raise ValueError(f"Empty report: {filename}")

    for column in df.columns:

        if column in ALLOWED_TEXT:

            if not df[column].isin(
                ALLOWED_TEXT[column]
            ).all():
                raise ValueError(
                    f"Unexpected values: {filename}/{column}"
                )

        elif column == "simulation_only":

            if not df[column].astype(str).str.lower().eq(
                "true"
            ).all():
                raise ValueError(
                    "ROI must be identified as simulation."
                )

        else:

            values = pd.to_numeric(
                df[column], errors="raise"
            )

            if not np.isfinite(
                values.to_numpy(dtype=float)
            ).all():
                raise ValueError(
                    f"Invalid numeric data: {filename}/{column}"
                )


def main():

    prepared_reports = {}

    print("=" * 65)
    print("PatientFlow AI - Dashboard Data Export")
    print("=" * 65)

    for relative_path, columns in REPORTS.items():

        source = SOURCE_DIR / relative_path

        if not source.is_file():
            raise FileNotFoundError(source)

        df = pd.read_csv(source)

        missing = set(columns) - set(df.columns)

        if missing:
            raise ValueError(
                f"{source.name}: Missing columns {sorted(missing)}"
            )

        public_df = df[columns].copy()

        validate_report(public_df, source.name)

        prepared_reports[source.name] = public_df

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename, df in prepared_reports.items():

        destination = OUTPUT_DIR / filename

        df.to_csv(destination, index=False)

        print(
            f"PASS | {filename} | "
            f"{len(df)} rows | "
            f"{len(df.columns)} columns"
        )

    print("=" * 65)
    print(f"Reports exported: {len(prepared_reports)}")
    print("Column allowlist validation: PASS")
    print("Report value validation: PASS")
    print("Dashboard data export completed.")
    print("Manual publication review still required.")
    print("=" * 65)


if __name__ == "__main__":
    main()