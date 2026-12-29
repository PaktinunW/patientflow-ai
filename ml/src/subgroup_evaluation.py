
"""Evaluate patient generalizability and subgroup fairness."""

import json

import joblib
import numpy as np
import pandas as pd

from ml.src.data_loader import (
    PROJECT_ROOT,
    load_config,
    load_dataset,
    split_dataset,
)

from ml.src.preprocessing import prepare_features
from ml.src.evaluate import calculate_metrics

from ml.src.final_evaluation import (
    RUN_ID,
    EXPERIMENT_ID,
    FEATURE_SET,
    THRESHOLD,
    EXPECTED_TEST_RECORDS,
)


MIN_GROUP_SIZE = 100
MIN_CLASS_SIZE = 20


def evaluate_group(group, dimension, group_name):

    total = len(group)
    positives = int(group["NO_SHOW_FLAG"].sum())
    negatives = total - positives

    result = {
        "dimension": dimension,
        "group": str(group_name),
        "total_records": total,
        "positive_records": positives,
        "negative_records": negatives,
        "positive_rate": positives / total,
        "threshold": THRESHOLD,
    }

    if (
        total < MIN_GROUP_SIZE
        or positives < MIN_CLASS_SIZE
        or negatives < MIN_CLASS_SIZE
    ):
        result["status"] = "Insufficient Sample"
        return result

    metrics = calculate_metrics(
        group["NO_SHOW_FLAG"],
        group["predicted_probability"],
        threshold=THRESHOLD,
    )

    outreach_count = (
        metrics["true_positive"]
        + metrics["false_positive"]
    )

    result.update(metrics)

    result.update({
        "outreach_count": outreach_count,
        "outreach_rate": outreach_count / total,
        "false_positive_rate": (
            metrics["false_positive"] / negatives
        ),
        "false_negative_rate": (
            metrics["false_negative"] / positives
        ),
        "status": "Evaluated",
    })

    return result


def main():

    config = load_config()

    report_dir = PROJECT_ROOT / "ml" / "reports" / RUN_ID
    model_dir = PROJECT_ROOT / "ml" / "models" / RUN_ID

    with (report_dir / "final_model_selection.json").open(
        "r", encoding="utf-8"
    ) as file:
        selection = json.load(file)

    if (
        selection["run_id"] != RUN_ID
        or selection["experiment_id"] != EXPERIMENT_ID
        or selection["feature_set"] != FEATURE_SET
        or selection["threshold"] != THRESHOLD
    ):
        raise ValueError("Locked model configuration mismatch.")

    pipeline = joblib.load(
        model_dir / f"{EXPERIMENT_ID}.joblib"
    )

    dataset = load_dataset()
    datasets = split_dataset(dataset, config)

    train_df = datasets["train"]
    test_df = datasets["test"].copy()

    if len(test_df) != EXPECTED_TEST_RECORDS:
        raise ValueError("Unexpected test record count.")

    X_test, y_test = prepare_features(
        test_df,
        config,
        FEATURE_SET,
    )

    classes = np.asarray(pipeline.classes_)

    if set(classes.tolist()) != {0, 1}:
        raise ValueError("Invalid model classes.")

    positive_index = np.where(classes == 1)[0][0]

    probabilities = pipeline.predict_proba(
        X_test
    )[:, positive_index]

    test_df["predicted_probability"] = probabilities

    overall = evaluate_group(
        test_df, "Overall", "All Appointments"
    )

    # Reconcile with the original final evaluation.
    final_metrics = pd.read_csv(
        report_dir / "final_test_metrics.csv"
    ).iloc[0]

    for metric in [
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "brier_score",
        "true_positive",
        "false_positive",
        "true_negative",
        "false_negative",
    ]:
        if not np.isclose(
            overall[metric],
            final_metrics[metric],
            atol=1e-6,
            rtol=0,
        ):
            raise ValueError(
                f"Final evaluation mismatch: {metric}"
            )

    # Patient generalizability.
    training_patients = set(
        train_df["PATIENT_ID"].unique()
    )

    test_df["patient_exposure"] = np.where(
        test_df["PATIENT_ID"].isin(training_patients),
        "Seen in Training",
        "Unseen in Training",
    )

    generalizability_results = [overall]

    for name, group in test_df.groupby(
        "patient_exposure"
    ):
        generalizability_results.append(
            evaluate_group(
                group,
                "Patient Exposure",
                name,
            )
        )

    generalizability_df = pd.DataFrame(
        generalizability_results
    )

    # Subgroup fairness.
    fairness_results = []

    subgroup_columns = config["evaluation"][
        "fairness"
    ]["subgroup_columns"]

    for column in subgroup_columns:

        if column not in test_df.columns:
            raise ValueError(
                f"Missing subgroup column: {column}"
            )

        for name, group in test_df.groupby(
            column,
            dropna=False,
        ):
            fairness_results.append(
                evaluate_group(
                    group,
                    column,
                    name,
                )
            )

    fairness_df = pd.DataFrame(fairness_results)

    # Verify subgroup record reconciliation.
    for column in subgroup_columns:

        subgroup_total = fairness_df.loc[
            fairness_df["dimension"] == column,
            "total_records",
        ].sum()

        if subgroup_total != len(test_df):
            raise ValueError(
                f"Subgroup reconciliation failed: {column}"
            )

    # Summarize metric disparities.
    disparity_results = []

    for dimension, group in fairness_df.groupby(
        "dimension"
    ):

        valid = group.loc[
            group["status"] == "Evaluated"
        ]

        if len(valid) < 2:
            continue

        disparity_results.append({
            "dimension": dimension,
            "evaluated_groups": len(valid),
            "excluded_groups": len(group) - len(valid),
            "recall_gap": (
                valid["recall"].max()
                - valid["recall"].min()
            ),
            "precision_gap": (
                valid["precision"].max()
                - valid["precision"].min()
            ),
            "false_positive_rate_gap": (
                valid["false_positive_rate"].max()
                - valid["false_positive_rate"].min()
            ),
            "outreach_rate_gap": (
                valid["outreach_rate"].max()
                - valid["outreach_rate"].min()
            ),
        })

    disparity_df = pd.DataFrame(disparity_results)

    generalizability_df.to_csv(
        report_dir / "patient_generalizability.csv",
        index=False,
    )

    fairness_df.to_csv(
        report_dir / "subgroup_fairness.csv",
        index=False,
    )

    disparity_df.to_csv(
        report_dir / "fairness_disparities.csv",
        index=False,
    )

    display_columns = [
        "group",
        "total_records",
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "outreach_rate",
        "status",
    ]

    print("=" * 75)
    print("PatientFlow AI - Patient Generalizability")
    print("=" * 75)

    print(
        generalizability_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nFairness Disparity Summary")
    print("-" * 75)

    print(
        disparity_df.round(4).to_string(index=False)
    )

    print("\nSubgroup Evaluation Status")

    print(
        fairness_df.groupby(
            ["dimension", "status"]
        ).size().to_string()
    )

    print("=" * 75)
    print("Final evaluation reconciliation: PASS")
    print("Subgroup record reconciliation: PASS")
    print("Patient generalizability completed.")
    print("Fairness analysis completed.")
    print("Model retraining performed: False")
    print("Threshold tuning performed: False")


if __name__ == "__main__":
    main()
