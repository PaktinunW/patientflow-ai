
"""Evaluate the locked PatientFlow AI model on held-out test data."""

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


RUN_ID = (
    "20261229T020602611726Z_"
    "c6cc25e3e0e546b390a5f98604326afc"
)

EXPERIMENT_ID = "EXP-08"
MODEL_NAME = "xgboost"
FEATURE_SET = "extended"
THRESHOLD = 0.40

EXPECTED_TEST_RECORDS = 13502


def main():

    config = load_config()

    report_dir = PROJECT_ROOT / "ml" / "reports" / RUN_ID
    model_dir = PROJECT_ROOT / "ml" / "models" / RUN_ID

    output_path = report_dir / "final_test_metrics.csv"
    selection_path = report_dir / "final_model_selection.json"

    if output_path.exists():
        raise FileExistsError(
            "Final evaluation already exists."
        )

    with (report_dir / "manifest.json").open(
        "r", encoding="utf-8"
    ) as file:
        manifest = json.load(file)

    if (
        manifest["status"] != "completed"
        or manifest["run_id"] != RUN_ID
        or manifest["evaluation_split"] != "Validation"
        or manifest["final_testing_performed"]
    ):
        raise ValueError("Invalid experiment manifest.")

    model_file = f"{EXPERIMENT_ID}.joblib"

    if model_file not in manifest["model_files"]:
        raise ValueError("Selected model not found.")

    results = pd.read_csv(
        report_dir / "experiment_results.csv"
    )

    selected = results.loc[
        results["experiment_id"] == EXPERIMENT_ID
    ]

    if len(selected) != 1:
        raise ValueError("Invalid experiment selection.")

    selected = selected.iloc[0]

    if (
        selected["model_name"] != MODEL_NAME
        or selected["feature_set"] != FEATURE_SET
    ):
        raise ValueError("Model configuration mismatch.")

    threshold_results = pd.read_csv(
        report_dir / "threshold_results.csv"
    )

    approved = threshold_results.loc[
        (threshold_results["experiment_id"] == EXPERIMENT_ID)
        & np.isclose(
            threshold_results["threshold"], THRESHOLD
        )
        & (
            threshold_results["evaluation_split"]
            == "Validation"
        )
    ]

    if len(approved) != 1:
        raise ValueError("Approved threshold not found.")

    selection = {
        "run_id": RUN_ID,
        "experiment_id": EXPERIMENT_ID,
        "model_name": MODEL_NAME,
        "feature_set": FEATURE_SET,
        "threshold": THRESHOLD,
        "prediction_time": config["prediction"]["prediction_time"],
        "selection_split": "Validation",
        "outreach_capacity_assumption": 0.20,
        "evaluation_split": "Testing",
    }

    # Lock the approved configuration before test evaluation.
    if selection_path.exists():
        with selection_path.open(
            "r", encoding="utf-8"
        ) as file:
            existing_selection = json.load(file)

        if existing_selection != selection:
            raise ValueError("Locked configuration mismatch.")

    else:
        with selection_path.open(
            "x", encoding="utf-8"
        ) as file:
            json.dump(selection, file, indent=4)

    pipeline = joblib.load(model_dir / model_file)

    dataset = load_dataset()
    datasets = split_dataset(dataset, config)

    test_df = datasets["test"]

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

    # No fitting or threshold tuning on test data.
    probabilities = pipeline.predict_proba(
        X_test
    )[:, positive_index]

    metrics = calculate_metrics(
        y_test,
        probabilities,
        threshold=THRESHOLD,
    )

    outreach_count = (
        metrics["true_positive"]
        + metrics["false_positive"]
    )

    outreach_rate = outreach_count / len(X_test)

    result = {
        "run_id": RUN_ID,
        "experiment_id": EXPERIMENT_ID,
        "model_name": MODEL_NAME,
        "feature_set": FEATURE_SET,
        "evaluation_split": "Testing",
        **metrics,
        "outreach_count": outreach_count,
        "outreach_rate": outreach_rate,
    }

    pd.DataFrame([result]).to_csv(
        output_path,
        index=False,
        mode="x",
    )

    print("=" * 65)
    print("PatientFlow AI - Final Model Evaluation")
    print("=" * 65)

    print(f"Experiment: {EXPERIMENT_ID}")
    print(f"Model: {MODEL_NAME}")
    print(f"Feature set: {FEATURE_SET}")
    print(f"Locked threshold: {THRESHOLD}")
    print(f"Testing records: {len(X_test):,}")

    print("-" * 65)

    for name, value in metrics.items():
        if isinstance(value, (float, np.floating)):
            print(f"{name:25}: {value:.6f}")
        else:
            print(f"{name:25}: {value}")

    print("-" * 65)
    print(f"Outreach count: {outreach_count:,}")
    print(f"Outreach rate: {outreach_rate:.2%}")

    print("=" * 65)
    print(f"Selection saved: {selection_path}")
    print(f"Report saved: {output_path}")
    print("Final model evaluation completed.")
    print("Model retraining performed: False")
    print("Test threshold tuning performed: False")


if __name__ == "__main__":
    main()
