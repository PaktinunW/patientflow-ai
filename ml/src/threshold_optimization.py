
"""Optimize classification thresholds using validation data."""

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


def main():

    config = load_config()

    report_dir = PROJECT_ROOT / "ml" / "reports" / RUN_ID
    model_dir = PROJECT_ROOT / "ml" / "models" / RUN_ID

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

    results = pd.read_csv(
        report_dir / "experiment_results.csv"
    )

    best_model = results.sort_values("rank").iloc[0]

    experiment_id = best_model["experiment_id"]
    feature_set = best_model["feature_set"]
    model_name = best_model["model_name"]

    model_file = f"{experiment_id}.joblib"

    if model_file not in manifest["model_files"]:
        raise ValueError("Model missing from manifest.")

    pipeline = joblib.load(model_dir / model_file)

    dataset = load_dataset()
    datasets = split_dataset(dataset, config)

    validation_df = datasets["validation"]

    if len(validation_df) != best_model["validation_records"]:
        raise ValueError("Validation record count changed.")

    X_val, y_val = prepare_features(
        validation_df,
        config,
        feature_set,
    )

    classes = np.asarray(pipeline.classes_)

    if set(classes.tolist()) != {0, 1}:
        raise ValueError("Invalid model classes.")

    positive_index = np.where(classes == 1)[0][0]

    probabilities = pipeline.predict_proba(
        X_val
    )[:, positive_index]

    # Verify consistency with the original experiment.
    original_metrics = calculate_metrics(
        y_val, probabilities, threshold=0.5
    )

    if not np.isclose(
        original_metrics["average_precision"],
        best_model["average_precision"],
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("Original experiment metric mismatch.")

    threshold_results = []

    for threshold in np.linspace(0.05, 0.95, 19):

        metrics = calculate_metrics(
            y_val,
            probabilities,
            threshold=round(float(threshold), 2),
        )

        outreach_count = (
            metrics["true_positive"]
            + metrics["false_positive"]
        )

        outreach_rate = (
            outreach_count / metrics["total_records"]
        )

        threshold_results.append({
            "experiment_id": experiment_id,
            "feature_set": feature_set,
            "model_name": model_name,
            "evaluation_split": "Validation",
            **metrics,
            "outreach_count": outreach_count,
            "outreach_rate": outreach_rate,
        })

    threshold_df = pd.DataFrame(threshold_results)

    best_f1 = threshold_df.sort_values(
        ["f1", "outreach_count", "threshold"],
        ascending=[False, True, False],
    ).iloc[0]

    display_columns = [
        "threshold",
        "precision",
        "recall",
        "f1",
        "true_positive",
        "false_positive",
        "outreach_count",
        "outreach_rate",
    ]

    print("=" * 75)
    print("PatientFlow AI - Threshold Optimization")
    print("=" * 75)

    print(f"Experiment: {experiment_id}")
    print(f"Model: {model_name}")
    print(f"Feature set: {feature_set}")
    print(f"Validation records: {len(X_val):,}")

    print(
        threshold_df[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nBest F1 candidate:")
    print(best_f1[display_columns].to_string())

    output_path = (
        report_dir / "threshold_results.csv"
    )

    threshold_df.to_csv(output_path, index=False)

    print(f"\nReport saved: {output_path}")
    print("Threshold optimization completed.")
    print("Final threshold has not been selected.")
    print("Final testing has not been performed.")


if __name__ == "__main__":
    main()
