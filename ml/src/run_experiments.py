
"""Execute machine learning experiments for PatientFlow AI."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import joblib

from ml.src.data_loader import (
    load_config,
    load_dataset,
    split_dataset,
)

from ml.src.experiment_runner import (
    build_experiment_plan,
    run_all_experiments,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODELS_DIR = PROJECT_ROOT / "ml" / "models"
REPORTS_DIR = PROJECT_ROOT / "ml" / "reports"



def create_run_id():
    """Create a collision-resistant experiment run identifier."""

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    unique_suffix = uuid4().hex

    return f"{timestamp}_{unique_suffix}"



def save_experiment_results(
    ranked_results,
    fitted_pipelines,
    run_id,
):
    """Save experiment metrics and fitted pipelines."""

    model_directory = MODELS_DIR / run_id
    report_directory = REPORTS_DIR / run_id

    model_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    report_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    report_path = (
        report_directory / "experiment_results.csv"
    )

    ranked_results.to_csv(
        report_path,
        index=False,
    )

    for experiment_id, pipeline in (
        fitted_pipelines.items()
    ):

        model_path = (
            model_directory
            / f"{experiment_id}.joblib"
        )

        joblib.dump(
            pipeline,
            model_path,
            compress=3,
        )

    return report_path, model_directory


def execute_experiments():
    """Execute training and validation experiments."""

    config = load_config()

    run_id = create_run_id()

    print("=" * 65)
    print("PatientFlow AI - Experiment Execution")
    print("=" * 65)

    print(f"Run ID: {run_id}")

    dataset = load_dataset()

    datasets = split_dataset(
        dataset,
        config,
    )

    train_df = datasets["train"]
    validation_df = datasets["validation"]

    del datasets
    del dataset

    print(f"Training records: {len(train_df):,}")
    print(
        f"Validation records: {len(validation_df):,}"
    )

    print(
        "Testing dataset excluded from experiments."
    )

    ranked_results, fitted_pipelines = (
        run_all_experiments(
            train_df,
            validation_df,
            config,
            threshold=0.5,
        )
    )

    report_path, model_directory = (
        save_experiment_results(
            ranked_results,
            fitted_pipelines,
            run_id,
        )
    )

    display_columns = [
        "rank",
        "experiment_id",
        "feature_set",
        "model_name",
        "average_precision",
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "brier_score",
    ]

    print("\n" + "=" * 65)
    print("Experiment Results")
    print("=" * 65)

    print(
        ranked_results[
            display_columns
        ].to_string(index=False)
    )

    print("\n" + "=" * 65)
    print(f"Report saved: {report_path}")
    print(f"Models saved: {model_directory}")
    print("Experiment execution completed.")
    print("Final testing has not been performed.")
    print("=" * 65)

    return ranked_results


def validate_execution_plan():
    """Validate the execution plan without training."""

    config = load_config()

    experiments = build_experiment_plan(config)

    print("=" * 65)
    print("PatientFlow AI - Execution Plan Validation")
    print("=" * 65)

    print(f"Total experiments: {len(experiments)}")

    print(
        "Primary metric: "
        f"{config['evaluation']['primary_metric']}"
    )

    print(f"Models directory: {MODELS_DIR}")
    print(f"Reports directory: {REPORTS_DIR}")

    print("Execution plan validation completed.")
    print("Snowflake dataset has not been loaded.")
    print("Model fitting has not started.")
    print("=" * 65)


def main():
    """Run validation or execute experiments."""

    parser = argparse.ArgumentParser(
        description=(
            "PatientFlow AI experiment execution"
        )
    )

    parser.add_argument(
        "--execute",
        action="store_true",
        help="Execute training and validation experiments.",
    )

    args = parser.parse_args()

    if args.execute:
        execute_experiments()
    else:
        validate_execution_plan()


if __name__ == "__main__":
    main()
