
"""Execute machine learning experiments for PatientFlow AI."""

import argparse
import json
import re
import shutil
import tempfile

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



def validate_artifact_inputs(
    ranked_results,
    fitted_pipelines,
    run_id,
):
    """Validate artifact identifiers and consistency."""

    if not isinstance(run_id, str) or not re.fullmatch(
        r"[A-Za-z0-9_-]+", run_id
    ):
        raise ValueError("Invalid run ID.")

    reserved_names = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *{f"COM{i}" for i in range(1, 10)},
        *{f"LPT{i}" for i in range(1, 10)},
    }

    if run_id.upper() in reserved_names:
        raise ValueError("Invalid run ID.")

    if ranked_results.empty:
        raise ValueError("Experiment results are empty.")

    if not fitted_pipelines:
        raise ValueError("No fitted pipelines.")

    if "experiment_id" not in ranked_results.columns:
        raise ValueError("Missing experiment_id column.")

    experiment_ids = ranked_results[
        "experiment_id"
    ].tolist()

    for experiment_id in [
        *experiment_ids,
        *fitted_pipelines.keys(),
    ]:
        if not isinstance(
            experiment_id, str
        ) or not re.fullmatch(
            r"EXP-[0-9]+", experiment_id
        ):
            raise ValueError("Invalid experiment ID.")

    if len(experiment_ids) != len(set(experiment_ids)):
        raise ValueError("Duplicate experiment IDs.")

    if set(experiment_ids) != set(fitted_pipelines):
        raise ValueError(
            "Experiment results and fitted pipelines do not match."
        )

    return experiment_ids


def validate_generated_artifacts(
    report_path,
    model_directory,
    experiment_ids,
):
    """Verify that all expected artifacts exist."""

    if not report_path.is_file():
        raise RuntimeError("Experiment report is missing.")

    if report_path.stat().st_size == 0:
        raise RuntimeError("Experiment report is empty.")

    expected_models = {
        f"{experiment_id}.joblib"
        for experiment_id in experiment_ids
    }

    actual_models = {
        path.name
        for path in model_directory.iterdir()
        if path.is_file()
    }

    if actual_models != expected_models:
        raise RuntimeError("Model artifacts are incomplete.")

    for model_name in expected_models:

        model_path = model_directory / model_name

        if model_path.stat().st_size == 0:
            raise RuntimeError(
                f"Empty model artifact: {model_name}"
            )


def save_experiment_results(
    ranked_results,
    fitted_pipelines,
    run_id,
):
    """Save experiment artifacts with rollback protection."""

    experiment_ids = validate_artifact_inputs(
        ranked_results,
        fitted_pipelines,
        run_id,
    )

    model_directory = MODELS_DIR / run_id
    report_directory = REPORTS_DIR / run_id

    MODELS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        model_directory.exists()
        or report_directory.exists()
    ):
        raise FileExistsError(
            f"Experiment run already exists: {run_id}"
        )

    staging_models = None
    staging_reports = None

    published_models = False
    published_reports = False

    try:

        staging_models = Path(
            tempfile.mkdtemp(
                prefix=".staging-",
                dir=MODELS_DIR,
            )
        )

        staging_reports = Path(
            tempfile.mkdtemp(
                prefix=".staging-",
                dir=REPORTS_DIR,
            )
        )

        staging_report_path = (
            staging_reports
            / "experiment_results.csv"
        )

        ranked_results.to_csv(
            staging_report_path,
            index=False,
        )

        for experiment_id, pipeline in (
            fitted_pipelines.items()
        ):

            model_path = (
                staging_models
                / f"{experiment_id}.joblib"
            )

            joblib.dump(
                pipeline,
                model_path,
                compress=3,
            )

        validate_generated_artifacts(
            staging_report_path,
            staging_models,
            experiment_ids,
        )

        manifest = {
            "schema_version": 1,
            "run_id": run_id,
            "status": "completed",
            "completed_at_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "experiment_count": len(experiment_ids),
            "experiment_ids": experiment_ids,
            "report_file": "experiment_results.csv",
            "model_files": [
                f"{experiment_id}.joblib"
                for experiment_id in experiment_ids
            ],
            "evaluation_split": "Validation",
            "final_testing_performed": False,
        }

        model_directory.mkdir(exist_ok=False)
        published_models = True

        report_directory.mkdir(exist_ok=False)
        published_reports = True

        for artifact in staging_models.iterdir():

            artifact.rename(
                model_directory / artifact.name
            )

        report_path = (
            report_directory
            / "experiment_results.csv"
        )

        staging_report_path.rename(report_path)

        validate_generated_artifacts(
            report_path,
            model_directory,
            experiment_ids,
        )

        temporary_manifest = (
            staging_reports / "manifest.json"
        )

        with temporary_manifest.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                manifest,
                file,
                indent=4,
            )

        temporary_manifest.rename(
            report_directory / "manifest.json"
        )

        return report_path, model_directory

    except BaseException:

        if published_reports:
            shutil.rmtree(
                report_directory,
                ignore_errors=True,
            )

        if published_models:
            shutil.rmtree(
                model_directory,
                ignore_errors=True,
            )

        raise

    finally:

        if staging_models is not None:
            shutil.rmtree(
                staging_models,
                ignore_errors=True,
            )

        if staging_reports is not None:
            shutil.rmtree(
                staging_reports,
                ignore_errors=True,
            )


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
    print(
        f"Manifest saved: "
        f"{report_path.parent / 'manifest.json'}"
    )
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
