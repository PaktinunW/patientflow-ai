
"""Run machine learning experiments for PatientFlow AI."""

from time import perf_counter

import pandas as pd

from ml.src.data_loader import (
    load_config,
    load_dataset,
    split_dataset,
)

from ml.src.preprocessing import prepare_features

from ml.src.model_factory import SUPPORTED_MODELS

from ml.src.train import train_model

from ml.src.evaluate import evaluate_model


def build_experiment_plan(config):
    """Build all configured experiment combinations."""

    experiments = []

    for feature_set_name in config["feature_sets"]:

        for model_name in SUPPORTED_MODELS:

            experiments.append(
                {
                    "experiment_id": (
                        f"EXP-{len(experiments) + 1:02d}"
                    ),
                    "feature_set": feature_set_name,
                    "model_name": model_name,
                }
            )

    if not experiments:
        raise ValueError("Experiment plan is empty.")

    return experiments


def validate_experiment_datasets(
    train_df,
    validation_df,
    config,
):
    """Validate training and validation dataset isolation."""

    split_config = config["dataset_split"]
    split_column = split_config["column"]

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if validation_df.empty:
        raise ValueError("Validation dataset is empty.")

    if not train_df[split_column].eq(
        split_config["train"]
    ).fillna(False).all():

        raise ValueError(
            "Only training records are allowed."
        )

    if not validation_df[split_column].eq(
        split_config["validation"]
    ).fillna(False).all():

        raise ValueError(
            "Only validation records are allowed."
        )

    train_ids = set(train_df["APPOINTMENT_ID"])
    validation_ids = set(
        validation_df["APPOINTMENT_ID"]
    )

    if train_ids & validation_ids:

        raise ValueError(
            "Overlapping appointment IDs detected."
        )

    target = config["prediction"]["target"]

    for name, subset in [
        ("Training", train_df),
        ("Validation", validation_df),
    ]:

        if not subset[target].isin([0, 1]).all():

            raise ValueError(
                f"Invalid target values in {name}."
            )

        if subset[target].nunique() != 2:

            raise ValueError(
                f"{name} requires both target classes."
            )


def run_experiment(
    train_df,
    validation_df,
    config,
    experiment,
    threshold=0.5,
):
    """Train and evaluate one experiment."""

    validate_experiment_datasets(
        train_df,
        validation_df,
        config,
    )

    if not 0 < threshold < 1:
        raise ValueError("Invalid threshold.")

    feature_set_name = experiment["feature_set"]
    model_name = experiment["model_name"]

    X_val, y_val = prepare_features(
        validation_df,
        config,
        feature_set_name,
    )

    training_start = perf_counter()

    pipeline = train_model(
        train_df,
        config,
        feature_set_name,
        model_name,
    )

    training_seconds = (
        perf_counter() - training_start
    )

    evaluation_start = perf_counter()

    metrics = evaluate_model(
        pipeline,
        X_val,
        y_val,
        threshold=threshold,
    )

    evaluation_seconds = (
        perf_counter() - evaluation_start
    )

    result = {
        "experiment_id": experiment["experiment_id"],
        "feature_set": feature_set_name,
        "model_name": model_name,
        "evaluation_split": "Validation",
        "training_records": len(train_df),
        "validation_records": len(validation_df),
        "random_state": config[
            "reproducibility"
        ]["random_state"],
        "training_seconds": training_seconds,
        "evaluation_seconds": evaluation_seconds,
        **metrics,
    }

    return pipeline, result


def rank_experiment_results(results, config):
    """Rank experiments using the primary metric."""

    if not results:
        raise ValueError("No experiment results.")

    results_df = pd.DataFrame(results)

    primary_metric = config[
        "evaluation"
    ]["primary_metric"]

    if primary_metric not in results_df.columns:

        raise ValueError(
            f"Missing primary metric: {primary_metric}"
        )

    ascending = primary_metric == "brier_score"

    results_df = results_df.sort_values(
        by=[primary_metric, "experiment_id"],
        ascending=[ascending, True],
    ).reset_index(drop=True)

    results_df.insert(
        0,
        "rank",
        range(1, len(results_df) + 1),
    )

    return results_df


def run_all_experiments(
    train_df,
    validation_df,
    config,
    threshold=0.5,
):
    """Run all experiments without using testing data."""

    validate_experiment_datasets(
        train_df,
        validation_df,
        config,
    )

    experiments = build_experiment_plan(config)

    results = []
    fitted_pipelines = {}

    for experiment in experiments:

        experiment_id = experiment["experiment_id"]

        print(
            f"\nRunning {experiment_id}: "
            f"{experiment['feature_set']} / "
            f"{experiment['model_name']}"
        )

        try:

            pipeline, result = run_experiment(
                train_df,
                validation_df,
                config,
                experiment,
                threshold=threshold,
            )

        except Exception as exc:

            raise RuntimeError(
                f"Experiment {experiment_id} failed."
            ) from exc

        results.append(result)

        fitted_pipelines[experiment_id] = pipeline

        print(
            "Average Precision: "
            f"{result['average_precision']:.4f}"
        )

        print(
            "Training time: "
            f"{result['training_seconds']:.2f}s"
        )

    ranked_results = rank_experiment_results(
        results,
        config,
    )

    return ranked_results, fitted_pipelines


if __name__ == "__main__":

    config = load_config()

    experiments = build_experiment_plan(config)

    print("=" * 65)
    print("PatientFlow AI - Experiment Runner Validation")
    print("=" * 65)

    print(f"Total experiments: {len(experiments)}")

    print(
        "Primary metric: "
        f"{config['evaluation']['primary_metric']}"
    )

    print(
        "Random state: "
        f"{config['reproducibility']['random_state']}"
    )

    for experiment in experiments:

        print(
            f"\nExperiment: "
            f"{experiment['experiment_id']}"
        )

        print(
            f"Feature set: "
            f"{experiment['feature_set']}"
        )

        print(
            f"Model: "
            f"{experiment['model_name']}"
        )

        print("Status: READY")

    print("=" * 65)
    print("Experiment plan validation completed.")
    print("Model fitting has not started.")
    print("Testing dataset reserved for final evaluation.")