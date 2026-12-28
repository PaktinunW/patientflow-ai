"""Unit tests for PatientFlow AI experiment runner."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ml.src import experiment_runner as runner
from ml.src.model_factory import SUPPORTED_MODELS


@pytest.fixture
def config():
    """Create an isolated synthetic configuration."""

    return {
        "prediction": {
            "target": "NO_SHOW_FLAG",
        },
        "dataset_split": {
            "column": "DATASET_SPLIT",
            "train": "Training",
            "validation": "Validation",
            "test": "Testing",
        },
        "identifiers": [
            "APPOINTMENT_ID",
            "PATIENT_ID",
        ],
        "temporal_columns": [
            "APPOINTMENT_DATE",
            "SCHEDULED_AT",
        ],
        "excluded_features": [
            "SMS_RECEIVED",
        ],
        "reproducibility": {
            "random_state": 42,
        },
        "evaluation": {
            "primary_metric": "average_precision",
        },
        "feature_sets": {
            "scheduling_baseline": {
                "numerical": ["WAITING_DAYS"],
                "categorical": ["APPOINTMENT_WEEKDAY"],
                "binary": [],
            },
            "extended": {
                "numerical": [
                    "WAITING_DAYS",
                    "AGE",
                ],
                "categorical": [
                    "APPOINTMENT_WEEKDAY",
                ],
                "binary": [
                    "HYPERTENSION",
                ],
            },
        },
    }


def make_dataset(split_label, start_id, rows=40):
    """Create synthetic appointment records."""

    index = np.arange(rows)

    return pd.DataFrame(
        {
            "APPOINTMENT_ID": start_id + index,
            "PATIENT_ID": start_id + index,
            "DATASET_SPLIT": split_label,
            "WAITING_DAYS": index % 15,
            "APPOINTMENT_WEEKDAY": np.where(
                index % 2 == 0,
                "Monday",
                "Tuesday",
            ),
            "AGE": 20 + index % 50,
            "HYPERTENSION": index % 2,
            "NO_SHOW_FLAG": index % 2,
        }
    )


@pytest.fixture
def train_df():
    return make_dataset("Training", 1000)


@pytest.fixture
def validation_df():
    return make_dataset("Validation", 2000)


@pytest.fixture
def experiment(config):
    return runner.build_experiment_plan(config)[0]


# --------------------------------------------------
# Experiment plan
# --------------------------------------------------


def test_experiment_count(config):

    plan = runner.build_experiment_plan(config)

    assert len(plan) == 8


def test_unique_experiment_ids(config):

    plan = runner.build_experiment_plan(config)

    ids = [
        experiment["experiment_id"]
        for experiment in plan
    ]

    assert len(ids) == len(set(ids))


def test_experiment_id_sequence(config):

    plan = runner.build_experiment_plan(config)

    expected = [
        f"EXP-{number:02d}"
        for number in range(1, 9)
    ]

    assert [
        experiment["experiment_id"]
        for experiment in plan
    ] == expected


def test_all_experiment_combinations(config):

    plan = runner.build_experiment_plan(config)

    expected = {
        (feature_set, model)
        for feature_set in config["feature_sets"]
        for model in SUPPORTED_MODELS
    }

    actual = {
        (
            experiment["feature_set"],
            experiment["model_name"],
        )
        for experiment in plan
    }

    assert actual == expected


def test_empty_experiment_plan(config):

    config["feature_sets"] = {}

    with pytest.raises(
        ValueError,
        match="Experiment plan is empty",
    ):
        runner.build_experiment_plan(config)


# --------------------------------------------------
# Dataset isolation
# --------------------------------------------------


def test_valid_experiment_datasets(
    train_df,
    validation_df,
    config,
):

    runner.validate_experiment_datasets(
        train_df,
        validation_df,
        config,
    )


@pytest.mark.parametrize(
    "split_label",
    ["Validation", "Testing", "Invalid", None],
)
def test_reject_invalid_training_split(
    train_df,
    validation_df,
    config,
    split_label,
):

    train_df["DATASET_SPLIT"] = split_label

    with pytest.raises(
        ValueError,
        match="Only training records",
    ):
        runner.validate_experiment_datasets(
            train_df,
            validation_df,
            config,
        )


@pytest.mark.parametrize(
    "split_label",
    ["Training", "Testing", "Invalid", None],
)
def test_reject_invalid_validation_split(
    train_df,
    validation_df,
    config,
    split_label,
):

    validation_df["DATASET_SPLIT"] = split_label

    with pytest.raises(
        ValueError,
        match="Only validation records",
    ):
        runner.validate_experiment_datasets(
            train_df,
            validation_df,
            config,
        )


def test_reject_mixed_training_split(
    train_df,
    validation_df,
    config,
):

    train_df.loc[0, "DATASET_SPLIT"] = "Testing"

    with pytest.raises(ValueError):
        runner.validate_experiment_datasets(
            train_df,
            validation_df,
            config,
        )


def test_reject_mixed_validation_split(
    train_df,
    validation_df,
    config,
):

    validation_df.loc[0, "DATASET_SPLIT"] = "Testing"

    with pytest.raises(ValueError):
        runner.validate_experiment_datasets(
            train_df,
            validation_df,
            config,
        )


def test_empty_training_dataset(
    train_df,
    validation_df,
    config,
):

    with pytest.raises(
        ValueError,
        match="Training dataset is empty",
    ):
        runner.validate_experiment_datasets(
            train_df.iloc[0:0],
            validation_df,
            config,
        )


def test_empty_validation_dataset(
    train_df,
    validation_df,
    config,
):

    with pytest.raises(
        ValueError,
        match="Validation dataset is empty",
    ):
        runner.validate_experiment_datasets(
            train_df,
            validation_df.iloc[0:0],
            config,
        )


def test_overlapping_appointment_ids(
    train_df,
    validation_df,
    config,
):

    validation_df.loc[0, "APPOINTMENT_ID"] = (
        train_df.loc[0, "APPOINTMENT_ID"]
    )

    with pytest.raises(
        ValueError,
        match="Overlapping appointment IDs",
    ):
        runner.validate_experiment_datasets(
            train_df,
            validation_df,
            config,
        )


# --------------------------------------------------
# Target validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "invalid_target",
    [2, -1, 0.5, None, np.nan],
)
@pytest.mark.parametrize(
    "dataset_name",
    ["train", "validation"],
)
def test_invalid_target_values(
    train_df,
    validation_df,
    config,
    invalid_target,
    dataset_name,
):

    datasets = {
        "train": train_df,
        "validation": validation_df,
    }

    dataset = datasets[dataset_name]

    dataset["NO_SHOW_FLAG"] = (
        dataset["NO_SHOW_FLAG"].astype(object)
    )

    dataset.loc[0, "NO_SHOW_FLAG"] = invalid_target

    with pytest.raises(
        ValueError,
        match="Invalid target values",
    ):
        runner.validate_experiment_datasets(
            train_df,
            validation_df,
            config,
        )


@pytest.mark.parametrize("target_value", [0, 1])
@pytest.mark.parametrize(
    "dataset_name",
    ["train", "validation"],
)
def test_single_class_target(
    train_df,
    validation_df,
    config,
    target_value,
    dataset_name,
):

    datasets = {
        "train": train_df,
        "validation": validation_df,
    }

    datasets[dataset_name]["NO_SHOW_FLAG"] = (
        target_value
    )

    with pytest.raises(
        ValueError,
        match="requires both target classes",
    ):
        runner.validate_experiment_datasets(
            train_df,
            validation_df,
            config,
        )


# --------------------------------------------------
# Threshold validation
# --------------------------------------------------


@pytest.mark.parametrize(
    "threshold",
    [0, 1, -0.1, 1.1, np.nan],
)
def test_invalid_threshold(
    train_df,
    validation_df,
    config,
    experiment,
    threshold,
):

    with pytest.raises(
        ValueError,
        match="Invalid threshold",
    ):
        runner.run_experiment(
            train_df,
            validation_df,
            config,
            experiment,
            threshold=threshold,
        )


# --------------------------------------------------
# Model integration
# --------------------------------------------------


@pytest.mark.parametrize(
    "model_name",
    SUPPORTED_MODELS,
)
@pytest.mark.parametrize(
    "feature_set_name",
    ["scheduling_baseline", "extended"],
)
def test_experiment_model_integration(
    train_df,
    validation_df,
    config,
    model_name,
    feature_set_name,
):

    experiment = {
        "experiment_id": "EXP-TEST",
        "feature_set": feature_set_name,
        "model_name": model_name,
    }

    pipeline, result = runner.run_experiment(
        train_df,
        validation_df,
        config,
        experiment,
    )

    assert callable(pipeline.predict_proba)

    assert result["experiment_id"] == "EXP-TEST"
    assert result["model_name"] == model_name
    assert result["feature_set"] == feature_set_name
    assert result["evaluation_split"] == "Validation"

    assert result["training_records"] == len(train_df)

    assert result["validation_records"] == len(
        validation_df
    )

    assert result["random_state"] == 42
    assert result["threshold"] == 0.5

    assert result["training_seconds"] >= 0
    assert result["evaluation_seconds"] >= 0

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
    ]:

        assert np.isfinite(result[metric])

        assert -1e-12 <= result[metric] <= 1 + 1e-12, (
        f"{metric} out of range: {result[metric]}"
        )


def test_custom_threshold(
    train_df,
    validation_df,
    config,
    experiment,
):

    _, result = runner.run_experiment(
        train_df,
        validation_df,
        config,
        experiment,
        threshold=0.3,
    )

    assert result["threshold"] == 0.3


# --------------------------------------------------
# Result ranking
# --------------------------------------------------


def test_average_precision_ranking(config):

    results = [
        {
            "experiment_id": "EXP-01",
            "average_precision": 0.40,
        },
        {
            "experiment_id": "EXP-02",
            "average_precision": 0.80,
        },
        {
            "experiment_id": "EXP-03",
            "average_precision": 0.60,
        },
    ]

    ranked = runner.rank_experiment_results(
        results,
        config,
    )

    assert ranked["experiment_id"].tolist() == [
        "EXP-02",
        "EXP-03",
        "EXP-01",
    ]

    assert ranked["rank"].tolist() == [1, 2, 3]


def test_brier_score_ranking(config):

    config["evaluation"]["primary_metric"] = (
        "brier_score"
    )

    results = [
        {
            "experiment_id": "EXP-01",
            "brier_score": 0.30,
        },
        {
            "experiment_id": "EXP-02",
            "brier_score": 0.10,
        },
        {
            "experiment_id": "EXP-03",
            "brier_score": 0.20,
        },
    ]

    ranked = runner.rank_experiment_results(
        results,
        config,
    )

    assert ranked["experiment_id"].tolist() == [
        "EXP-02",
        "EXP-03",
        "EXP-01",
    ]


def test_ranking_tie_breaker(config):

    results = [
        {
            "experiment_id": "EXP-02",
            "average_precision": 0.70,
        },
        {
            "experiment_id": "EXP-01",
            "average_precision": 0.70,
        },
    ]

    ranked = runner.rank_experiment_results(
        results,
        config,
    )

    assert ranked["experiment_id"].tolist() == [
        "EXP-01",
        "EXP-02",
    ]


def test_empty_results(config):

    with pytest.raises(
        ValueError,
        match="No experiment results",
    ):
        runner.rank_experiment_results([], config)


def test_missing_primary_metric(config):

    results = [
        {
            "experiment_id": "EXP-01",
            "accuracy": 0.80,
        }
    ]

    with pytest.raises(
        ValueError,
        match="Missing primary metric",
    ):
        runner.rank_experiment_results(
            results,
            config,
        )


# --------------------------------------------------
# Full experiment execution
# --------------------------------------------------


def test_run_all_experiments(
    train_df,
    validation_df,
    config,
):

    results, pipelines = runner.run_all_experiments(
        train_df,
        validation_df,
        config,
    )

    assert len(results) == 8
    assert len(pipelines) == 8

    assert set(results["experiment_id"]) == set(
        pipelines.keys()
    )

    assert results["rank"].tolist() == list(
        range(1, 9)
    )

    assert results[
        "average_precision"
    ].is_monotonic_decreasing

    assert results[
        "evaluation_split"
    ].eq("Validation").all()


# --------------------------------------------------
# Reproducibility
# --------------------------------------------------


@pytest.mark.parametrize(
    "model_name",
    SUPPORTED_MODELS,
)
def test_experiment_reproducibility(
    train_df,
    validation_df,
    config,
    model_name,
):

    experiment = {
        "experiment_id": "EXP-TEST",
        "feature_set": "scheduling_baseline",
        "model_name": model_name,
    }

    _, first = runner.run_experiment(
        train_df,
        validation_df,
        config,
        experiment,
    )

    _, second = runner.run_experiment(
        train_df,
        validation_df,
        config,
        experiment,
    )

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
    ]:

        assert first[metric] == pytest.approx(
            second[metric]
        )


# --------------------------------------------------
# Error handling
# --------------------------------------------------


def test_experiment_failure(
    train_df,
    validation_df,
    config,
    monkeypatch,
):

    def failing_experiment(*args, **kwargs):
        raise ValueError("Synthetic failure")

    monkeypatch.setattr(
        runner,
        "run_experiment",
        failing_experiment,
    )

    with pytest.raises(
        RuntimeError,
        match="Experiment EXP-01 failed",
    ) as error:

        runner.run_all_experiments(
            train_df,
            validation_df,
            config,
        )

    assert isinstance(
        error.value.__cause__,
        ValueError,
    )


# --------------------------------------------------
# Data integrity
# --------------------------------------------------


def test_experiment_inputs_not_modified(
    train_df,
    validation_df,
    config,
    experiment,
):

    original_train = train_df.copy(deep=True)

    original_validation = validation_df.copy(
        deep=True
    )

    original_config = deepcopy(config)

    original_experiment = deepcopy(experiment)

    runner.run_experiment(
        train_df,
        validation_df,
        config,
        experiment,
    )

    pd.testing.assert_frame_equal(
        train_df,
        original_train,
    )

    pd.testing.assert_frame_equal(
        validation_df,
        original_validation,
    )

    assert config == original_config

    assert experiment == original_experiment
