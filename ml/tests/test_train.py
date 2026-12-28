
"""Unit tests for PatientFlow AI training pipelines."""

import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from ml.src.data_loader import load_config

from ml.src.preprocessing import prepare_features

from ml.src.model_factory import SUPPORTED_MODELS

from ml.src.train import (
    build_training_pipeline,
    train_model,
)


FEATURE_SETS = (
    "scheduling_baseline",
    "extended",
)


@pytest.fixture
def config():
    """Load the project feature configuration."""

    return load_config()


@pytest.fixture
def training_df(config):
    """Create reproducible synthetic training data."""

    rng = np.random.default_rng(42)
    n = 100

    df = pd.DataFrame()

    for feature_set in config["feature_sets"].values():

        for column in feature_set.get("numerical", []):
            if column not in df:
                df[column] = rng.integers(1, 30, n)

        for column in feature_set.get("categorical", []):
            if column not in df:
                df[column] = rng.choice(
                    ["A", "B", "C"],
                    n,
                )

        for column in feature_set.get("binary", []):
            if column not in df:
                df[column] = rng.integers(0, 2, n)

    df[config["prediction"]["target"]] = np.tile(
        [0, 1],
        n // 2,
    )

    df[config["dataset_split"]["column"]] = (
        config["dataset_split"]["train"]
    )

    return df


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_pipeline_construction(
    config,
    feature_set,
    model_name,
):
    """Verify all supported pipeline combinations."""

    pipeline = build_training_pipeline(
        config,
        feature_set,
        model_name,
    )

    assert isinstance(pipeline, Pipeline)

    assert list(pipeline.named_steps) == [
        "preprocessor",
        "model",
    ]

    assert isinstance(
        pipeline.named_steps["preprocessor"],
        ColumnTransformer,
    )


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_model_fitting(
    config,
    training_df,
    feature_set,
    model_name,
):
    """Verify successful fitting for every combination."""

    pipeline = train_model(
        training_df,
        config,
        feature_set,
        model_name,
    )

    assert hasattr(
        pipeline.named_steps["model"],
        "classes_",
    )

    np.testing.assert_array_equal(
        pipeline.named_steps["model"].classes_,
        [0, 1],
    )


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_model_prediction(
    config,
    training_df,
    feature_set,
    model_name,
):
    """Verify binary prediction output."""

    pipeline = train_model(
        training_df,
        config,
        feature_set,
        model_name,
    )

    X, _ = prepare_features(
        training_df,
        config,
        feature_set,
    )

    predictions = pipeline.predict(X)

    assert predictions.shape == (len(X),)

    assert set(np.unique(predictions)).issubset(
        {0, 1}
    )


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
@pytest.mark.parametrize("feature_set", FEATURE_SETS)
def test_prediction_probability(
    config,
    training_df,
    feature_set,
    model_name,
):
    """Verify valid probability distributions."""

    pipeline = train_model(
        training_df,
        config,
        feature_set,
        model_name,
    )

    X, _ = prepare_features(
        training_df,
        config,
        feature_set,
    )

    probabilities = pipeline.predict_proba(X)

    assert probabilities.shape == (len(X), 2)

    assert np.isfinite(probabilities).all()

    assert (probabilities >= 0).all()

    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-6,
    )


@pytest.mark.parametrize(
    "invalid_split",
    ["Validation", "Testing", "Invalid", None],
)
def test_reject_non_training_data(
    config,
    training_df,
    invalid_split,
):
    """Prevent fitting on non-training records."""

    df = training_df.copy()

    split_column = config["dataset_split"]["column"]

    df[split_column] = invalid_split

    with pytest.raises(
        ValueError,
        match="Only training records",
    ):
        train_model(
            df,
            config,
            "scheduling_baseline",
            "logistic_regression",
        )


def test_reject_mixed_split(
    config,
    training_df,
):
    """Reject training data containing validation rows."""

    df = training_df.copy()

    split_column = config["dataset_split"]["column"]

    df.loc[0, split_column] = (
        config["dataset_split"]["validation"]
    )

    with pytest.raises(
        ValueError,
        match="Only training records",
    ):
        train_model(
            df,
            config,
            "scheduling_baseline",
            "logistic_regression",
        )


def test_empty_training_dataset(
    config,
    training_df,
):
    """Reject an empty training dataset."""

    empty_df = training_df.iloc[0:0].copy()

    with pytest.raises(
        ValueError,
        match="Training dataset is empty",
    ):
        train_model(
            empty_df,
            config,
            "scheduling_baseline",
            "logistic_regression",
        )


@pytest.mark.parametrize("target_value", [0, 1])
def test_single_class_target(
    config,
    training_df,
    target_value,
):
    """Reject targets containing only one class."""

    df = training_df.copy()

    df[config["prediction"]["target"]] = target_value

    with pytest.raises(
        ValueError,
        match="Training target must contain both classes",
    ):
        train_model(
            df,
            config,
            "scheduling_baseline",
            "logistic_regression",
        )


def test_unknown_feature_set(config):
    """Reject unsupported feature sets."""

    with pytest.raises(ValueError):
        build_training_pipeline(
            config,
            "unknown_feature_set",
            "logistic_regression",
        )


def test_unknown_model(config):
    """Reject unsupported model names."""

    with pytest.raises(ValueError):
        build_training_pipeline(
            config,
            "scheduling_baseline",
            "unknown_model",
        )


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_reproducibility(
    config,
    training_df,
    model_name,
):
    """Verify reproducible prediction probabilities."""

    pipeline_a = train_model(
        training_df,
        config,
        "scheduling_baseline",
        model_name,
    )

    pipeline_b = train_model(
        training_df,
        config,
        "scheduling_baseline",
        model_name,
    )

    X, _ = prepare_features(
        training_df,
        config,
        "scheduling_baseline",
    )

    np.testing.assert_allclose(
        pipeline_a.predict_proba(X),
        pipeline_b.predict_proba(X),
        rtol=1e-6,
        atol=1e-6,
    )


def test_training_data_not_modified(
    config,
    training_df,
):
    """Ensure training does not mutate the input data."""

    original = training_df.copy(deep=True)

    train_model(
        training_df,
        config,
        "extended",
        "logistic_regression",
    )

    pd.testing.assert_frame_equal(
        training_df,
        original,
    )
