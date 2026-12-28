
"""Unit tests for PatientFlow AI preprocessing."""

from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from ml.src.preprocessing import (
    get_feature_columns,
    prepare_features,
    build_preprocessor,
    validate_transformed_data,
)


# =========================================================
# Test Fixtures
# =========================================================

@pytest.fixture
def config():
    """Return synthetic feature configuration."""

    return {
        "prediction": {
            "target": "NO_SHOW_FLAG",
        },
        "dataset_split": {
            "column": "DATASET_SPLIT",
        },
        "identifiers": [
            "APPOINTMENT_ID",
            "PATIENT_ID",
        ],
        "temporal_columns": [
            "SCHEDULED_AT",
            "APPOINTMENT_DATE",
        ],
        "excluded_features": [
            "APPOINTMENT_ID",
            "PATIENT_ID",
            "NO_SHOW_FLAG",
            "DATASET_SPLIT",
            "SMS_RECEIVED",
        ],
        "feature_sets": {
            "scheduling_baseline": {
                "numerical": [
                    "WAITING_DAYS",
                    "SCHEDULED_HOUR",
                ],
                "categorical": [
                    "APPOINTMENT_WEEKDAY",
                ],
                "binary": [
                    "SAME_DAY_APPOINTMENT",
                ],
            },
        },
    }


@pytest.fixture
def training_data():
    """Return synthetic training records."""

    return pd.DataFrame({
        "APPOINTMENT_ID": [101, 102, 103, 104],
        "PATIENT_ID": ["P1", "P2", "P3", "P4"],
        "WAITING_DAYS": [0, 2, 4, 6],
        "SCHEDULED_HOUR": [8, 10, 12, 14],
        "APPOINTMENT_WEEKDAY": [
            "Mon", "Tue", "Mon", "Tue"
        ],
        "SAME_DAY_APPOINTMENT": [1, 0, 0, 0],
        "NO_SHOW_FLAG": [0, 1, 0, 1],
        "DATASET_SPLIT": ["Training"] * 4,
    })


@pytest.fixture
def validation_data():
    """Return synthetic validation records."""

    return pd.DataFrame({
        "APPOINTMENT_ID": [105, 106],
        "PATIENT_ID": ["P5", "P6"],
        "WAITING_DAYS": [10, 20],
        "SCHEDULED_HOUR": [9, 15],
        "APPOINTMENT_WEEKDAY": ["Wed", "Mon"],
        "SAME_DAY_APPOINTMENT": [0, 0],
        "NO_SHOW_FLAG": [1, 0],
        "DATASET_SPLIT": ["Validation"] * 2,
    })


# =========================================================
# Feature Configuration Tests
# =========================================================

def test_valid_feature_selection(config):

    features = get_feature_columns(
        config, "scheduling_baseline"
    )

    assert features == [
        "WAITING_DAYS",
        "SCHEDULED_HOUR",
        "APPOINTMENT_WEEKDAY",
        "SAME_DAY_APPOINTMENT",
    ]


def test_unknown_feature_set(config):

    with pytest.raises(
        ValueError, match="Unknown feature set"
    ):
        get_feature_columns(config, "invalid_set")


def test_empty_feature_set(config):

    modified = deepcopy(config)

    modified["feature_sets"]["empty"] = {
        "numerical": [],
        "categorical": [],
        "binary": [],
    }

    with pytest.raises(
        ValueError, match="Feature set is empty"
    ):
        get_feature_columns(modified, "empty")


def test_duplicate_features(config):

    modified = deepcopy(config)

    modified["feature_sets"][
        "scheduling_baseline"
    ]["numerical"].append("WAITING_DAYS")

    with pytest.raises(
        ValueError, match="Duplicate features"
    ):
        get_feature_columns(
            modified, "scheduling_baseline"
        )


@pytest.mark.parametrize(
    "forbidden_column",
    [
        "APPOINTMENT_ID",
        "PATIENT_ID",
        "SCHEDULED_AT",
        "APPOINTMENT_DATE",
        "NO_SHOW_FLAG",
        "DATASET_SPLIT",
        "SMS_RECEIVED",
    ],
)
def test_forbidden_features(config, forbidden_column):

    modified = deepcopy(config)

    modified["feature_sets"][
        "scheduling_baseline"
    ]["numerical"].append(forbidden_column)

    with pytest.raises(
        ValueError, match="Forbidden features"
    ):
        get_feature_columns(
            modified, "scheduling_baseline"
        )


# =========================================================
# Feature Preparation Tests
# =========================================================

def test_feature_target_separation(
    config, training_data
):

    X, y = prepare_features(
        training_data,
        config,
        "scheduling_baseline",
    )

    assert X.shape == (4, 4)
    assert len(y) == 4
    assert "NO_SHOW_FLAG" not in X.columns
    assert "PATIENT_ID" not in X.columns
    assert "APPOINTMENT_ID" not in X.columns
    assert y.tolist() == [0, 1, 0, 1]


def test_invalid_binary_values(
    config, training_data
):

    data = training_data.copy()
    data.loc[0, "SAME_DAY_APPOINTMENT"] = 2

    with pytest.raises(
        ValueError, match="Invalid binary values"
    ):
        prepare_features(
            data, config, "scheduling_baseline"
        )


@pytest.mark.parametrize(
    "column",
    ["WAITING_DAYS", "APPOINTMENT_WEEKDAY"],
)
def test_missing_feature_values(
    config, training_data, column
):

    data = training_data.copy()
    data.loc[0, column] = None

    with pytest.raises(
        ValueError, match="Missing feature values"
    ):
        prepare_features(
            data, config, "scheduling_baseline"
        )


# =========================================================
# Transformation Pipeline Tests
# =========================================================

def test_numerical_scaling(config, training_data):

    X, _ = prepare_features(
        training_data,
        config,
        "scheduling_baseline",
    )

    preprocessor = build_preprocessor(
        config, "scheduling_baseline"
    )

    transformed = preprocessor.fit_transform(X)

    np.testing.assert_allclose(
        transformed[:, :2].mean(axis=0),
        [0, 0],
        atol=1e-10,
    )

    np.testing.assert_allclose(
        transformed[:, :2].std(axis=0),
        [1, 1],
        atol=1e-10,
    )


def test_unseen_category_handling(
    config, training_data, validation_data
):

    X_train, _ = prepare_features(
        training_data,
        config,
        "scheduling_baseline",
    )

    X_val, _ = prepare_features(
        validation_data,
        config,
        "scheduling_baseline",
    )

    preprocessor = build_preprocessor(
        config, "scheduling_baseline"
    )

    preprocessor.fit(X_train)

    transformed = preprocessor.transform(X_val)

    encoder = (
        preprocessor
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    assert "Wed" not in encoder.categories_[0]

    categorical_slice = (
        preprocessor.output_indices_["categorical"]
    )

    assert np.all(
        transformed[0, categorical_slice] == 0
    )

    assert np.isfinite(transformed).all()


def test_training_only_fitting(
    config, training_data, validation_data
):

    X_train, _ = prepare_features(
        training_data,
        config,
        "scheduling_baseline",
    )

    X_val, _ = prepare_features(
        validation_data,
        config,
        "scheduling_baseline",
    )

    preprocessor = build_preprocessor(
        config, "scheduling_baseline"
    )

    preprocessor.fit(X_train)

    scaler = (
        preprocessor
        .named_transformers_["numerical"]
        .named_steps["scaler"]
    )

    training_mean = scaler.mean_.copy()

    np.testing.assert_allclose(
        training_mean, [3.0, 11.0]
    )

    preprocessor.transform(X_val)

    np.testing.assert_array_equal(
        scaler.mean_, training_mean
    )


def test_binary_passthrough(
    config, training_data
):

    X, _ = prepare_features(
        training_data,
        config,
        "scheduling_baseline",
    )

    preprocessor = build_preprocessor(
        config, "scheduling_baseline"
    )

    transformed = preprocessor.fit_transform(X)

    binary_slice = (
        preprocessor.output_indices_["binary"]
    )

    np.testing.assert_array_equal(
        transformed[:, binary_slice].ravel(),
        X["SAME_DAY_APPOINTMENT"].to_numpy(),
    )


def test_feature_dimension_consistency(
    config, training_data, validation_data
):

    X_train, _ = prepare_features(
        training_data,
        config,
        "scheduling_baseline",
    )

    X_val, _ = prepare_features(
        validation_data,
        config,
        "scheduling_baseline",
    )

    preprocessor = build_preprocessor(
        config, "scheduling_baseline"
    )

    train_matrix = preprocessor.fit_transform(
        X_train
    )

    val_matrix = preprocessor.transform(X_val)

    assert train_matrix.shape == (4, 5)
    assert val_matrix.shape == (2, 5)

    assert len(
        preprocessor.get_feature_names_out()
    ) == 5


# =========================================================
# Transformed Data Validation Tests
# =========================================================

def test_valid_transformed_matrix():

    matrix = np.array([
        [0.0, 1.0],
        [1.0, 0.0],
    ])

    validate_transformed_data(
        matrix, expected_rows=2
    )


def test_invalid_row_count():

    matrix = np.ones((3, 2))

    with pytest.raises(
        ValueError, match="Unexpected number of rows"
    ):
        validate_transformed_data(
            matrix, expected_rows=4
        )


def test_empty_transformed_features():

    matrix = np.empty((3, 0))

    with pytest.raises(
        ValueError, match="No transformed features"
    ):
        validate_transformed_data(
            matrix, expected_rows=3
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_non_finite_values(invalid_value):

    matrix = np.array([
        [1.0, invalid_value]
    ])

    with pytest.raises(
        ValueError, match="Non-finite transformed values"
    ):
        validate_transformed_data(
            matrix, expected_rows=1
        )
# =========================================================
# Target Validation Tests
# =========================================================

@pytest.mark.parametrize(
    "valid_target",
    [0, 1],
)
def test_valid_target_values(
    config, training_data, valid_target
):

    data = training_data.copy()
    data.loc[0, "NO_SHOW_FLAG"] = valid_target

    _, y = prepare_features(
        data, config, "scheduling_baseline"
    )

    assert y.iloc[0] == valid_target
    assert pd.api.types.is_integer_dtype(y)


@pytest.mark.parametrize(
    "invalid_target",
    [
        2,
        -1,
        0.5,
        None,
        np.nan,
        "0",
        "1",
        "Unknown",
    ],
)
def test_invalid_target_values(
    config, training_data, invalid_target
):

    data = training_data.copy()

    data["NO_SHOW_FLAG"] = (
        data["NO_SHOW_FLAG"].astype(object)
    )

    data.loc[0, "NO_SHOW_FLAG"] = invalid_target

    with pytest.raises(ValueError):
        prepare_features(
            data, config, "scheduling_baseline"
        )