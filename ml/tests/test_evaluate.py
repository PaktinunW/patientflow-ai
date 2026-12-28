
"""Unit tests for PatientFlow AI evaluation module."""

import numpy as np
import pytest

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.src.model_factory import (
    SUPPORTED_MODELS,
    create_model,
)

from ml.src.evaluate import (
    validate_evaluation_inputs,
    calculate_metrics,
    evaluate_model,
)


# ============================================================
# Input validation
# ============================================================


def test_valid_evaluation_inputs():

    y_true, probabilities = validate_evaluation_inputs(
        [0, 1],
        [0.2, 0.8],
    )

    np.testing.assert_array_equal(y_true, [0, 1])

    np.testing.assert_allclose(
        probabilities,
        [0.2, 0.8],
    )


def test_empty_evaluation_dataset():

    with pytest.raises(ValueError, match="empty"):
        validate_evaluation_inputs([], [])


def test_mismatched_input_lengths():

    with pytest.raises(ValueError, match="lengths"):
        validate_evaluation_inputs(
            [0, 1],
            [0.5],
        )


@pytest.mark.parametrize(
    "y_true, probabilities",
    [
        ([[0, 1]], [0.2, 0.8]),
        ([0, 1], [[0.2, 0.8]]),
    ],
)
def test_invalid_input_dimensions(
    y_true,
    probabilities,
):

    with pytest.raises(
        ValueError,
        match="one-dimensional",
    ):
        validate_evaluation_inputs(
            y_true,
            probabilities,
        )


# ============================================================
# Target validation
# ============================================================


@pytest.mark.parametrize(
    "invalid_target",
    [
        2,
        -1,
        0.5,
        None,
        np.nan,
        "Unknown",
    ],
)
def test_invalid_target_values(invalid_target):

    with pytest.raises(
        ValueError,
        match="Invalid target",
    ):
        validate_evaluation_inputs(
            [0, 1, invalid_target],
            [0.2, 0.8, 0.5],
        )


@pytest.mark.parametrize("target_class", [0, 1])
def test_single_class_target(target_class):

    with pytest.raises(
        ValueError,
        match="both target classes",
    ):
        validate_evaluation_inputs(
            [target_class, target_class],
            [0.2, 0.8],
        )


# ============================================================
# Probability validation
# ============================================================


@pytest.mark.parametrize(
    "invalid_probability",
    [
        -0.1,
        1.1,
    ],
)
def test_probability_out_of_range(
    invalid_probability,
):

    with pytest.raises(
        ValueError,
        match="between 0 and 1",
    ):
        validate_evaluation_inputs(
            [0, 1],
            [0.2, invalid_probability],
        )


@pytest.mark.parametrize(
    "invalid_probability",
    [
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_non_finite_probabilities(
    invalid_probability,
):

    with pytest.raises(
        ValueError,
        match="Non-finite",
    ):
        validate_evaluation_inputs(
            [0, 1],
            [0.2, invalid_probability],
        )


def test_probability_boundaries():

    metrics = calculate_metrics(
        [0, 1],
        [0.0, 1.0],
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["brier_score"] == 0.0


# ============================================================
# Threshold validation
# ============================================================


@pytest.mark.parametrize(
    "invalid_threshold",
    [
        -0.1,
        0.0,
        1.0,
        1.1,
        np.nan,
        np.inf,
        -np.inf,
    ],
)
def test_invalid_threshold(invalid_threshold):

    with pytest.raises(
        ValueError,
        match="Threshold",
    ):
        validate_evaluation_inputs(
            [0, 1],
            [0.2, 0.8],
            threshold=invalid_threshold,
        )


def test_custom_threshold():

    metrics = calculate_metrics(
        [0, 0, 1, 1],
        [0.1, 0.4, 0.6, 0.9],
        threshold=0.7,
    )

    assert metrics["threshold"] == 0.7
    assert metrics["true_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["recall"] == 0.5


def test_threshold_boundary():

    metrics = calculate_metrics(
        [0, 1],
        [0.49, 0.5],
        threshold=0.5,
    )

    assert metrics["true_positive"] == 1
    assert metrics["true_negative"] == 1


# ============================================================
# Metric calculation
# ============================================================


@pytest.mark.parametrize(
    "metric_name",
    [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
    ],
)
def test_perfect_classification(metric_name):

    metrics = calculate_metrics(
        [0, 0, 1, 1],
        [0.1, 0.3, 0.7, 0.9],
    )

    assert metrics[metric_name] == pytest.approx(1.0)


def test_brier_score():

    metrics = calculate_metrics(
        [0, 0, 1, 1],
        [0.1, 0.3, 0.7, 0.9],
    )

    assert metrics["brier_score"] == pytest.approx(
        0.05
    )


def test_imperfect_classification():

    metrics = calculate_metrics(
        [0, 0, 1, 1],
        [0.1, 0.8, 0.4, 0.9],
    )

    assert metrics["accuracy"] == pytest.approx(0.5)
    assert metrics["precision"] == pytest.approx(0.5)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["f1"] == pytest.approx(0.5)

    assert metrics["roc_auc"] == pytest.approx(0.75)

    assert metrics["average_precision"] == (
        pytest.approx(5 / 6)
    )

    assert metrics["brier_score"] == (
        pytest.approx(0.255)
    )


def test_confusion_matrix():

    metrics = calculate_metrics(
        [0, 0, 1, 1],
        [0.1, 0.8, 0.4, 0.9],
    )

    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1


def test_record_count_and_positive_rate():

    metrics = calculate_metrics(
        [0, 0, 0, 1],
        [0.1, 0.2, 0.3, 0.8],
    )

    assert metrics["total_records"] == 4

    assert metrics["positive_rate"] == (
        pytest.approx(0.25)
    )


def test_no_predicted_positives():

    metrics = calculate_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.3, 0.4],
    )

    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0

    assert metrics["false_negative"] == 2


def test_all_predicted_positives():

    metrics = calculate_metrics(
        [0, 0, 1, 1],
        [0.6, 0.7, 0.8, 0.9],
    )

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0
    assert metrics["false_positive"] == 2


def test_threshold_independent_metrics():

    y_true = [0, 0, 1, 1]
    probabilities = [0.1, 0.4, 0.6, 0.9]

    low = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.3,
    )

    high = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.7,
    )

    for metric_name in [
        "roc_auc",
        "average_precision",
        "brier_score",
    ]:

        assert low[metric_name] == pytest.approx(
            high[metric_name]
        )


# ============================================================
# Model integration
# ============================================================


@pytest.mark.parametrize(
    "model_name",
    SUPPORTED_MODELS,
)
def test_model_evaluation_integration(model_name):

    X_train = np.array(
        [
            [1, 2],
            [2, 3],
            [3, 4],
            [4, 5],
            [6, 7],
            [7, 8],
            [8, 9],
            [9, 10],
        ]
    )

    y_train = np.array(
        [0, 0, 0, 0, 1, 1, 1, 1]
    )

    X_val = np.array(
        [
            [1, 3],
            [3, 5],
            [7, 9],
            [9, 11],
        ]
    )

    y_val = np.array([0, 0, 1, 1])

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("model", create_model(model_name)),
        ]
    )

    pipeline.fit(X_train, y_train)

    metrics = evaluate_model(
        pipeline,
        X_val,
        y_val,
    )

    expected_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "brier_score",
    ]

    for metric_name in expected_metrics:

        assert metric_name in metrics

        assert np.isfinite(
            metrics[metric_name]
        )

        assert 0.0 <= metrics[metric_name] <= 1.0

    assert metrics["total_records"] == 4

    confusion_total = (
        metrics["true_negative"]
        + metrics["false_positive"]
        + metrics["false_negative"]
        + metrics["true_positive"]
    )

    assert confusion_total == 4


def test_missing_predict_proba():

    with pytest.raises(
        TypeError,
        match="predict_proba",
    ):
        evaluate_model(
            object(),
            [[1], [2]],
            [0, 1],
        )


def test_invalid_model_classes():

    class InvalidModel:

        classes_ = np.array([1, 2])

        def predict_proba(self, X):
            return np.array(
                [[0.8, 0.2], [0.2, 0.8]]
            )

    with pytest.raises(
        ValueError,
        match="Invalid model classes",
    ):
        evaluate_model(
            InvalidModel(),
            [[1], [2]],
            [0, 1],
        )


def test_positive_class_probability_selection():

    class ReversedClassModel:

        classes_ = np.array([1, 0])

        def predict_proba(self, X):
            return np.array(
                [[0.1, 0.9], [0.9, 0.1]]
            )

    metrics = evaluate_model(
        ReversedClassModel(),
        [[1], [2]],
        [0, 1],
    )

    assert metrics["accuracy"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_evaluation_inputs_not_modified():

    y_true = np.array([0, 1])
    probabilities = np.array([0.2, 0.8])

    original_target = y_true.copy()
    original_probabilities = probabilities.copy()

    calculate_metrics(
        y_true,
        probabilities,
    )

    np.testing.assert_array_equal(
        y_true,
        original_target,
    )

    np.testing.assert_array_equal(
        probabilities,
        original_probabilities,
    )
