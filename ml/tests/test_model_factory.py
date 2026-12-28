
"""Unit tests for the PatientFlow AI model factory."""

import numpy as np
import pytest

from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from ml.src.model_factory import (
    SUPPORTED_MODELS,
    create_model,
)


MODEL_CLASSES = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "xgboost": XGBClassifier,
}


@pytest.fixture(scope="module")
def synthetic_dataset():
    """Create reproducible binary classification data."""

    X, y = make_classification(
        n_samples=200,
        n_features=6,
        n_informative=4,
        n_redundant=0,
        n_classes=2,
        random_state=42,
    )

    return X, y


def test_supported_models():
    """Verify the supported model registry."""

    assert set(SUPPORTED_MODELS) == set(MODEL_CLASSES)
    assert len(SUPPORTED_MODELS) == 4


@pytest.mark.parametrize(
    "model_name, expected_class",
    MODEL_CLASSES.items(),
)
def test_model_class(model_name, expected_class):
    """Verify that each model has the correct class."""

    model = create_model(model_name)

    assert isinstance(model, expected_class)


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_default_random_state(model_name):
    """Verify the default random state."""

    model = create_model(model_name)

    assert model.get_params()["random_state"] == 42


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_custom_random_state(model_name):
    """Verify custom random state support."""

    model = create_model(
        model_name,
        random_state=123,
    )

    assert model.get_params()["random_state"] == 123


@pytest.mark.parametrize(
    "model_name",
    ["unknown", "", None, "svm"],
)
def test_unsupported_model(model_name):
    """Reject unsupported model names."""

    with pytest.raises(
        ValueError,
        match="Unsupported model",
    ):
        create_model(model_name)


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_model_independence(model_name):
    """Verify that each call creates a new instance."""

    model_a = create_model(model_name)
    model_b = create_model(model_name)

    assert model_a is not model_b


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_model_fitting(model_name, synthetic_dataset):
    """Verify that each model can be trained."""

    X, y = synthetic_dataset

    model = create_model(model_name)
    model.fit(X, y)

    assert hasattr(model, "classes_")
    assert np.array_equal(model.classes_, [0, 1])


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_model_prediction(model_name, synthetic_dataset):
    """Verify binary prediction output."""

    X, y = synthetic_dataset

    model = create_model(model_name)
    model.fit(X, y)

    predictions = model.predict(X)

    assert predictions.shape == (len(X),)
    assert np.isin(predictions, [0, 1]).all()


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_prediction_probability(
    model_name,
    synthetic_dataset,
):
    """Verify valid binary classification probabilities."""

    X, y = synthetic_dataset

    model = create_model(model_name)
    model.fit(X, y)

    probabilities = model.predict_proba(X)

    assert probabilities.shape == (len(X), 2)
    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        np.ones(len(X)),
        atol=1e-6,
    )


@pytest.mark.parametrize("model_name", SUPPORTED_MODELS)
def test_reproducibility(model_name, synthetic_dataset):
    """Verify reproducibility with the same random state."""

    X, y = synthetic_dataset

    model_a = create_model(
        model_name,
        random_state=42,
    )

    model_b = create_model(
        model_name,
        random_state=42,
    )

    model_a.fit(X, y)
    model_b.fit(X, y)

    np.testing.assert_allclose(
        model_a.predict_proba(X),
        model_b.predict_proba(X),
        rtol=1e-6,
        atol=1e-6,
    )
