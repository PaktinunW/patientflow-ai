
"""Build preprocessing pipelines for PatientFlow AI."""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder,
)

from ml.src.data_loader import (
    load_config,
    load_dataset,
    split_dataset,
)


def get_feature_columns(config, feature_set_name):
    """Return configured feature columns."""

    if feature_set_name not in config["feature_sets"]:
        raise ValueError(
            f"Unknown feature set: {feature_set_name}"
        )

    feature_set = config["feature_sets"][feature_set_name]

    numerical = feature_set.get("numerical", [])
    categorical = feature_set.get("categorical", [])
    binary = feature_set.get("binary", [])

    features = numerical + categorical + binary

    if not features:
        raise ValueError("Feature set is empty.")

    if len(features) != len(set(features)):
        raise ValueError("Duplicate features detected.")

    forbidden = set(config["excluded_features"])
    forbidden.update(config["identifiers"])
    forbidden.update(config["temporal_columns"])
    forbidden.add(config["prediction"]["target"])
    forbidden.add(config["dataset_split"]["column"])

    invalid_features = set(features) & forbidden

    if invalid_features:
        raise ValueError(
            f"Forbidden features: {sorted(invalid_features)}"
        )

    return features


def prepare_features(df, config, feature_set_name):
    """Separate model features from the target."""

    features = get_feature_columns(
        config,
        feature_set_name,
    )

    target = config["prediction"]["target"]

    X = df[features].copy()

    raw_target = df[target].copy()

    if raw_target.isna().any():
        raise ValueError("Missing target values detected.")

    if not raw_target.isin([0, 1]).all():
        raise ValueError("Invalid target values detected.")

    y = raw_target.astype(int)

    feature_set = config["feature_sets"][feature_set_name]

    for column in feature_set.get("numerical", []):
        X[column] = pd.to_numeric(
            X[column],
            errors="raise",
        ).astype(float)

    for column in feature_set.get("binary", []):
        if not X[column].isin([0, 1]).all():
            raise ValueError(
                f"Invalid binary values in {column}"
            )

        X[column] = X[column].astype(int)

    if X.isna().any().any():
        raise ValueError("Missing feature values detected.")

    for column in feature_set.get("categorical", []):
        X[column] = X[column].astype(str)

    return X, y


def build_preprocessor(config, feature_set_name):
    """Create a configuration-driven preprocessor."""

    get_feature_columns(config, feature_set_name)

    feature_set = config["feature_sets"][feature_set_name]

    numerical = feature_set.get("numerical", [])
    categorical = feature_set.get("categorical", [])
    binary = feature_set.get("binary", [])

    numerical_pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical,
            ),
            (
                "binary",
                "passthrough",
                binary,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return preprocessor


def validate_transformed_data(matrix, expected_rows):
    """Validate transformed feature matrix."""

    if matrix.shape[0] != expected_rows:
        raise ValueError("Unexpected number of rows.")

    if matrix.shape[1] == 0:
        raise ValueError("No transformed features.")

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Non-finite transformed values detected."
        )


if __name__ == "__main__":

    config = load_config()
    dataset = load_dataset()
    datasets = split_dataset(dataset, config)

    print("=" * 65)
    print("PatientFlow AI - Preprocessing Validation")
    print("=" * 65)

    for feature_set_name in config["feature_sets"]:

        X_train, y_train = prepare_features(
            datasets["train"],
            config,
            feature_set_name,
        )

        X_val, y_val = prepare_features(
            datasets["validation"],
            config,
            feature_set_name,
        )

        preprocessor = build_preprocessor(
            config,
            feature_set_name,
        )

        # Fit exclusively on training data.
        X_train_processed = preprocessor.fit_transform(
            X_train
        )

        # Apply the fitted transformer to validation data.
        X_val_processed = preprocessor.transform(
            X_val
        )

        validate_transformed_data(
            X_train_processed,
            len(X_train),
        )

        validate_transformed_data(
            X_val_processed,
            len(X_val),
        )

        if (
            X_train_processed.shape[1]
            != X_val_processed.shape[1]
        ):
            raise ValueError("Feature dimension mismatch.")

        feature_names = (
            preprocessor.get_feature_names_out()
        )

        print(f"\nFeature set: {feature_set_name}")
        print("-" * 65)

        print(
            f"Original features: {X_train.shape[1]}"
        )

        print(
            f"Transformed features: {len(feature_names)}"
        )

        print(
            f"Training shape: {X_train_processed.shape}"
        )

        print(
            f"Validation shape: {X_val_processed.shape}"
        )

        print("Missing or infinite values: 0")
        print("Training-only fitting: PASS")
        print("Feature dimension consistency: PASS")
        print("Status: PASS")

    print("=" * 65)
    print("Preprocessing validation completed successfully.")
    print("Testing dataset reserved for final evaluation.")
