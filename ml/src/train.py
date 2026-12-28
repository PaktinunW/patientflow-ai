
"""Train machine learning models for PatientFlow AI."""

from sklearn.pipeline import Pipeline

from ml.src.data_loader import (
    load_config,
    load_dataset,
    split_dataset,
)

from ml.src.preprocessing import (
    prepare_features,
    build_preprocessor,
)

from ml.src.model_factory import (
    SUPPORTED_MODELS,
    create_model,
)


def build_training_pipeline(
    config,
    feature_set_name,
    model_name,
):
    """Build an end-to-end machine learning pipeline."""

    random_state = config["reproducibility"]["random_state"]

    preprocessor = build_preprocessor(
        config,
        feature_set_name,
    )

    model = create_model(
        model_name,
        random_state=random_state,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    return pipeline


def train_model(
    train_df,
    config,
    feature_set_name,
    model_name,
):
    """Fit preprocessing and model on training data only."""

    split_column = config["dataset_split"]["column"]
    train_label = config["dataset_split"]["train"]

    if train_df.empty:
        raise ValueError("Training dataset is empty.")

    if not train_df[split_column].eq(train_label).fillna(False).all():
        raise ValueError(
            "Only training records are allowed."
        )

    X_train, y_train = prepare_features(
        train_df,
        config,
        feature_set_name,
    )

    if y_train.nunique() != 2:
        raise ValueError(
            "Training target must contain both classes."
        )

    pipeline = build_training_pipeline(
        config,
        feature_set_name,
        model_name,
    )

    pipeline.fit(X_train, y_train)

    return pipeline


if __name__ == "__main__":

    config = load_config()

    print("=" * 65)
    print("PatientFlow AI - Training Pipeline Validation")
    print("=" * 65)

    for feature_set_name in config["feature_sets"]:

        for model_name in SUPPORTED_MODELS:

            pipeline = build_training_pipeline(
                config,
                feature_set_name,
                model_name,
            )

            print(f"\nFeature set: {feature_set_name}")
            print(f"Model: {model_name}")
            print("Pipeline construction: PASS")

    print("=" * 65)
    print("Training pipeline construction completed.")
    print("Model fitting has not started.")
