
"""Create machine learning models for PatientFlow AI."""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier


SUPPORTED_MODELS = (
    "dummy",
    "logistic_regression",
    "random_forest",
    "xgboost",
)


def create_model(model_name, random_state=42):
    """Create a reproducible binary classification model."""

    if model_name == "dummy":
        return DummyClassifier(
            strategy="prior",
            random_state=random_state,
        )

    if model_name == "logistic_regression":
        return LogisticRegression(
            solver="lbfgs",
            max_iter=2000,
            random_state=random_state,
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=10,
            random_state=random_state,
            n_jobs=-1,
        )

    if model_name == "xgboost":
        return XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=random_state,
            n_jobs=-1,
        )

    raise ValueError(
        f"Unsupported model: {model_name}. "
        f"Supported models: {SUPPORTED_MODELS}"
    )


if __name__ == "__main__":

    print("=" * 65)
    print("PatientFlow AI - Model Factory Validation")
    print("=" * 65)

    for model_name in SUPPORTED_MODELS:

        model = create_model(model_name)

        if not callable(getattr(model, "fit", None)):
            raise TypeError(
                f"{model_name} does not support fit."
            )

        if not callable(getattr(model, "predict_proba", None)):
            raise TypeError(
                f"{model_name} does not support predict_proba."
            )

        print(f"\nModel: {model_name}")
        print(f"Class: {type(model).__name__}")
        print("Status: PASS")

    print("=" * 65)
    print("Model factory validation completed.")
