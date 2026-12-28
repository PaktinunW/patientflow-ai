
"""Evaluate machine learning models for PatientFlow AI."""

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)


def validate_evaluation_inputs(
    y_true,
    y_probability,
    threshold=0.5,
):
    """Validate binary classification evaluation inputs."""

    y_true = np.asarray(y_true)
    y_probability = np.asarray(
        y_probability,
        dtype=float,
    )

    if y_true.ndim != 1 or y_probability.ndim != 1:
        raise ValueError("Inputs must be one-dimensional.")

    if len(y_true) == 0:
        raise ValueError("Evaluation dataset is empty.")

    if len(y_true) != len(y_probability):
        raise ValueError("Input lengths do not match.")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Invalid target values.")

    if len(np.unique(y_true)) != 2:
        raise ValueError(
            "Evaluation requires both target classes."
        )

    if not np.isfinite(y_probability).all():
        raise ValueError("Non-finite probabilities detected.")

    if (
        (y_probability < 0).any()
        or (y_probability > 1).any()
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    if not 0 < threshold < 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    return y_true.astype(int), y_probability


def calculate_metrics(
    y_true,
    y_probability,
    threshold=0.5,
):
    """Calculate binary classification metrics."""

    y_true, y_probability = validate_evaluation_inputs(
        y_true,
        y_probability,
        threshold,
    )

    y_pred = (
        y_probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1],
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(y_true, y_probability)
        ),
        "average_precision": float(
            average_precision_score(
                y_true,
                y_probability,
            )
        ),
        "brier_score": float(
            brier_score_loss(
                y_true,
                y_probability,
            )
        ),
        "threshold": float(threshold),
        "total_records": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def evaluate_model(
    pipeline,
    X,
    y,
    threshold=0.5,
):
    """Evaluate a fitted classification pipeline."""

    if not callable(
        getattr(pipeline, "predict_proba", None)
    ):
        raise TypeError(
            "Pipeline must support predict_proba."
        )

    classes = np.asarray(pipeline.classes_)

    if (
        len(classes) != 2
        or set(classes.tolist()) != {0, 1}
    ):
        raise ValueError("Invalid model classes.")

    positive_index = np.where(classes == 1)[0][0]

    probabilities = pipeline.predict_proba(X)

    return calculate_metrics(
        y,
        probabilities[:, positive_index],
        threshold,
    )


if __name__ == "__main__":

    print("=" * 65)
    print("PatientFlow AI - Evaluation Module Validation")
    print("=" * 65)

    # Synthetic data only.
    y_true = np.array([0, 0, 1, 1])
    y_probability = np.array([0.1, 0.3, 0.7, 0.9])

    metrics = calculate_metrics(
        y_true,
        y_probability,
    )

    for metric_name, value in metrics.items():

        if isinstance(value, float):
            print(f"{metric_name}: {value:.4f}")
        else:
            print(f"{metric_name}: {value}")

    print("=" * 65)
    print("Evaluation module smoke test completed.")
    print("No real patient dataset was used.")
