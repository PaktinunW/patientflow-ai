
"""Generate SHAP explanations for the selected PatientFlow AI model."""

import json

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from ml.src.data_loader import (
    PROJECT_ROOT,
    load_config,
    load_dataset,
    split_dataset,
)

from ml.src.preprocessing import prepare_features

from ml.src.final_evaluation import (
    RUN_ID,
    EXPERIMENT_ID,
    FEATURE_SET,
    THRESHOLD,
)


SAMPLE_SIZE = 2000
RANDOM_STATE = 42


def main():

    config = load_config()

    report_dir = PROJECT_ROOT / "ml" / "reports" / RUN_ID
    model_dir = PROJECT_ROOT / "ml" / "models" / RUN_ID

    with (report_dir / "final_model_selection.json").open(
        "r", encoding="utf-8"
    ) as file:
        selection = json.load(file)

    if (
        selection["run_id"] != RUN_ID
        or selection["experiment_id"] != EXPERIMENT_ID
        or selection["feature_set"] != FEATURE_SET
        or selection["threshold"] != THRESHOLD
    ):
        raise ValueError("Locked model configuration mismatch.")

    pipeline = joblib.load(
        model_dir / f"{EXPERIMENT_ID}.joblib"
    )

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    dataset = load_dataset()
    datasets = split_dataset(dataset, config)

    # Use validation data only for explainability.
    validation_df = datasets["validation"]

    X_val, _ = prepare_features(
        validation_df,
        config,
        FEATURE_SET,
    )

    X_sample = X_val.sample(
        n=min(SAMPLE_SIZE, len(X_val)),
        random_state=RANDOM_STATE,
    )

    transformed = preprocessor.transform(X_sample)

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    X_transformed = pd.DataFrame(
        transformed,
        columns=feature_names,
    )


    import xgboost as xgb

    dmatrix = xgb.DMatrix(
        X_transformed.to_numpy()
    )

    contributions = model.get_booster().predict(
        dmatrix,
        pred_contribs=True,
        approx_contribs=False,
    )

    explanation = shap.Explanation(
        values=contributions[:, :-1],
        base_values=contributions[:, -1],
        data=X_transformed.to_numpy(),
        feature_names=list(feature_names),
    )


    shap_values = np.asarray(explanation.values)

    if shap_values.shape != X_transformed.shape:
        raise ValueError("Unexpected SHAP dimensions.")

    if not np.isfinite(shap_values).all():
        raise ValueError("Non-finite SHAP values detected.")

    reconstructed = (
        np.asarray(explanation.base_values).reshape(-1)
        + shap_values.sum(axis=1)
    )

    raw_predictions = model.predict(
        X_transformed.to_numpy(),
        output_margin=True,
    )

    if not np.allclose(
        reconstructed,
        raw_predictions,
        atol=1e-4,
        rtol=1e-4,
    ):
        raise ValueError("SHAP additivity validation failed.")

    output_dir = report_dir / "shap"
    output_dir.mkdir(exist_ok=True)

    # Transformed feature importance.
    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_values).mean(axis=0),
        "mean_shap": shap_values.mean(axis=0),
    })

    importance = importance.sort_values(
        "mean_abs_shap",
        ascending=False,
    )

    importance.to_csv(
        output_dir / "shap_feature_importance.csv",
        index=False,
    )

    # Global feature importance plot.
    shap.plots.bar(
        explanation,
        max_display=15,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "shap_global_importance.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close("all")

    # Feature direction and distribution.
    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False,
    )

    plt.tight_layout()

    plt.savefig(
        output_dir / "shap_beeswarm.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close("all")

    # Map transformed columns to original features.
    original_features = X_sample.columns.tolist()

    mapping = {}

    for transformed_name in feature_names:

        clean_name = transformed_name.split(
            "__", 1
        )[-1]

        matches = [
            feature
            for feature in original_features
            if (
                clean_name == feature
                or clean_name.startswith(feature + "_")
            )
        ]

        if not matches:
            raise ValueError(
                f"Unmapped feature: {transformed_name}"
            )

        mapping[transformed_name] = max(
            matches,
            key=len,
        )

    # Aggregate signed SHAP values before taking
    # their mean absolute magnitude.
    grouped_results = []

    for feature in original_features:

        indices = [
            index
            for index, name in enumerate(feature_names)
            if mapping[name] == feature
        ]

        if not indices:
            raise ValueError(
                f"No transformed columns for {feature}"
            )

        grouped_shap = shap_values[:, indices].sum(
            axis=1
        )

        grouped_results.append({
            "feature": feature,
            "transformed_columns": len(indices),
            "mean_abs_shap": np.abs(grouped_shap).mean(),
            "mean_shap": grouped_shap.mean(),
        })

    grouped_importance = pd.DataFrame(
        grouped_results
    ).sort_values(
        "mean_abs_shap",
        ascending=False,
    )

    grouped_importance.to_csv(
        output_dir / "shap_original_feature_importance.csv",
        index=False,
    )

    # Original feature importance plot.
    plot_data = grouped_importance.sort_values(
        "mean_abs_shap"
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    ax.barh(
        plot_data["feature"],
        plot_data["mean_abs_shap"],
        color="#2563EB",
    )

    ax.set_title(
        "PatientFlow AI - Original Feature Importance"
    )

    ax.set_xlabel("Mean Absolute Grouped SHAP Value")

    fig.tight_layout()

    fig.savefig(
        output_dir / "shap_original_feature_importance.png",
        dpi=200,
        bbox_inches="tight",
    )

    plt.close("all")

    metadata = {
        "run_id": RUN_ID,
        "experiment_id": EXPERIMENT_ID,
        "feature_set": FEATURE_SET,
        "explanation_split": "Validation",
        "sample_size": len(X_sample),
        "random_state": RANDOM_STATE,
        "original_features": len(original_features),
        "transformed_features": len(feature_names),
        "shap_version": shap.__version__,
        "output_scale": "raw_log_odds",
        "model_retrained": False,
        "threshold_tuned": False,
    }

    with (output_dir / "shap_metadata.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=4)

    print("=" * 70)
    print("PatientFlow AI - Explainable AI (SHAP)")
    print("=" * 70)

    print(f"Experiment: {EXPERIMENT_ID}")
    print("Explanation split: Validation")
    print(f"Sample size: {len(X_sample):,}")
    print(f"Original features: {len(original_features)}")
    print(f"Transformed features: {len(feature_names)}")

    print("\nOriginal Feature Importance")
    print("-" * 70)

    print(
        grouped_importance.round(6).to_string(
            index=False
        )
    )

    print("=" * 70)
    print("SHAP dimension validation: PASS")
    print("SHAP additivity validation: PASS")
    print("Feature mapping: PASS")
    print("Model retraining performed: False")
    print("Threshold tuning performed: False")
    print(f"Reports saved: {output_dir}")
    print("SHAP analysis completed successfully.")


if __name__ == "__main__":
    main()
