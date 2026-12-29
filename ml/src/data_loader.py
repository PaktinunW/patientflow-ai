
"""Load and validate PatientFlow AI machine learning data."""

import re
from pathlib import Path

import pandas as pd
import yaml

from ml.src.snowflake_connection import get_connection


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "ml" / "config" / "features.yml"


def load_config():
    """Load machine learning feature configuration."""

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_table_name(config):
    """Construct a validated Snowflake table name."""

    source = config["data_source"]

    identifiers = [
        source["database"],
        source["schema"],
        source["table"],
    ]

    for identifier in identifiers:
        if not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", identifier
        ):
            raise ValueError("Invalid Snowflake identifier.")

    return ".".join(identifiers)


def validate_dataset(df, config):
    """Validate required columns and dataset integrity."""

    if df.empty:
        raise ValueError("The ML dataset is empty.")

    target = config["prediction"]["target"]
    split_column = config["dataset_split"]["column"]

    required_columns = {
        target,
        split_column,
        *config["identifiers"],
        *config["temporal_columns"],
        "PREDICTION_AT",
        "PREDICTION_ELIGIBILITY_STATUS",
        "SAME_DAY_APPOINTMENT",
    }

    for feature_set in config["feature_sets"].values():
        for feature_type in [
            "numerical",
            "categorical",
            "binary",
        ]:
            required_columns.update(
                feature_set.get(feature_type, [])
            )

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if not df[target].isin([0, 1]).all():
        raise ValueError("Invalid target values detected.")

    if df["APPOINTMENT_ID"].isna().any():
        raise ValueError("Null appointment IDs detected.")

    if df["APPOINTMENT_ID"].duplicated().any():
        raise ValueError("Duplicate appointments detected.")

    if df["PATIENT_ID"].isna().any():
        raise ValueError("Null patient IDs detected.")

    split_config = config["dataset_split"]

    expected_splits = {
        split_config["train"],
        split_config["validation"],
        split_config["test"],
    }

    if df[split_column].isna().any():
        raise ValueError("Null dataset split detected.")

    actual_splits = set(df[split_column].unique())

    if actual_splits != expected_splits:
        raise ValueError(
            f"Unexpected dataset splits: {actual_splits}"
        )

    # Validate prediction eligibility.
    eligible = (
        df["PREDICTION_ELIGIBILITY_STATUS"]
        .eq("Eligible")
        .fillna(False)
    )

    if not eligible.all():
        raise ValueError(
            "Ineligible appointments detected."
        )

    # Validate temporal metadata.
    scheduled_at = pd.to_datetime(
        df["SCHEDULED_AT"], errors="raise"
    )

    appointment_date = pd.to_datetime(
        df["APPOINTMENT_DATE"], errors="raise"
    )

    prediction_at = pd.to_datetime(
        df["PREDICTION_AT"], errors="raise"
    )

    if (
        scheduled_at.isna().any()
        or appointment_date.isna().any()
        or prediction_at.isna().any()
    ):
        raise ValueError(
            "Missing temporal metadata detected."
        )

    # Prediction must occur at 08:00 on the previous day.
    expected_prediction_at = (
        appointment_date.dt.normalize()
        - pd.Timedelta(days=1)
        + pd.Timedelta(hours=8)
    )

    if not prediction_at.eq(expected_prediction_at).all():
        raise ValueError(
            "Invalid prediction timestamps detected."
        )

    if (scheduled_at > prediction_at).any():
        raise ValueError(
            "Late booking appointments detected."
        )

    # Same-day appointments must not enter the ML dataset.
    valid_same_day = (
        df["SAME_DAY_APPOINTMENT"]
        .eq(0)
        .fillna(False)
    )

    if not valid_same_day.all():
        raise ValueError(
            "Same-day appointments detected."
        )

    print("Dataset validation: PASS")


def load_dataset():
    """Extract the ML dataset from Snowflake."""

    config = load_config()
    table_name = get_table_name(config)

    query = f"""
        SELECT *
        FROM {table_name}
        ORDER BY APPOINTMENT_DATE, APPOINTMENT_ID
    """

    with get_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)

            columns = [
                column[0]
                for column in cursor.description
            ]

            df = pd.DataFrame(
                cursor.fetchall(),
                columns=columns,
            )

    df.columns = df.columns.str.upper()

    validate_dataset(df, config)

    return df


def split_dataset(df, config):
    """Preserve the temporal splits defined in dbt."""

    split_config = config["dataset_split"]
    split_column = split_config["column"]

    datasets = {}

    for name in ["train", "validation", "test"]:
        datasets[name] = df.loc[
            df[split_column] == split_config[name]
        ].copy()

    return datasets


if __name__ == "__main__":
    config = load_config()
    dataset = load_dataset()
    datasets = split_dataset(dataset, config)

    print("=" * 60)
    print("PatientFlow AI - ML Data Loader")
    print("=" * 60)

    print(f"Total records: {len(dataset):,}")
    print(f"Total columns: {len(dataset.columns)}")

    for name, subset in datasets.items():
        print(
            f"{name.capitalize():12}: "
            f"{len(subset):,} records"
        )

    print("=" * 60)
    print("ML data loading completed successfully.")
