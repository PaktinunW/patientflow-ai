
"""Test the PatientFlow AI experiment execution script."""

import re
import sys

from datetime import datetime
from unittest.mock import Mock

import joblib
import pandas as pd
import pytest

from sklearn.dummy import DummyClassifier

from ml.src import run_experiments as runner


@pytest.fixture
def output_directories(tmp_path, monkeypatch):
    """Isolate generated artifacts from project directories."""

    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"

    monkeypatch.setattr(
        runner,
        "MODELS_DIR",
        models_dir,
    )

    monkeypatch.setattr(
        runner,
        "REPORTS_DIR",
        reports_dir,
    )

    return models_dir, reports_dir


@pytest.fixture
def ranked_results():
    """Create synthetic experiment results."""

    return pd.DataFrame(
        [
            {
                "rank": 1,
                "experiment_id": "EXP-01",
                "feature_set": "scheduling_baseline",
                "model_name": "dummy",
                "average_precision": 0.25,
                "roc_auc": 0.50,
                "precision": 0.25,
                "recall": 1.00,
                "f1": 0.40,
                "brier_score": 0.1875,
            }
        ]
    )


@pytest.fixture
def fitted_pipelines():
    """Create a fitted synthetic classifier."""

    model = DummyClassifier(
        strategy="prior",
        random_state=42,
    )

    model.fit(
        [[0], [1], [2], [3]],
        [0, 0, 0, 1],
    )

    return {"EXP-01": model}


@pytest.fixture
def mocked_workflow(
    monkeypatch,
    ranked_results,
    fitted_pipelines,
):
    """Mock external dependencies."""

    config = {
        "evaluation": {
            "primary_metric": "average_precision",
        }
    }

    train_df = pd.DataFrame(
        {"APPOINTMENT_ID": [1, 2]}
    )

    validation_df = pd.DataFrame(
        {"APPOINTMENT_ID": [3, 4]}
    )

    test_df = pd.DataFrame(
        {"APPOINTMENT_ID": [5, 6]}
    )

    dataset = pd.concat(
        [train_df, validation_df, test_df],
        ignore_index=True,
    )

    mocks = {
        "load_config": Mock(return_value=config),
        "load_dataset": Mock(return_value=dataset),
        "split_dataset": Mock(
            return_value={
                "train": train_df,
                "validation": validation_df,
                "test": test_df,
            }
        ),
        "run_all_experiments": Mock(
            return_value=(
                ranked_results,
                fitted_pipelines,
            )
        ),
        "save_experiment_results": Mock(
            return_value=(
                runner.REPORTS_DIR / "results.csv",
                runner.MODELS_DIR,
            )
        ),
    }

    for name, mock in mocks.items():
        monkeypatch.setattr(runner, name, mock)

    return {
        "config": config,
        "dataset": dataset,
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
        "mocks": mocks,
    }


# ============================================================
# Run ID Tests
# ============================================================


def test_run_id_type():
    assert isinstance(runner.create_run_id(), str)



def test_run_id_format():
    run_id = runner.create_run_id()

    assert re.fullmatch(
        r"\d{8}T\d{12}Z_[0-9a-f]{32}",
        run_id,
    )




def test_run_id_valid_datetime():
    run_id = runner.create_run_id()

    timestamp, unique_suffix = run_id.split("_")

    parsed = datetime.strptime(
        timestamp,
        "%Y%m%dT%H%M%S%fZ",
    )

    assert isinstance(parsed, datetime)
    assert len(unique_suffix) == 32



def test_run_id_uniqueness():
    run_ids = {
        runner.create_run_id()
        for _ in range(100)
    }

    assert len(run_ids) == 100


# ============================================================
# Artifact Saving Tests
# ============================================================


def test_output_directory_creation(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    models_dir, reports_dir = output_directories

    runner.save_experiment_results(
        ranked_results,
        fitted_pipelines,
        "test-run",
    )

    assert (models_dir / "test-run").is_dir()
    assert (reports_dir / "test-run").is_dir()


def test_report_file_creation(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    report_path, _ = runner.save_experiment_results(
        ranked_results,
        fitted_pipelines,
        "test-run",
    )

    assert report_path.is_file()
    assert report_path.name == "experiment_results.csv"


def test_report_content(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    report_path, _ = runner.save_experiment_results(
        ranked_results,
        fitted_pipelines,
        "test-run",
    )

    loaded_results = pd.read_csv(report_path)

    pd.testing.assert_frame_equal(
        loaded_results,
        ranked_results,
    )


def test_model_file_creation(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    _, model_directory = runner.save_experiment_results(
        ranked_results,
        fitted_pipelines,
        "test-run",
    )

    assert (
        model_directory / "EXP-01.joblib"
    ).is_file()


def test_model_serialization(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    _, model_directory = runner.save_experiment_results(
        ranked_results,
        fitted_pipelines,
        "test-run",
    )

    loaded_model = joblib.load(
        model_directory / "EXP-01.joblib"
    )

    assert isinstance(
        loaded_model,
        DummyClassifier,
    )

    assert loaded_model.predict([[1]])[0] == 0


def test_model_probability_preserved(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    _, model_directory = runner.save_experiment_results(
        ranked_results,
        fitted_pipelines,
        "test-run",
    )

    loaded_model = joblib.load(
        model_directory / "EXP-01.joblib"
    )

    original = fitted_pipelines["EXP-01"]

    assert loaded_model.predict_proba(
        [[1]]
    ).tolist() == original.predict_proba(
        [[1]]
    ).tolist()



def test_multiple_model_artifacts(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    model = fitted_pipelines["EXP-01"]

    pipelines = {
        f"EXP-{number:02d}": model
        for number in range(1, 9)
    }

    results = ranked_results.iloc[
        [0] * len(pipelines)
    ].copy().reset_index(drop=True)

    results["experiment_id"] = list(
        pipelines.keys()
    )

    if "rank" in results.columns:
        results["rank"] = range(
            1, len(pipelines) + 1
        )

    _, model_directory = runner.save_experiment_results(
        results,
        pipelines,
        "test-run",
    )

    assert len(
        list(model_directory.glob("*.joblib"))
    ) == 8

    assert {
        path.stem
        for path in model_directory.glob("*.joblib")
    } == set(pipelines)



def test_overwrite_prevention(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    runner.save_experiment_results(
        ranked_results,
        fitted_pipelines,
        "test-run",
    )

    with pytest.raises(FileExistsError):

        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            "test-run",
        )


def test_separate_experiment_runs(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    first_report, first_models = (
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            "run-one",
        )
    )

    second_report, second_models = (
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            "run-two",
        )
    )

    assert first_report != second_report
    assert first_models != second_models

    assert first_report.exists()
    assert second_report.exists()


def test_serialization_failure(
    output_directories,
    ranked_results,
    fitted_pipelines,
    monkeypatch,
):
    def fail_serialization(*args, **kwargs):
        raise OSError("Synthetic serialization failure.")

    monkeypatch.setattr(
        runner.joblib,
        "dump",
        fail_serialization,
    )

    with pytest.raises(
        OSError,
        match="Synthetic serialization failure",
    ):
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            "failed-run",
        )


# ============================================================
# Execution Workflow Tests
# ============================================================


def test_execute_loads_configuration(mocked_workflow):
    runner.execute_experiments()

    mocked_workflow["mocks"][
        "load_config"
    ].assert_called_once_with()


def test_execute_loads_dataset(mocked_workflow):
    runner.execute_experiments()

    mocked_workflow["mocks"][
        "load_dataset"
    ].assert_called_once_with()


def test_execute_splits_dataset(mocked_workflow):
    runner.execute_experiments()

    args = mocked_workflow["mocks"][
        "split_dataset"
    ].call_args.args

    assert args[0] is mocked_workflow["dataset"]
    assert args[1] is mocked_workflow["config"]


def test_execute_training_validation_only(
    mocked_workflow,
):
    runner.execute_experiments()

    call = mocked_workflow["mocks"][
        "run_all_experiments"
    ].call_args

    assert len(call.args) == 3

    assert call.args[0] is mocked_workflow["train"]
    assert call.args[1] is mocked_workflow["validation"]
    assert call.args[2] is mocked_workflow["config"]


def test_testing_dataset_isolation(
    mocked_workflow,
):
    runner.execute_experiments()

    call = mocked_workflow["mocks"][
        "run_all_experiments"
    ].call_args

    assert all(
        argument is not mocked_workflow["test"]
        for argument in call.args
    )

    assert all(
        argument is not mocked_workflow["test"]
        for argument in call.kwargs.values()
    )


def test_default_experiment_threshold(
    mocked_workflow,
):
    runner.execute_experiments()

    call = mocked_workflow["mocks"][
        "run_all_experiments"
    ].call_args

    assert call.kwargs["threshold"] == 0.5


def test_execute_saves_results(
    mocked_workflow,
    ranked_results,
    fitted_pipelines,
):
    runner.execute_experiments()

    mock = mocked_workflow["mocks"][
        "save_experiment_results"
    ]

    mock.assert_called_once()

    args = mock.call_args.args

    assert args[0] is ranked_results
    assert args[1] is fitted_pipelines
    assert isinstance(args[2], str)


def test_execute_returns_ranked_results(
    mocked_workflow,
    ranked_results,
):
    result = runner.execute_experiments()

    pd.testing.assert_frame_equal(
        result,
        ranked_results,
    )


def test_execute_training_failure(
    mocked_workflow,
):
    mocked_workflow["mocks"][
        "run_all_experiments"
    ].side_effect = RuntimeError(
        "Synthetic training failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Synthetic training failure",
    ):
        runner.execute_experiments()

    mocked_workflow["mocks"][
        "save_experiment_results"
    ].assert_not_called()


def test_execute_loading_failure(
    mocked_workflow,
):
    mocked_workflow["mocks"][
        "load_dataset"
    ].side_effect = RuntimeError(
        "Synthetic loading failure."
    )

    with pytest.raises(
        RuntimeError,
        match="Synthetic loading failure",
    ):
        runner.execute_experiments()

    mocked_workflow["mocks"][
        "run_all_experiments"
    ].assert_not_called()

    mocked_workflow["mocks"][
        "save_experiment_results"
    ].assert_not_called()


# ============================================================
# Validation Mode Tests
# ============================================================


def test_validation_mode_no_dataset_loading(
    monkeypatch,
):
    load_dataset = Mock()

    monkeypatch.setattr(
        runner,
        "load_dataset",
        load_dataset,
    )

    runner.validate_execution_plan()

    load_dataset.assert_not_called()


def test_validation_mode_no_training(
    monkeypatch,
):
    train = Mock()

    monkeypatch.setattr(
        runner,
        "run_all_experiments",
        train,
    )

    runner.validate_execution_plan()

    train.assert_not_called()


def test_validation_mode_no_artifact_saving(
    monkeypatch,
):
    save = Mock()

    monkeypatch.setattr(
        runner,
        "save_experiment_results",
        save,
    )

    runner.validate_execution_plan()

    save.assert_not_called()


def test_validation_mode_output(capsys):
    runner.validate_execution_plan()

    output = capsys.readouterr().out

    assert "Total experiments: 8" in output
    assert "average_precision" in output
    assert "Model fitting has not started." in output


# ============================================================
# Command Line Interface Tests
# ============================================================


@pytest.mark.parametrize(
    "arguments, should_execute",
    [
        ([], False),
        (["--execute"], True),
    ],
)
def test_cli_execution_mode(
    monkeypatch,
    arguments,
    should_execute,
):
    execute = Mock()
    validate = Mock()

    monkeypatch.setattr(
        runner,
        "execute_experiments",
        execute,
    )

    monkeypatch.setattr(
        runner,
        "validate_execution_plan",
        validate,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        ["run_experiments.py", *arguments],
    )

    runner.main()

    if should_execute:
        execute.assert_called_once_with()
        validate.assert_not_called()
    else:
        validate.assert_called_once_with()
        execute.assert_not_called()


def test_cli_invalid_argument(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_experiments.py", "--invalid"],
    )

    with pytest.raises(SystemExit) as exc_info:
        runner.main()

    assert exc_info.value.code == 2


def test_cli_help(monkeypatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_experiments.py", "--help"],
    )

    with pytest.raises(SystemExit) as exc_info:
        runner.main()

    assert exc_info.value.code == 0

    output = capsys.readouterr().out

    assert "--execute" in output


def test_completion_manifest(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    import json

    run_id = "manifest-test-run"

    report_path, model_directory = (
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            run_id,
        )
    )

    manifest_path = (
        report_path.parent / "manifest.json"
    )

    assert manifest_path.is_file()

    manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    assert manifest["schema_version"] == 1
    assert manifest["run_id"] == run_id
    assert manifest["status"] == "completed"

    assert manifest["experiment_count"] == len(
        fitted_pipelines
    )

    assert set(
        manifest["experiment_ids"]
    ) == set(fitted_pipelines)

    assert manifest["report_file"] == (
        "experiment_results.csv"
    )

    assert manifest["evaluation_split"] == (
        "Validation"
    )

    assert manifest["final_testing_performed"] is False

    assert manifest["completed_at_utc"]

    expected_models = {
        f"{experiment_id}.joblib"
        for experiment_id in fitted_pipelines
    }

    assert set(
        manifest["model_files"]
    ) == expected_models

    assert report_path.is_file()

    for model_name in expected_models:
        assert (
            model_directory / model_name
        ).is_file()



@pytest.mark.parametrize(
    "run_id",
    [
        "",
        "../invalid",
        "..",
        "invalid/run",
        "invalid\\run",
        "invalid run",
        "invalid:run",
        None,
    ],
)
def test_artifact_invalid_run_id(
    output_directories,
    ranked_results,
    fitted_pipelines,
    run_id,
):
    with pytest.raises(
        ValueError,
        match="Invalid run ID",
    ):
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            run_id,
        )


def test_artifact_empty_results(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    empty_results = ranked_results.iloc[0:0].copy()

    with pytest.raises(
        ValueError,
        match="Experiment results are empty",
    ):
        runner.save_experiment_results(
            empty_results,
            fitted_pipelines,
            "empty-results-run",
        )


def test_artifact_empty_pipelines(
    output_directories,
    ranked_results,
):
    with pytest.raises(
        ValueError,
        match="No fitted pipelines",
    ):
        runner.save_experiment_results(
            ranked_results,
            {},
            "empty-pipelines-run",
        )


def test_artifact_missing_experiment_id(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    invalid_results = ranked_results.drop(
        columns=["experiment_id"]
    )

    with pytest.raises(
        ValueError,
        match="Missing experiment_id column",
    ):
        runner.save_experiment_results(
            invalid_results,
            fitted_pipelines,
            "missing-id-run",
        )


def test_artifact_duplicate_experiment_ids(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    duplicate_results = ranked_results.iloc[
        [0, 0]
    ].copy()

    with pytest.raises(
        ValueError,
        match="Duplicate experiment IDs",
    ):
        runner.save_experiment_results(
            duplicate_results,
            fitted_pipelines,
            "duplicate-id-run",
        )


def test_artifact_invalid_experiment_id(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    invalid_results = ranked_results.copy()

    invalid_results["experiment_id"] = "../invalid"

    with pytest.raises(
        ValueError,
        match="Invalid experiment ID",
    ):
        runner.save_experiment_results(
            invalid_results,
            fitted_pipelines,
            "invalid-id-run",
        )


def test_artifact_mismatched_experiment_ids(
    output_directories,
    ranked_results,
    fitted_pipelines,
):
    invalid_results = ranked_results.copy()

    invalid_results["experiment_id"] = "EXP-999"

    with pytest.raises(
        ValueError,
        match="Experiment results and fitted pipelines do not match",
    ):
        runner.save_experiment_results(
            invalid_results,
            fitted_pipelines,
            "mismatched-id-run",
        )

    assert not (
        runner.MODELS_DIR / "mismatched-id-run"
    ).exists()

    assert not (
        runner.REPORTS_DIR / "mismatched-id-run"
    ).exists()



def assert_transaction_clean(run_id):
    """Verify that failed runs leave no artifacts."""

    assert not (
        runner.MODELS_DIR / run_id
    ).exists()

    assert not (
        runner.REPORTS_DIR / run_id
    ).exists()

    assert not list(
        runner.MODELS_DIR.glob(".staging-*")
    )

    assert not list(
        runner.REPORTS_DIR.glob(".staging-*")
    )


def test_rollback_model_serialization(
    output_directories,
    ranked_results,
    fitted_pipelines,
    monkeypatch,
):
    run_id = "rollback-model-run"

    def failing_dump(model, path, **kwargs):
        path.write_bytes(b"partial model")

        raise OSError("Simulated model failure")

    monkeypatch.setattr(
        runner.joblib,
        "dump",
        failing_dump,
    )

    with pytest.raises(
        OSError,
        match="Simulated model failure",
    ):
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            run_id,
        )

    assert_transaction_clean(run_id)


def test_rollback_report_serialization(
    output_directories,
    ranked_results,
    fitted_pipelines,
    monkeypatch,
):
    run_id = "rollback-report-run"

    def failing_csv(self, path, **kwargs):
        path.write_text(
            "partial report",
            encoding="utf-8",
        )

        raise OSError("Simulated report failure")

    monkeypatch.setattr(
        type(ranked_results),
        "to_csv",
        failing_csv,
    )

    with pytest.raises(
        OSError,
        match="Simulated report failure",
    ):
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            run_id,
        )

    assert_transaction_clean(run_id)


def test_rollback_manifest_serialization(
    output_directories,
    ranked_results,
    fitted_pipelines,
    monkeypatch,
):
    run_id = "rollback-manifest-run"

    def failing_manifest(data, file, **kwargs):
        file.write("partial manifest")

        raise OSError("Simulated manifest failure")

    monkeypatch.setattr(
        runner.json,
        "dump",
        failing_manifest,
    )

    with pytest.raises(
        OSError,
        match="Simulated manifest failure",
    ):
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            run_id,
        )

    assert_transaction_clean(run_id)


def test_rollback_manifest_publication(
    output_directories,
    ranked_results,
    fitted_pipelines,
    monkeypatch,
):
    run_id = "rollback-publication-run"

    original_rename = runner.Path.rename

    def failing_rename(self, target):
        if self.name == "manifest.json":
            raise OSError(
                "Simulated publication failure"
            )

        return original_rename(self, target)

    monkeypatch.setattr(
        runner.Path,
        "rename",
        failing_rename,
    )

    with pytest.raises(
        OSError,
        match="Simulated publication failure",
    ):
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            run_id,
        )

    assert_transaction_clean(run_id)



@pytest.mark.parametrize(
    "existing_directory",
    ["models", "reports", "both"],
)
def test_collision_preserves_existing_artifacts(
    output_directories,
    ranked_results,
    fitted_pipelines,
    existing_directory,
):
    run_id = "collision-protection-run"

    model_directory = runner.MODELS_DIR / run_id
    report_directory = runner.REPORTS_DIR / run_id

    existing_files = {}

    if existing_directory in ["models", "both"]:
        model_directory.mkdir(
            parents=True,
            exist_ok=False,
        )

        model_path = model_directory / "existing.joblib"
        model_path.write_bytes(b"existing model")

        existing_files[model_path] = b"existing model"

    if existing_directory in ["reports", "both"]:
        report_directory.mkdir(
            parents=True,
            exist_ok=False,
        )

        report_path = (
            report_directory / "experiment_results.csv"
        )

        report_path.write_bytes(b"existing report")

        existing_files[report_path] = b"existing report"

    with pytest.raises(
        FileExistsError,
        match="Experiment run already exists",
    ):
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            run_id,
        )

    for path, original_content in existing_files.items():
        assert path.is_file()
        assert path.read_bytes() == original_content

    assert model_directory.exists() == (
        existing_directory in ["models", "both"]
    )

    assert report_directory.exists() == (
        existing_directory in ["reports", "both"]
    )

    assert not list(
        runner.MODELS_DIR.glob(".staging-*")
    )

    assert not list(
        runner.REPORTS_DIR.glob(".staging-*")
    )



@pytest.mark.parametrize(
    "run_id",
    [
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *[f"COM{i}" for i in range(1, 10)],
        *[f"LPT{i}" for i in range(1, 10)],
        "con",
        "nul",
        "Com1",
        "Lpt9",
    ],
)
def test_windows_reserved_run_id(
    output_directories,
    ranked_results,
    fitted_pipelines,
    run_id,
):
    with pytest.raises(
        ValueError,
        match="Invalid run ID",
    ):
        runner.save_experiment_results(
            ranked_results,
            fitted_pipelines,
            run_id,
        )

    assert not list(
        runner.MODELS_DIR.glob(".staging-*")
    )

    assert not list(
        runner.REPORTS_DIR.glob(".staging-*")
    )
