"""
mlflow_rest.py

Reusable helper module for communicating with an MLflow Tracking Server
hosted on DagsHub. This module does NOT start or host an MLflow server -
it only provides utility functions for configuring the client, logging
runs/params/metrics/artifacts, and managing the model registry.

Environment variables required:
    DAGSHUB_USERNAME     - DagsHub account/organization username
    DAGSHUB_REPO         - DagsHub repository name
    DAGSHUB_TOKEN        - DagsHub access token (used as MLflow password)
    MLFLOW_EXPERIMENT    - Name of the MLflow experiment to use

Compatible with Python 3.11.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import logging

from dotenv import load_dotenv
load_dotenv()

import mlflow
from mlflow.entities import Run
from mlflow.entities.model_registry import ModelVersion
from mlflow.tracking import MlflowClient

logger = logging.getLogger(__name__)
if not logger.handlers:
    _handler = logging.StreamHandler()
    _formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    _handler.setFormatter(_formatter)
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


class MLflowConfigError(Exception):
    """Raised when required MLflow/DagsHub configuration is missing or invalid."""


class MLflowOperationError(Exception):
    """Raised when an MLflow operation (logging, registry, download, etc.) fails."""


def _get_required_env(var_name: str) -> str:
    """
    Fetch a required environment variable.

    Args:
        var_name: Name of the environment variable to fetch.

    Returns:
        The value of the environment variable.

    Raises:
        MLflowConfigError: If the environment variable is not set or empty.
    """
    value = os.environ.get(var_name)
    if not value:
        raise MLflowConfigError(
            f"Required environment variable '{var_name}' is not set."
        )
    return value


def configure_mlflow() -> MlflowClient:
    """
    Configure the MLflow tracking URI, authentication, and active experiment
    based on environment variables, and return a ready-to-use MlflowClient.

    Required environment variables:
        DAGSHUB_USERNAME, DAGSHUB_REPO, DAGSHUB_TOKEN, MLFLOW_EXPERIMENT

    Returns:
        MlflowClient: A configured MLflow tracking client.

    Raises:
        MLflowConfigError: If required environment variables are missing.
        MLflowOperationError: If the tracking server cannot be reached or the
            experiment cannot be set.
    """
    try:
        tracking_uri = _get_required_env("MLFLOW_TRACKING_URI")
        token = _get_required_env("DAGSHUB_TOKEN")
        experiment_name = _get_required_env("MLFLOW_EXPERIMENT")
        username = _get_required_env("DAGSHUB_USERNAME")
        os.environ["MLFLOW_TRACKING_USERNAME"] = username
        os.environ["MLFLOW_TRACKING_PASSWORD"] = token
        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        client = MlflowClient(tracking_uri=tracking_uri)

        logger.info(
            "MLflow configured. tracking_uri=%s experiment=%s",
            tracking_uri,
            experiment_name,
        )
        return client

    except MLflowConfigError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(f"Failed to configure MLflow: {exc}") from exc


def start_run(run_name: Optional[str] = None) -> Run:
    """
    Start a new MLflow run under the currently configured experiment.

    Args:
        run_name: Optional human-readable name for the run.

    Returns:
        Run: The active MLflow run object.

    Raises:
        MLflowOperationError: If the run cannot be started.
    """
    try:
        active_run = mlflow.start_run(run_name=run_name)
        logger.info(
            "Started MLflow run. run_id=%s run_name=%s",
            active_run.info.run_id,
            run_name,
        )
        return active_run
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(f"Failed to start MLflow run: {exc}") from exc


def log_params(params: Dict[str, Any]) -> None:
    """
    Log multiple parameters to the currently active MLflow run.

    Args:
        params: Mapping of parameter names to values.

    Raises:
        MLflowOperationError: If parameter logging fails.
    """
    if not params:
        logger.warning("log_params called with an empty dictionary; skipping.")
        return

    try:
        mlflow.log_params(params)
        logger.info("Logged %d parameter(s): %s", len(params), list(params.keys()))
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(f"Failed to log parameters: {exc}") from exc


def log_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    """
    Log multiple metrics to the currently active MLflow run.

    Args:
        metrics: Mapping of metric names to numeric values.
        step: Optional training step/epoch associated with these metrics.

    Raises:
        MLflowOperationError: If metric logging fails.
    """
    if not metrics:
        logger.warning("log_metrics called with an empty dictionary; skipping.")
        return

    try:
        mlflow.log_metrics(metrics, step=step)
        logger.info("Logged %d metric(s): %s", len(metrics), list(metrics.keys()))
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(f"Failed to log metrics: {exc}") from exc


def log_artifact(path: Path, artifact_path: Optional[str] = None) -> None:
    """
    Upload a single file as an artifact of the currently active MLflow run.

    Args:
        path: Path to the local file to upload.
        artifact_path: Optional subdirectory within the run's artifact store.

    Raises:
        MLflowOperationError: If the file does not exist or upload fails.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise MLflowOperationError(f"Artifact file does not exist: {file_path}")

    try:
        mlflow.log_artifact(str(file_path), artifact_path=artifact_path)
        logger.info("Uploaded artifact file: %s", file_path)
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(
            f"Failed to upload artifact '{file_path}': {exc}"
        ) from exc


def log_directory(path: Path, artifact_path: Optional[str] = None) -> None:
    """
    Recursively upload an entire directory as artifacts of the currently
    active MLflow run.

    Args:
        path: Path to the local directory to upload.
        artifact_path: Optional subdirectory within the run's artifact store.

    Raises:
        MLflowOperationError: If the directory does not exist or upload fails.
    """
    dir_path = Path(path)
    if not dir_path.is_dir():
        raise MLflowOperationError(f"Artifact directory does not exist: {dir_path}")

    try:
        mlflow.log_artifacts(str(dir_path), artifact_path=artifact_path)
        logger.info("Uploaded artifact directory: %s", dir_path)
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(
            f"Failed to upload directory '{dir_path}': {exc}"
        ) from exc


def register_model(model_uri: str, model_name: str) -> ModelVersion:
    """
    Register a trained model in the MLflow Model Registry.

    Args:
        model_uri: URI of the model to register, e.g. "runs:/<run_id>/model".
        model_name: Name under which the model should be registered.

    Returns:
        ModelVersion: The newly created model version.

    Raises:
        MLflowOperationError: If registration fails.
    """
    try:
        model_version = mlflow.register_model(model_uri=model_uri, name=model_name)
        logger.info(
            "Registered model '%s' version %s from %s",
            model_name,
            model_version.version,
            model_uri,
        )
        return model_version
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(
            f"Failed to register model '{model_name}' from '{model_uri}': {exc}"
        ) from exc


def get_latest_model(
    model_name: str, stages: Optional[List[str]] = None
) -> ModelVersion:
    """
    Retrieve the latest registered version of a model.

    Args:
        model_name: Name of the registered model.
        stages: Optional list of stages to filter by (e.g. ["Production"]).
            If omitted, the latest version across all stages is returned.

    Returns:
        ModelVersion: The latest matching registered model version.

    Raises:
        MLflowOperationError: If no versions are found or the query fails.
    """
    try:
        client = MlflowClient()
        versions = client.get_latest_versions(name=model_name, stages=stages)

        if not versions:
            raise MLflowOperationError(
                f"No registered versions found for model '{model_name}'."
            )

        latest = max(versions, key=lambda v: int(v.version))
        logger.info(
            "Retrieved latest version for model '%s': version %s",
            model_name,
            latest.version,
        )
        return latest
    except MLflowOperationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(
            f"Failed to fetch latest version for model '{model_name}': {exc}"
        ) from exc


def download_model(model_name: str, output_dir: Path) -> Path:
    """
    Download the latest registered version of a model to a local directory.

    Args:
        model_name: Name of the registered model.
        output_dir: Local directory where the model should be downloaded.

    Returns:
        Path: Path to the local directory containing the downloaded model.

    Raises:
        MLflowOperationError: If the model cannot be found or downloaded.
    """
    try:
        latest_version = get_latest_model(model_name)
        model_uri = f"models:/{model_name}/{latest_version.version}"

        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)

        downloaded_path = mlflow.artifacts.download_artifacts(
            artifact_uri=model_uri, dst_path=str(destination)
        )

        logger.info(
            "Downloaded model '%s' version %s to %s",
            model_name,
            latest_version.version,
            downloaded_path,
        )
        return Path(downloaded_path)
    except MLflowOperationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(
            f"Failed to download model '{model_name}': {exc}"
        ) from exc


def end_run(status: str = "FINISHED") -> None:
    """
    Safely end the currently active MLflow run, if one exists.

    Args:
        status: Final status to assign to the run
            (e.g. "FINISHED", "FAILED", "KILLED").

    Raises:
        MLflowOperationError: If ending the run fails unexpectedly.
    """
    try:
        active_run = mlflow.active_run()
        if active_run is None:
            logger.warning("end_run called but no active MLflow run was found.")
            return

        run_id = active_run.info.run_id
        mlflow.end_run(status=status)
        logger.info("Ended MLflow run. run_id=%s status=%s", run_id, status)
    except Exception as exc:  # noqa: BLE001
        raise MLflowOperationError(f"Failed to end MLflow run: {exc}") from exc