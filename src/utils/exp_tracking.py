"""
MLflow experiment tracking helpers for the ML pipeline.
"""

import logging
import math
import re
from numbers import Real
from typing import Any, Mapping

import mlflow

import src.utils.config as config


log = logging.getLogger(__name__)

_configured = False

# MLflow only accepts alphanumerics, "_", "-", ".", " ", ":" and "/" in names.
_INVALID_NAME_CHARS = re.compile(r"[^0-9A-Za-z_\-. :/]")

# Shortest param value limit across MLflow versions (older versions: 250).
_MAX_PARAM_VALUE_LENGTH = 250


def _clean_name(name: Any) -> str:
    """Replace characters MLflow rejects in param and metric names."""
    return _INVALID_NAME_CHARS.sub("_", str(name).strip())


def _setup() -> None:
    """Configure the MLflow tracking URI and experiment once per process.

    New experiments store their artifacts under ``artifacts/mlruns`` so that
    nothing is written relative to the current working directory.
    """
    global _configured

    if _configured:
        return

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)

    if mlflow.get_experiment_by_name(config.EXPERIMENT_NAME) is None:
        mlflow.create_experiment(
            config.EXPERIMENT_NAME,
            artifact_location=(config.ARTIFACTS_DIR / "mlruns").as_uri(),
        )
    mlflow.set_experiment(config.EXPERIMENT_NAME)

    _configured = True

    log.info(
        "MLflow configured: experiment='%s', tracking_uri='%s'",
        config.EXPERIMENT_NAME,
        config.MLFLOW_TRACKING_URI,
    )


def log_run(
    run_name: str,
    params: Mapping[str, Any],
    metrics: Mapping[str, Any],
) -> str | None:
    """Log model parameters and numeric metrics to an MLflow run.

    Experiment tracking must never break the pipeline: if MLflow fails,
    the error is logged and the function returns None, so a trained model
    is not lost because of a tracking problem.

    Args:
        run_name: Descriptive name for the experiment run.
        params: Hyperparameters and other run configuration values.
        metrics: Evaluation metrics to record. Numeric, finite values
            are logged; booleans, NaN/inf and non-numeric values are skipped.
            Characters MLflow does not allow in names are replaced by "_".

    Returns:
        The MLflow run ID, or None if logging failed.
    """
    try:
        _setup()

        mlflow_params = {
            _clean_name(key): str(value)[:_MAX_PARAM_VALUE_LENGTH]
            for key, value in params.items()
        }

        mlflow_metrics = {
            _clean_name(key): float(value)
            for key, value in metrics.items()
            if (
                isinstance(value, Real)
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            )
        }

        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(mlflow_params)

            if mlflow_metrics:
                mlflow.log_metrics(mlflow_metrics)

        log.info(
            "Logged MLflow run '%s' (id=%s) to experiment '%s'",
            run_name,
            run.info.run_id,
            config.EXPERIMENT_NAME,
        )
        return run.info.run_id

    except Exception:
        log.exception(
            "MLflow logging failed for run '%s'; continuing without tracking",
            run_name,
        )
        return None