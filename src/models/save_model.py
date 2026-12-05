
import json
import logging
from typing import Any, Mapping

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

import src.utils.config as config


log = logging.getLogger(__name__)


def save_model(
    pipeline: Pipeline,
    metrics: Mapping[str, Any],
    params: Mapping[str, Any],
    threshold: float,
    background: pd.DataFrame,
    bands: list[dict[str, Any]],
) -> None:
    """Save the trained pipeline, threshold, metrics and explanation data.

    Args:
        pipeline: Fitted pipeline (encoding + Random Forest).
        metrics: Evaluation results, potentially for multiple data splits.
        params: Hyperparameters used to train the final model.
        threshold: Decision threshold selected using validation data.
        background: Cleaned training sample used to explain predictions.
        bands: Risk-band table (score range -> observed churn rate).

    Raises:
        ValueError: If the decision threshold is outside [0, 1].
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    # Ensure the output directory exists.
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # Save everything required for inference in one artifact.
    artifact = {
        "pipeline": pipeline,
        "threshold": float(threshold),
        "params": dict(params),
        "background": background,
        "risk_bands": bands,
    }

    joblib.dump(artifact, config.MODEL_PATH)

    # Save the threshold separately for APIs and monitoring tools.
    threshold_data = {
        "threshold": float(threshold),
        "beta": float(config.THRESHOLD_BETA),
    }

    threshold_path = config.ARTIFACTS_DIR / "threshold.json"
    threshold_path.write_text(
        json.dumps(threshold_data, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # Save evaluation metrics for reproducibility and reporting.
    metrics_data = {
        "threshold": float(threshold),
        **dict(metrics),
        "risk_bands": bands,
    }

    config.METRICS_PATH.write_text(
        json.dumps(metrics_data, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    log.info("Model saved to %s", config.MODEL_PATH)
    log.info("Threshold saved: %.4f", threshold)
    log.info("Metrics saved to %s", config.METRICS_PATH)
