
"""
Evaluate classification performance and select the decision threshold.
"""

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils import config

logger = logging.getLogger(__name__)


def _validate_binary_problem(
    proba: np.ndarray | None,
    y: pd.Series | np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Check that labels (and probabilities, if given) are usable."""
    labels = np.asarray(y)

    if labels.ndim != 1 or len(labels) == 0:
        raise ValueError("y must be one-dimensional and non-empty.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("y must contain only binary labels: 0 and 1.")

    if np.unique(labels).size != 2:
        raise ValueError("y must contain both classes: 0 and 1.")

    if proba is None:
        return None, labels

    probabilities = np.asarray(proba, dtype=float)

    if probabilities.ndim != 1:
        raise ValueError("proba and y must be one-dimensional.")

    if len(probabilities) != len(labels):
        raise ValueError("proba and y must have equal, non-zero lengths.")

    if not np.isfinite(probabilities).all():
        raise ValueError("proba must contain only finite values.")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probabilities must be between 0 and 1.")

    return probabilities, labels


def threshold_grid() -> np.ndarray:
    """Candidate thresholds: 0.10, 0.11, ..., 0.90 (notebook 09)."""
    first = round(config.THRESHOLD_GRID_MIN / config.THRESHOLD_GRID_STEP)
    last = round(config.THRESHOLD_GRID_MAX / config.THRESHOLD_GRID_STEP)

    return np.round(
        np.arange(first, last + 1) * config.THRESHOLD_GRID_STEP, 2
    )


def best_threshold(
    proba: np.ndarray,
    y: pd.Series | np.ndarray,
    beta: float = config.THRESHOLD_BETA,
) -> float:
    """Find the classification threshold maximizing validation F-beta.

    Scans the grid from ``threshold_grid`` and returns the threshold with
    the best F-beta (the lowest one if several tie), as in notebook 09.

    Args:
        proba: Predicted probabilities for the positive class.
        y: True binary labels (0 or 1).
        beta: Weight assigned to recall relative to precision.
            Values greater than 1 favor recall.

    Returns:
        The threshold maximizing F-beta.

    Raises:
        ValueError: If beta is not positive or inputs are invalid.
    """
    if beta <= 0:
        raise ValueError("beta must be greater than zero.")

    probabilities, labels = _validate_binary_problem(proba, y)

    grid = threshold_grid()
    scores = [
        fbeta_score(
            labels,
            (probabilities >= threshold).astype(int),
            beta=beta,
            zero_division=0,
        )
        for threshold in grid
    ]

    return float(grid[int(np.argmax(scores))])


def evaluate(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    threshold: float = config.THRESHOLD,
    split: str = "val",
) -> dict[str, Any]:
    """Evaluate a fitted pipeline at a fixed threshold.

    Computes ranking metrics from predicted probabilities and
    classification metrics from thresholded predictions.

    Args:
        model: Fitted pipeline (or any estimator with ``predict_proba``).
        X: Cleaned features.
        y: True binary labels (0 or 1).
        threshold: Probability cutoff for predicting churn.
        split: Dataset label used in the log message.

    Returns:
        Dictionary containing evaluation metrics and error counts.

    Raises:
        ValueError: If the threshold is outside [0, 1], the input
            lengths differ, or y does not contain both classes.
    """
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    _, labels = _validate_binary_problem(None, y)

    if len(labels) != len(X):
        raise ValueError("X and y must have matching, non-zero lengths.")

    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    metrics: dict[str, Any] = {
        "threshold": threshold,
        "roc_auc": roc_auc_score(labels, probabilities),
        "pr_auc": average_precision_score(labels, probabilities),
        "recall": recall_score(
            labels, predictions, zero_division=0
        ),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "f1": f1_score(labels, predictions, zero_division=0),
        "f2": fbeta_score(
            labels, predictions, beta=2, zero_division=0
        ),
        "accuracy": accuracy_score(labels, predictions),
        "missed_churners_FN": int(fn),
        "false_alarms_FP": int(fp),
    }

    metrics = {
        key: round(float(value), 4)
        if isinstance(value, (float, np.floating))
        else value
        for key, value in metrics.items()
    }

    logger.info("[%s] Evaluation metrics: %s", split, metrics)

    return metrics


def risk_bands(
    proba: np.ndarray,
    y: pd.Series | np.ndarray,
    edges: list[float] = config.RISK_BAND_EDGES,
) -> list[dict[str, Any]]:
    """Group customers by score and report the churn actually observed.

    Same table as notebook 11, section 3. The score is not a calibrated
    probability (class weights push it up), so the observed churn rate per
    band is what should be communicated.

    Args:
        proba: Model scores for the positive class.
        y: True binary labels (0 or 1).
        edges: Band boundaries, e.g. [0, 0.2, ..., 1]. Bands are
            (lower, upper], and the first band also includes its lower edge.

    Returns:
        One dict per band with ``lower``, ``upper``, ``customers`` and
        ``actual_churn_rate`` (None for an empty band).
    """
    probabilities, labels = _validate_binary_problem(proba, y)

    rows: list[dict[str, Any]] = []

    for i, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        in_band = (probabilities > lower) & (probabilities <= upper)
        if i == 0:
            in_band |= probabilities == lower

        customers = int(in_band.sum())
        rows.append(
            {
                "lower": float(lower),
                "upper": float(upper),
                "customers": customers,
                "actual_churn_rate": (
                    round(float(labels[in_band].mean()), 3)
                    if customers
                    else None
                ),
            }
        )

    return rows


if __name__ == "__main__":
    from src.data.clean import clean_data
    from src.data.load_data import load_data
    from src.data.split_data import split_data
    from src.data.validate_data import validate_data
    from src.models.train import train_model
    from src.utils.logging_config import setup_logging

    setup_logging()

    df = clean_data(validate_data(load_data()))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    model = train_model(X_train, y_train)

    results = evaluate(
        model,
        X_val,
        y_val,
        split="validation",
    )
