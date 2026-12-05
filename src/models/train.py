
"""
Train a Random Forest churn classifier.
"""

import logging
from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.data.preprocess import make_preprocessor
from src.utils import config

logger = logging.getLogger(__name__)


def build_model(params: Mapping[str, Any] | None = None) -> Pipeline:
    """Build an unfitted pipeline: encoding -> Random Forest.

    Starts from the balanced baseline in ``config.BASE_PARAMS`` (notebook 07)
    and applies the optional overrides on top. ``pos_weight`` is the tuned
    way of handling class imbalance used in notebook 08: it is translated
    into ``class_weight={0: 1.0, 1: pos_weight}`` (a churner counts
    ``pos_weight`` times more than a stayer) and replaces ``"balanced"``.

    Args:
        params: Optional hyperparameter overrides, e.g. Optuna's best params.

    Returns:
        An unfitted scikit-learn Pipeline with steps ``prep`` and ``model``.
    """
    overrides = dict(params or {})
    pos_weight = overrides.pop("pos_weight", None)

    model_params = {**config.BASE_PARAMS, **overrides}
    if pos_weight is not None:
        model_params["class_weight"] = {0: 1.0, 1: float(pos_weight)}

    return Pipeline(
        [
            ("prep", make_preprocessor(scale=False)),
            ("model", RandomForestClassifier(**model_params)),
        ]
    )


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    params: Mapping[str, Any] | None = None,
) -> Pipeline:
    """Fit the pipeline on the training set only.

    Args:
        X_train: Cleaned training features (see ``clean_data``).
        y_train: Binary training labels (0 = stayed, 1 = churned).
        params: Optional hyperparameter overrides.

    Returns:
        The fitted pipeline (encoding + Random Forest).

    Raises:
        ValueError: If the training labels do not contain both classes.
    """
    classes = np.unique(y_train)

    if not np.array_equal(classes, np.array([0, 1])):
        raise ValueError(
            "Training labels must contain both classes: 0 and 1."
        )

    logger.info(
        "Starting Random Forest training with %d training samples.",
        len(y_train),
    )

    model = build_model(params).fit(X_train, y_train)

    logger.info("Random Forest training completed.")

    return model


if __name__ == "__main__":
    from src.data.clean import clean_data
    from src.data.load_data import load_data
    from src.data.split_data import split_data
    from src.data.validate_data import validate_data
    from src.utils.logging_config import setup_logging

    setup_logging()

    df = clean_data(validate_data(load_data()))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    model = train_model(X_train, y_train)
