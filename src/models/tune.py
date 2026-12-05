
"""
Tune Random Forest hyperparameters with Optuna using validation F2.
"""

import logging
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import fbeta_score

from src.models.train import train_model
from src.utils import config

logger = logging.getLogger(__name__)


def tune(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    X_val: pd.DataFrame,
    y_val: pd.Series | np.ndarray,
    n_trials: int = config.N_TUNING_TRIALS,
) -> dict[str, Any]:
    """Find the best Random Forest hyperparameters using Optuna.

    Same search as notebook 08: each trial fits a model on the training
    set and scores F2 on the validation set at the default 0.50 threshold,
    so ``pos_weight`` (how much more a churner counts than a stayer) is what
    sets the precision / recall trade-off.

    Args:
        X_train: Cleaned training features.
        y_train: Binary training labels.
        X_val: Cleaned validation features.
        y_val: Binary validation labels.
        n_trials: Number of Optuna trials to execute.

    Returns:
        A dictionary containing the best hyperparameter values.

    Raises:
        ValueError: If n_trials is less than one.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    logger.info("Starting hyperparameter tuning: %d trials.", n_trials)

    def objective(trial: optuna.Trial) -> float:
        """Train and evaluate one hyperparameter configuration."""
        params: dict[str, int | float] = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 100, 500, step=50
            ),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 50
            ),
            "max_features": trial.suggest_float("max_features", 0.1, 1.0),
            "pos_weight": trial.suggest_float("pos_weight", 1.0, 6.0),
        }

        model = train_model(X_train, y_train, params=params)

        positive_probabilities = model.predict_proba(X_val)[:, 1]

        return float(
            fbeta_score(
                y_val,
                (positive_probabilities >= config.THRESHOLD).astype(int),
                beta=config.THRESHOLD_BETA,
            )
        )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE),
    )

    study.optimize(objective, n_trials=n_trials)

    logger.info(
        "Tuning completed. Best validation F2: %.4f. "
        "Best parameters: %s",
        study.best_value,
        study.best_params,
    )

    return study.best_params


if __name__ == "__main__":
    from src.data.clean import clean_data
    from src.data.load_data import load_data
    from src.data.split_data import split_data
    from src.data.validate_data import validate_data
    from src.utils.logging_config import setup_logging

    setup_logging()

    df = clean_data(validate_data(load_data()))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    best_params = tune(X_train, y_train, X_val, y_val)
