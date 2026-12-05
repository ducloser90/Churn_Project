
"""
Split the dataset into training, validation, and test sets.
"""

import logging
import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils import config

logger = logging.getLogger(__name__)


def split_data(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Split the dataset into stratified train, validation, and test sets.

    Expects the CLEANED table from ``clean_data`` (binary ``churn`` target,
    no customer ID, snake_case columns), exactly like notebook 02. The
    target is separated from the feature matrix.

    The configured test and validation sizes are fractions of the
    complete dataset.

    Args:
        df: Cleaned DataFrame containing features and the ``churn`` target.

    Returns:
        A tuple containing, in order:
            X_train, X_val, X_test, y_train, y_val, y_test.

    Raises:
        ValueError: If the configured split sizes are invalid or
            the target does not contain both classes in sufficient
            numbers for stratified splitting.
    """
    # Validate split proportions.
    if not 0 < config.TEST_SIZE < 1:
        raise ValueError("TEST_SIZE must be between 0 and 1.")

    if not 0 < config.VAL_SIZE < 1:
        raise ValueError("VAL_SIZE must be between 0 and 1.")

    if config.TEST_SIZE + config.VAL_SIZE >= 1:
        raise ValueError(
            "TEST_SIZE + VAL_SIZE must be less than 1."
        )

    # Separate features and binary target.
    y = df[config.CLEAN_TARGET].astype(int)
    X = df.drop(columns=[config.CLEAN_TARGET])

    # Reserve the test set.
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )

    # Convert the overall validation fraction into a fraction
    # of the remaining data.
    val_fraction = config.VAL_SIZE / (1 - config.TEST_SIZE)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=val_fraction,
        stratify=y_temp,
        random_state=config.RANDOM_STATE,
    )

    logger.info(
        "Data split completed: train=%d (%.1f%%), "
        "validation=%d (%.1f%%), test=%d (%.1f%%).",
        len(X_train),
        len(X_train) / len(df) * 100,
        len(X_val),
        len(X_val) / len(df) * 100,
        len(X_test),
        len(X_test) / len(df) * 100,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    from src.data.clean import clean_data
    from src.data.load_data import load_data
    from src.data.validate_data import validate_data
    from src.utils.logging_config import setup_logging

    setup_logging()

    df = clean_data(validate_data(load_data()))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
