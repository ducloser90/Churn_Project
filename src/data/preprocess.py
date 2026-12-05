
"""
Build the preprocessing step used inside every model pipeline.

Same encoder as notebook 06: numeric columns pass through unchanged (tree
models do not need scaling; ``scale=True`` is available for linear models)
and categorical columns are one-hot encoded with the first level dropped
as the baseline. Because it lives inside the model ``Pipeline``, it is fit
on the training data only and travels with the saved model.
"""

import logging

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.utils import config

logger = logging.getLogger(__name__)


def make_preprocessor(scale: bool = False) -> ColumnTransformer:
    """Build the (unfitted) preprocessing transformer.

    Args:
        scale: Standardise the numeric columns (needed by linear or
            distance-based models, not by tree-based ones).

    Returns:
        An unfitted ColumnTransformer that outputs a pandas DataFrame.
        Unseen categories at inference time are encoded as all zeros.
    """
    return ColumnTransformer(
        [
            (
                "num",
                StandardScaler() if scale else "passthrough",
                config.NUMERIC_COLS,
            ),
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                config.CATEGORICAL_COLS,
            ),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


if __name__ == "__main__":
    from src.data.clean import clean_data
    from src.data.load_data import load_data
    from src.data.split_data import split_data
    from src.data.validate_data import validate_data
    from src.utils.logging_config import setup_logging

    setup_logging()

    df = clean_data(validate_data(load_data()))
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)

    preprocessor = make_preprocessor(scale=False)
    X_train_encoded = preprocessor.fit_transform(X_train)
    logger.info("Encoded train: %s", X_train_encoded.shape)
