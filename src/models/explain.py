
"""
Explain a single prediction with a model-agnostic, dependency-free method.

For each feature we ask: "how much does THIS customer's value of the feature
move the score, compared with the values of typical customers?" We replace
the feature with the values of a small background sample of training
customers, average the resulting scores, and report the difference.

    contribution(feature) = score(customer)
                            - mean score(customer with feature := background)

Positive = this customer's value raises the risk; negative = lowers it.
It only needs ``predict_proba``, so it works with any pipeline and adds no
extra dependency. It is a local, one-feature-at-a-time explanation: it does
not capture interactions the way SHAP does.
"""

from typing import Any

import pandas as pd

from src.utils import config


def build_background(
    X_train: pd.DataFrame,
    size: int = config.EXPLAIN_BACKGROUND_SIZE,
) -> pd.DataFrame:
    """Draw the background sample of cleaned training customers to keep."""
    sample = X_train[config.FEATURE_COLS].sample(
        n=min(size, len(X_train)),
        random_state=config.RANDOM_STATE,
    )
    return sample.reset_index(drop=True)


def _label(column: str, value: Any) -> str:
    """Human-readable ``feature = value`` text."""
    shown = f"{value:g}" if isinstance(value, (int, float)) else str(value)
    return f"{column.replace('_', ' ')} = {shown.replace('_', ' ')}"


def explain_customer(
    pipeline: Any,
    x: pd.DataFrame,
    background: pd.DataFrame,
    top: int = 6,
) -> list[tuple[str, float]]:
    """Return the features that move one customer's score the most.

    Args:
        pipeline: Fitted pipeline with ``predict_proba``.
        x: One cleaned customer (a one-row DataFrame, see ``clean_features``).
        background: Cleaned training sample stored with the model.
        top: Number of features to return.

    Returns:
        ``(label, contribution)`` pairs, sorted by absolute contribution.
        Contributions are changes in the score (0-1 scale).
    """
    columns = config.FEATURE_COLS
    customer = x[columns].iloc[[0]].reset_index(drop=True)
    n = len(background)

    score = float(pipeline.predict_proba(customer)[0, 1])

    variants = []
    for column in columns:
        frame = pd.concat([customer] * n, ignore_index=True)
        frame[column] = background[column].to_numpy()
        variants.append(frame)

    scores = pipeline.predict_proba(
        pd.concat(variants, ignore_index=True)
    )[:, 1].reshape(len(columns), n)

    contributions = score - scores.mean(axis=1)

    ranked = sorted(
        zip(columns, contributions),
        key=lambda item: abs(item[1]),
        reverse=True,
    )[:top]

    return [
        (_label(column, customer.at[0, column]), float(value))
        for column, value in ranked
    ]
