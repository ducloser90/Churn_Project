
"""
Clean the raw Telco churn table.

This is the single implementation of notebook 01 ("Setup, loading and
cleaning"). It is used by the training pipeline AND by inference
(API / app), so a customer is always encoded exactly like the training data.

    raw CSV / raw API payload  ->  clean_features()  ->  model
    raw CSV                    ->  clean_data()      ->  split -> train
"""

import logging
import re

import pandas as pd

from src.utils import config

logger = logging.getLogger(__name__)


def to_snake(name: str) -> str:
    """Convert a column name to snake_case (``customerID`` -> ``customer_id``)."""
    name = name.strip()
    # split camelCase: customerID -> customer_ID
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    # anything that is not a letter/digit -> underscore
    name = re.sub(r"[^0-9a-zA-Z]+", "_", name)
    return name.strip("_").lower()


def clean_text(s: pd.Series) -> pd.Series:
    """Strip, lowercase and replace symbols with ``_`` (``Fiber optic`` -> ``fiber_optic``)."""
    return (
        s.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )


def parse_total_charges(s: pd.Series) -> pd.Series:
    """Convert ``TotalCharges`` to numbers; blanks / invalid text become NaN.

    The raw CSV stores this column as text with blank strings for the 11
    brand-new customers (tenure = 0). This is the only place where that
    conversion is implemented: ``clean_features`` uses it (then fills NaN
    with 0) and ``validate_data`` uses it to check the raw column.
    """
    return pd.to_numeric(s.astype(str).str.strip(), errors="coerce")


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the feature columns of a raw table (training or inference).

    Applies notebook 01 steps 2-4 to the features: snake_case names,
    standardised text, redundant levels folded into ``no``,
    ``senior_citizen`` as yes/no and ``total_charges`` as a number
    (blank / missing -> 0, i.e. brand-new customers not yet billed).

    The target and the customer ID are NOT required. If present they are
    kept (renamed) so that :func:`clean_data` can finish the job.

    Args:
        df: Raw table with the original Telco column names.

    Returns:
        A new DataFrame with cleaned values and snake_case names.
    """
    df = df.copy()
    df.columns = [to_snake(c) for c in df.columns]

    missing = [c for c in config.FEATURE_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Text columns (senior_citizen is handled separately because it is 0/1).
    text_cols = [c for c in config.CATEGORICAL_COLS if c != "senior_citizen"]
    if config.CLEAN_TARGET in df.columns:
        text_cols.append(config.CLEAN_TARGET)
    for c in text_cols:
        df[c] = clean_text(df[c])

    # Fold levels already implied by other columns into "no".
    for c in config.INTERNET_ADDON_COLS:
        df[c] = df[c].replace("no_internet_service", "no")
    df["multiple_lines"] = df["multiple_lines"].replace("no_phone_service", "no")

    # senior_citizen: 0/1 -> no/yes, like the other binary columns.
    if pd.api.types.is_numeric_dtype(df["senior_citizen"]):
        df["senior_citizen"] = df["senior_citizen"].map({0: "no", 1: "yes"})
    else:
        df["senior_citizen"] = clean_text(df["senior_citizen"])

    # total_charges: blank space / missing -> 0 (11 new customers, tenure = 0).
    df["total_charges"] = parse_total_charges(df["total_charges"]).fillna(0.0)

    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the full raw training table (features + target).

    Same result as notebook 01: the target becomes ``churn`` = 1/0 and the
    unique ``customer_id`` is dropped.

    Args:
        df: Raw table including ``Churn`` and ``customerID``.

    Returns:
        The cleaned table (20 columns: 19 features + ``churn``).

    Raises:
        ValueError: If required columns are missing, the customer ID is not
            unique, or the target holds values other than yes/no.
    """
    df = clean_features(df)

    id_col = to_snake(config.ID_COL)
    if id_col not in df.columns or config.CLEAN_TARGET not in df.columns:
        raise ValueError(
            f"Training data needs '{config.ID_COL}' and '{config.TARGET}'."
        )

    if not df[id_col].is_unique:
        raise ValueError("customer_id must be unique.")

    unknown = set(df[config.CLEAN_TARGET].unique()) - {"yes", "no"}
    if unknown:
        raise ValueError(f"Unexpected target values: {sorted(unknown)}")

    df[config.CLEAN_TARGET] = (
        df[config.CLEAN_TARGET].map({"no": 0, "yes": 1}).astype(int)
    )
    df = df.drop(columns=id_col)

    logger.info(
        "Data cleaned: %d rows x %d columns, churn rate %.3f.",
        df.shape[0],
        df.shape[1],
        df[config.CLEAN_TARGET].mean(),
    )

    return df


if __name__ == "__main__":
    from src.data.load_data import load_data
    from src.utils.logging_config import setup_logging

    setup_logging()
    cleaned = clean_data(load_data())
