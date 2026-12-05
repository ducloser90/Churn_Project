
"""
Load the raw dataset exactly as stored on disk (no conversion).

Type fixes (e.g. TotalCharges text -> number) live in src/data/clean.py.
"""

import logging
from pathlib import Path
import pandas as pd
from src.utils import config
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def load_data(path: Path = config.DATA_PATH) -> pd.DataFrame:
    """Load the raw dataset from a CSV file, without modifying values.

    ``TotalCharges`` is left as text (it contains blanks for new
    customers). Validation and cleaning handle it downstream.

    Args:
        path: Path to the input CSV file.

    Returns:
        A DataFrame containing the loaded dataset.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        pd.errors.EmptyDataError: If the CSV file is empty.
        pd.errors.ParserError: If pandas cannot parse the CSV file.
    """
    logger.info("Loading dataset from %s", path)

    df = pd.read_csv(path)

    logger.info(
        "Dataset loaded successfully: %d rows x %d columns",
        df.shape[0],
        df.shape[1],
    )

    return df


if __name__ == "__main__":
    setup_logging()
    df = load_data()
