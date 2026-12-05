
"""
Validate input data quality using Great Expectations.
"""

import logging
import great_expectations as gx
import great_expectations.expectations as gxe
import pandas as pd

from src.data.clean import parse_total_charges
from src.utils import config

logger = logging.getLogger(__name__)


def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the dataset against data-quality rules.

    Runs on the RAW table (original Telco column names), before cleaning.
    Checks the required schema, customer ID uniqueness, target values,
    numeric constraints, and missing-value proportions.

    Args:
        df: DataFrame to validate.

    Returns:
        The original DataFrame if all expectations pass.

    Raises:
        ValueError: If the DataFrame is empty, required columns are
            missing, or any data-quality expectation fails.
    """
    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    logger.info(
        "Starting data validation: %d rows x %d columns.",
        df.shape[0],
        df.shape[1],
    )

    # TotalCharges is raw text (blank for new customers). Validate it
    # through the same parser clean.py uses; the returned data is untouched.
    checked = df
    if "TotalCharges" in df.columns:
        checked = df.assign(
            TotalCharges=parse_total_charges(df["TotalCharges"])
        )

    # Create an isolated Great Expectations context.
    context = gx.get_context(mode="ephemeral")

    # Register the DataFrame as a batch.
    datasource = context.data_sources.add_pandas("churn_datasource")
    asset = datasource.add_dataframe_asset("churn_data")

    batch_definition = asset.add_batch_definition_whole_dataframe(
        "churn_batch"
    )
    batch = batch_definition.get_batch(
        batch_parameters={"dataframe": checked}
    )

    # Check the required schema before running column-level checks.
    schema_expectation = gxe.ExpectTableColumnsToMatchSet(
        column_set=list(config.REQUIRED_COLS),
        exact_match=False,
    )
    schema_result = batch.validate(schema_expectation)

    if not schema_result.success:
        missing_columns = sorted(
            set(config.REQUIRED_COLS) - set(df.columns)
        )
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Define data-quality expectations.
    expectations = [
        # Customer IDs must be present and unique.
        gxe.ExpectColumnValuesToNotBeNull(
            column=config.ID_COL
        ),
        gxe.ExpectColumnValuesToBeUnique(
            column=config.ID_COL
        ),

        # Churn labels must be present and valid.
        gxe.ExpectColumnValuesToNotBeNull(
            column=config.TARGET
        ),
        gxe.ExpectColumnValuesToBeInSet(
            column=config.TARGET,
            value_set=["Yes", "No"],
        ),

        # Numeric values must satisfy domain constraints.
        gxe.ExpectColumnValuesToBeBetween(
            column="tenure",
            min_value=0,
        ),
        gxe.ExpectColumnValuesToBeBetween(
            column="MonthlyCharges",
            min_value=0,
        ),
        gxe.ExpectColumnValuesToBeBetween(
            column="TotalCharges",
            min_value=0,
        ),
    ]

    # Allow at most 30% missing values in these columns.
    columns_to_check = (
        config.RAW_NUMERIC_COLS + config.RAW_CATEGORICAL_COLS
    )

    for column in columns_to_check:
        expectations.append(
            gxe.ExpectColumnProportionOfNonNullValuesToBeBetween(
                column=column,
                min_value=0.70,
                max_value=1.0,
            )
        )

    # Group expectations into a suite.
    suite = gx.ExpectationSuite(name="churn_data_quality")

    for expectation in expectations:
        suite.add_expectation(expectation)

    # Execute all expectations.
    results = batch.validate(suite)

    passed = sum(
        result.success for result in results.results
    )
    total = len(results.results)

    if not results.success:
        failures = [
            {
                "expectation": result.expectation_config.type,
                "kwargs": result.expectation_config.kwargs,
                "details": result.result,
            }
            for result in results.results
            if not result.success
        ]

        logger.error(
            "Data validation failed: %d/%d expectations passed. "
            "Failures: %s",
            passed,
            total,
            failures,
        )

        raise ValueError(
            f"Data validation failed: {passed}/{total} "
            "expectations passed. Check the logs for details."
        )

    logger.info(
        "Validation passed: %d/%d expectations.",
        passed,
        total,
    )

    return df


if __name__ == "__main__":
    from src.data.load_data import load_data
    from src.utils.logging_config import setup_logging

    setup_logging()
    df = load_data()
    validate_data(df)
