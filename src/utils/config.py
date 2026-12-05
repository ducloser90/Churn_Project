"""
Defines project paths, dataset schema (raw and cleaned), train/validation
settings, model evaluation thresholds, and default Random Forest settings.

The settings mirror the notebooks in ``notebooks/`` (01-11), which are the
reference for every modelling decision in this project.
"""

from pathlib import Path
from typing import Final


# Project paths
# ---------------------------------------------------------------------
ROOT: Final[Path] = Path(__file__).resolve().parent.parent.parent
DATA_PATH: Final[Path] = ROOT / "data" / "raw_data" / "telco_churn.csv"
ARTIFACTS_DIR: Final[Path] = ROOT / "artifacts"
MODEL_PATH: Final[Path] = ARTIFACTS_DIR / "churn_model.joblib"
METRICS_PATH: Final[Path] = ARTIFACTS_DIR / "metrics.json"
EXPERIMENT_LOG: Final[Path] = ARTIFACTS_DIR / "experiments.jsonl"
LOG_FILE: Final[Path] = ARTIFACTS_DIR / "pipeline.log"

MLFLOW_TRACKING_URI: Final[str] = (
    f"sqlite:///{(ARTIFACTS_DIR / 'mlflow.db').as_posix()}"
)
EXPERIMENT_NAME: Final[str] = "churn-random-forest"


# Raw dataset schema (the original Telco CSV and the public API contract)
# ---------------------------------------------------------------------
# Raw names are only used to validate the CSV and to talk to the outside
# world (API / app). Everything inside the pipeline uses the cleaned
# snake_case names below (see src/data/clean.py).

ID_COL: Final[str] = "customerID"
TARGET: Final[str] = "Churn"

RAW_NUMERIC_COLS: Final[list[str]] = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

RAW_CATEGORICAL_COLS: Final[list[str]] = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

RAW_FEATURE_COLS: Final[list[str]] = [
    *RAW_NUMERIC_COLS,
    *RAW_CATEGORICAL_COLS,
]

REQUIRED_COLS: Final[list[str]] = [
    ID_COL,
    TARGET,
    *RAW_FEATURE_COLS,
]


# Cleaned dataset schema (what the models see; same as data_cleaned.csv)
# ---------------------------------------------------------------------

CLEAN_TARGET: Final[str] = "churn"

NUMERIC_COLS: Final[list[str]] = [
    "tenure",
    "monthly_charges",
    "total_charges",
]

CATEGORICAL_COLS: Final[list[str]] = [
    "gender",
    "senior_citizen",
    "partner",
    "dependents",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "contract",
    "paperless_billing",
    "payment_method",
]

FEATURE_COLS: Final[list[str]] = [*NUMERIC_COLS, *CATEGORICAL_COLS]

# Add-on columns whose "no_internet_service" level is folded into "no",
# and the phone column whose "no_phone_service" level is folded into "no"
# (notebook 01, section 3).
INTERNET_ADDON_COLS: Final[list[str]] = [
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
]


# Data splitting and reproducibility
# ---------------------------------------------------------------------

RANDOM_STATE: Final[int] = 42

TEST_SIZE: Final[float] = 0.20
VAL_SIZE: Final[float] = 0.20


# Hyperparameter tuning and classification
# ---------------------------------------------------------------------

N_TUNING_TRIALS: Final[int] = 60

THRESHOLD: Final[float] = 0.5
THRESHOLD_BETA: Final[float] = 2.0

# Decision thresholds are searched on this grid (notebook 09).
THRESHOLD_GRID_MIN: Final[float] = 0.10
THRESHOLD_GRID_MAX: Final[float] = 0.90
THRESHOLD_GRID_STEP: Final[float] = 0.01


# Risk bands (notebook 11)
# ---------------------------------------------------------------------
# The model is trained with class weights, so its score is NOT a
# calibrated probability. Bands are reported together with the churn rate
# actually observed in each band on the test set.

RISK_BAND_EDGES: Final[list[float]] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
RISK_MEDIUM_ABOVE: Final[float] = 0.4   # score > 0.4 -> "medium"
RISK_HIGH_ABOVE: Final[float] = 0.6     # score > 0.6 -> "high"

# Size of the background sample stored with the model to explain single
# customers (see src/models/explain.py).
EXPLAIN_BACKGROUND_SIZE: Final[int] = 100


# Default (untuned) Random Forest settings: the "balanced" baseline of
# notebook 07. Tuned parameters (notebook 08) are merged on top of these.
# ---------------------------------------------------------------------

BASE_PARAMS: Final[dict[str, int | float | str]] = {
    "n_estimators": 300,
    "max_depth": 8,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}
