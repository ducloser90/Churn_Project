import joblib
import pandas as pd
import src.utils.config as config
from src.data.clean import clean_features


def load_artifact(path=config.MODEL_PATH) -> dict:
    """Load the saved model artifact from disk."""
    return joblib.load(path)


def risk_level(score: float) -> str:
    """Translate a model score into a low / medium / high risk level.

    Uses the bands of notebook 11. The score is not a calibrated
    probability (the model is trained with class weights), so the levels
    follow the churn rate observed in each band, not the raw number.
    """
    if score > config.RISK_HIGH_ABOVE:
        return "high"
    if score > config.RISK_MEDIUM_ABOVE:
        return "medium"
    return "low"


def risk_band(score: float, bands: list[dict]) -> dict | None:
    """Return the risk band (with its observed churn rate) holding a score."""
    for i, band in enumerate(bands):
        inside = band["lower"] < score <= band["upper"]
        if inside or (i == 0 and score == band["lower"]):
            return band
    return None


def predict(
    df: pd.DataFrame,
    artifact: dict | None = None,
) -> pd.DataFrame:
    """Generate scores and binary predictions for customers.

    The raw customer table (original Telco column names and values) is
    cleaned with the same function used for training before scoring.

    Args:
        df: Customer data containing the required raw feature columns.
        artifact: Previously loaded model artifact. If omitted, load it
            from the default model path.

    Returns:
        A DataFrame containing customer IDs when available,
        scores, and binary predictions.
    """
    art = artifact or load_artifact()

    X = clean_features(df)[config.FEATURE_COLS]
    proba = art["pipeline"].predict_proba(X)[:, 1]

    out = (
        df[[config.ID_COL]].copy()
        if config.ID_COL in df
        else pd.DataFrame(index=df.index)
    )

    out["churn_probability"] = proba.round(4)
    out["churn_prediction"] = (
        proba >= art["threshold"]
    ).astype(int)

    return out
