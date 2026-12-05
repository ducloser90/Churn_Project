
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.api.predict import load_artifact, predict, risk_level


YesNo = Literal["Yes", "No"]
YesNoNoInternet = Literal["Yes", "No", "No internet service"]


# ----------------------------- Schemas -----------------------------

class Customer(BaseModel):
    """Represent one customer record, excluding the churn target."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "customerID": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        },
    )

    customerID: str | None = Field(
        None,
        description="Optional identifier echoed back in the response",
    )
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: Annotated[
        int,
        Field(ge=0, le=120, description="Months with the company"),
    ]
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: YesNoNoInternet
    OnlineBackup: YesNoNoInternet
    DeviceProtection: YesNoNoInternet
    TechSupport: YesNoNoInternet
    StreamingTV: YesNoNoInternet
    StreamingMovies: YesNoNoInternet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    MonthlyCharges: Annotated[float, Field(ge=0)]
    TotalCharges: Annotated[float, Field(ge=0)] | None = Field(
        None,
        description="May be null for brand-new customers (tenure = 0)",
    )


class Prediction(BaseModel):
    """Represent the churn prediction for one customer."""

    customer_id: str | None
    churn_probability: float = Field(
        ge=0,
        le=1,
        description=(
            "Model risk score. The model is trained with class weights, "
            "so this is NOT a calibrated probability: use risk_level for "
            "interpretation."
        ),
    )
    churn_prediction: bool
    risk_level: Literal["low", "medium", "high"]
    threshold: float


class BatchRequest(BaseModel):
    """Represent a batch of customer records to score."""

    customers: Annotated[
        list[Customer],
        Field(min_length=1, max_length=1000),
    ]


class BatchResponse(BaseModel):
    """Represent the results of a batch prediction request."""

    count: int
    predicted_churners: int
    predictions: list[Prediction]


class ModelInfo(BaseModel):
    """Expose basic information about the loaded model."""

    threshold: float
    n_features_in: int
    params: dict[str, Any]


# ----------------------------- App -----------------------------

state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model artifact at startup and clear state at shutdown."""
    try:
        state["artifact"] = load_artifact()
    except FileNotFoundError:
        state["artifact"] = None

    yield

    state.clear()


app = FastAPI(
    title="Customer Churn API",
    version="1.1.0",
    lifespan=lifespan,
)


def _artifact() -> dict[str, Any]:
    """Return the loaded model artifact or raise an HTTP 503 error."""
    if state.get("artifact") is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded!",
        )

    return state["artifact"]


def _score(customers: list[Customer]) -> list[Prediction]:
    """Generate predictions for a list of validated customers."""
    art = _artifact()
    thr = art["threshold"]

    df = pd.DataFrame([customer.model_dump() for customer in customers])
    out = predict(df, art)

    return [
        Prediction(
            customer_id=(
                None
                if pd.isna(record.get("customerID"))
                else str(record.get("customerID"))
            ),
            churn_probability=float(record["churn_probability"]),
            churn_prediction=bool(record["churn_prediction"]),
            risk_level=risk_level(float(record["churn_probability"])),
            threshold=round(thr, 4),
        )
        for record in out.to_dict("records")
    ]


@app.get("/health")
def health() -> dict[str, str]:
    """Report API health and model-loading status."""
    return {
        "status": (
            "ok" if state.get("artifact") else "model_not_loaded"
        )
    }


@app.get("/model-info", response_model=ModelInfo)
def model_info() -> ModelInfo:
    """Return the loaded model's threshold, feature count, and parameters."""
    art = _artifact()

    return ModelInfo(
        threshold=round(art["threshold"], 4),
        n_features_in=int(
            art["pipeline"].named_steps["model"].n_features_in_
        ),
        params={
            key: (
                value
                if isinstance(value, (int, float, str, bool))
                else str(value)
            )
            for key, value in art["params"].items()
        },
    )


@app.post("/predict", response_model=Prediction)
def predict_one(customer: Customer) -> Prediction:
    """Predict churn for one customer."""
    return _score([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest) -> BatchResponse:
    """Predict churn for a batch of customers."""
    predictions = _score(req.customers)

    return BatchResponse(
        count=len(predictions),
        predicted_churners=sum(
            prediction.churn_prediction
            for prediction in predictions
        ),
        predictions=predictions,
    )
