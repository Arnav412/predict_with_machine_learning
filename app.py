from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
import time
import logging
from pathlib import Path

MODEL_PATH = Path("models/random_forest.pkl")
LOG_PATH = Path("logs/api_predictions.csv")

FEATURES = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "tenure_years",
    "spend_per_month",
    "long_contract",
    "gender_Female",
    "gender_Male",
    "Contract_Encoded",
    "tenure_standard",
    "tenure_robust",
    "Monthly_standard",
    "Monthly_robust",
    "Total_standard",
    "Total_robust",
]

app = FastAPI(
    title="Customer Churn Prediction API",
    version="1.0.0",
)

model = joblib.load(MODEL_PATH)


class CustomerFeatures(BaseModel):
    SeniorCitizen: int = Field(ge=0, le=1)
    tenure: float = Field(ge=0)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)
    tenure_years: float = Field(ge=0)
    spend_per_month: float = Field(ge=0)
    long_contract: int = Field(ge=0, le=1)
    gender_Female: int = Field(ge=0, le=1)
    gender_Male: int = Field(ge=0, le=1)
    Contract_Encoded: int = Field(ge=0, le=2)
    tenure_standard: float
    tenure_robust: float
    Monthly_standard: float
    Monthly_robust: float
    Total_standard: float
    Total_robust: float


def log_prediction(customer, prediction, probability, latency_ms):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame(
        [
            {
                "timestamp": pd.Timestamp.utcnow().isoformat(),
                "prediction": int(prediction),
                "churn_probability": float(probability),
                "latency_ms": float(latency_ms),
            }
        ]
    )
    row.to_csv(
        LOG_PATH,
        mode="a",
        header=not LOG_PATH.exists(),
        index=False,
    )


@app.get("/")
def dashboard():
    return FileResponse("static/index.html")


@app.get("/api/monitoring")
def get_monitoring():
    if not LOG_PATH.exists():
        return {"total_predictions": 0}
    log = pd.read_csv(LOG_PATH)
    if log.empty:
        return {"total_predictions": 0}
    return {
        "total_predictions": int(len(log)),
        "avg_latency_ms": round(float(log["latency_ms"].mean()), 2),
        "p95_latency_ms": round(float(log["latency_ms"].quantile(0.95)), 2),
        "predicted_churn_rate": round(float(log["prediction"].mean()), 4),
        "avg_churn_probability": round(float(log["churn_probability"].mean()), 4),
    }


@app.get("/api/batch-results")
def get_batch_results():
    batch_path = Path("outputs/nightly_churn_scores.csv")
    if not batch_path.exists():
        return {"rows": []}
    df = pd.read_csv(batch_path).head(25)
    return {"rows": df.to_dict(orient="records")}


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_version": "random-forest-v1",
    }


@app.post("/predict")
def predict(customer: CustomerFeatures):
    start = time.perf_counter()

    try:
        row = pd.DataFrame([customer.model_dump()])[FEATURES]

        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0][1])

        latency_ms = (time.perf_counter() - start) * 1000

        log_prediction(
            customer,
            prediction,
            probability,
            latency_ms,
        )

        return {
            "prediction": prediction,
            "label": "Churn" if prediction == 1 else "No Churn",
            "churn_probability": round(probability, 4),
            "model_version": "random-forest-v1",
            "latency_ms": round(latency_ms, 2),
        }

    except Exception as exc:
        logging.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )
