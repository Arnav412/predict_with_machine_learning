import pandas as pd
import requests
import time
from pathlib import Path

API_URL = "http://127.0.0.1:8000/predict"
INPUT_FILE = "data/customer_churn_gold.csv"
OUTPUT_FILE = "outputs/nightly_churn_scores.csv"
ERROR_FILE = "logs/batch_errors.csv"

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

df = pd.read_csv(INPUT_FILE)

Path("outputs").mkdir(exist_ok=True)
Path("logs").mkdir(exist_ok=True)

results = []
errors = []

for idx, customer in df.iterrows():
    payload = customer[FEATURES].to_dict()

    try:
        response = requests.post(
            API_URL,
            json=payload,
            timeout=10,
        )
        response.raise_for_status()
        result = response.json()

        results.append(
            {
                "row_id": idx,
                "prediction": result["prediction"],
                "label": result["label"],
                "churn_probability": result["churn_probability"],
                "model_version": result["model_version"],
                "latency_ms": result["latency_ms"],
            }
        )

    except Exception as exc:
        errors.append(
            {
                "row_id": idx,
                "error": str(exc),
            }
        )

    time.sleep(0.01)

results_df = pd.DataFrame(results)
errors_df = pd.DataFrame(errors)

results_df.to_csv(
    OUTPUT_FILE,
    index=False,
)

if not errors_df.empty:
    errors_df.to_csv(
        ERROR_FILE,
        index=False,
    )

print("Nightly batch scoring complete.")
print("Customers scored:", len(results_df))
print("Errors:", len(errors_df))

if len(results_df) > 0:
    print(
        "Average churn probability:",
        results_df["churn_probability"].mean(),
    )
    print(
        "Predicted churn rate:",
        results_df["prediction"].mean(),
    )
