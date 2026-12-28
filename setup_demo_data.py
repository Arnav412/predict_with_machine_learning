"""
Generates a synthetic Gold-layer telecom churn dataset and a trained
RandomForestClassifier artifact so the deployment pipeline can be
demonstrated end-to-end.

Replace `models/random_forest.pkl` and `data/customer_churn_gold.csv`
with your actual Week 4 artifacts if available.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import RobustScaler, StandardScaler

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


def build_synthetic_features(n_samples: int, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)

    senior = rng.integers(0, 2, size=n_samples)
    tenure = rng.integers(1, 73, size=n_samples).astype(float)
    monthly = np.round(rng.uniform(20.0, 115.0, size=n_samples), 2)
    total = np.round(tenure * monthly * rng.uniform(0.95, 1.05, size=n_samples), 2)
    contract = rng.choice([0, 1, 2], size=n_samples, p=[0.55, 0.25, 0.20])
    gender_female = rng.integers(0, 2, size=n_samples)
    gender_male = 1 - gender_female

    df = pd.DataFrame(
        {
            "SeniorCitizen": senior,
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "tenure_years": np.round(tenure / 12.0, 4),
            "spend_per_month": np.round(total / np.maximum(tenure, 1.0), 2),
            "long_contract": (contract >= 1).astype(int),
            "gender_Female": gender_female,
            "gender_Male": gender_male,
            "Contract_Encoded": contract,
        }
    )

    std_scaler = StandardScaler()
    rob_scaler = RobustScaler()

    std_vals = std_scaler.fit_transform(df[["tenure", "MonthlyCharges", "TotalCharges"]])
    rob_vals = rob_scaler.fit_transform(df[["tenure", "MonthlyCharges", "TotalCharges"]])

    df["tenure_standard"] = np.round(std_vals[:, 0], 4)
    df["Monthly_standard"] = np.round(std_vals[:, 1], 4)
    df["Total_standard"] = np.round(std_vals[:, 2], 4)

    df["tenure_robust"] = np.round(rob_vals[:, 0], 4)
    df["Monthly_robust"] = np.round(rob_vals[:, 1], 4)
    df["Total_robust"] = np.round(rob_vals[:, 2], 4)

    df = df[FEATURES]

    # Realistic churn signal: short tenure, month-to-month contract, high monthly charges, senior citizen
    logit = (
        -0.8
        - 0.04 * tenure
        + 0.025 * monthly
        - 0.9 * contract
        + 0.4 * senior
        + rng.normal(0, 0.5, size=n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (prob > 0.5).astype(int)

    return df, y


def main() -> None:
    Path("models").mkdir(exist_ok=True)
    Path("data").mkdir(exist_ok=True)

    # Train Random Forest on 1,000 synthetic training rows
    X_train, y_train = build_synthetic_features(n_samples=1000, seed=42)
    clf = RandomForestClassifier(
        n_estimators=100,
        max_depth=8,
        random_state=42,
        class_weight="balanced",
    )
    clf.fit(X_train, y_train)

    model_path = Path("models/random_forest.pkl")
    joblib.dump(clf, model_path)
    print(f"Saved model to {model_path}")

    # Generate 50 Gold-layer customer rows for batch scoring demo
    X_gold, _ = build_synthetic_features(n_samples=50, seed=99)
    gold_path = Path("data/customer_churn_gold.csv")
    X_gold.to_csv(gold_path, index=False)
    print(f"Saved {len(X_gold)} Gold-layer customer rows to {gold_path}")


if __name__ == "__main__":
    main()
