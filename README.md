# Telecom Customer Churn Prediction — Deployment Capstone

Production-style deployment of a Random Forest customer churn model featuring:
- **Real-time inference API** (`app.py`) via FastAPI (`/health`, `/predict`, `/docs`)
- **Nightly batch scoring** (`batch_score.py`) reading Gold-layer customer features and scoring via the API
- **Operational & prediction monitoring** (`monitor.py`) summarizing latency, volume, churn rate, and alerts
- **Containerization** (`Dockerfile`) for reproducible deployment on port 8000

## Project Structure

```
.
├── app.py                          # FastAPI real-time inference service
├── batch_score.py                  # Nightly batch scoring workflow
├── monitor.py                      # Operational and prediction monitoring
├── setup_demo_data.py              # Generates synthetic demo model & Gold dataset
├── requirements.txt                # Python dependencies
├── Dockerfile                      # Containerization configuration
├── README.md                       # Run instructions and deployment notes
├── models/
│   └── random_forest.pkl           # Trained Random Forest model artifact (v1)
├── data/
│   └── customer_churn_gold.csv     # Gold-layer scoring dataset (16 features)
├── outputs/
│   └── nightly_churn_scores.csv    # Batch scoring output
└── logs/
    ├── api_predictions.csv         # API prediction & latency log
    └── batch_errors.csv            # Failed batch requests (created if errors occur)
```

> **Note:** If you have your validated Week 4 `random_forest.pkl` and `customer_churn_gold.csv`, replace the files in `models/` and `data/` before running.

## Quick Start (Local)

```bash
# 1. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate          # macOS/Linux
# venv\Scripts\activate           # Windows PowerShell

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Generate demo model and Gold dataset if not already present
python setup_demo_data.py

# 4. Start the FastAPI server
uvicorn app:app --reload
```

Open interactive Swagger UI at http://127.0.0.1:8000/docs or test `/health`:
```bash
curl http://127.0.0.1:8000/health
```

In a second terminal (with `venv` activated):
```bash
# 5. Run nightly batch scoring
python batch_score.py

# 6. Run monitoring summary
python monitor.py
```

## Docker Deployment

```bash
docker build -t churn-prediction-api .
docker run -p 8000:8000 churn-prediction-api
```

## Model Versioning & Maintenance Plan

- **Current Version:** `random-forest-v1`
- **Retraining Cadence:** Review performance monthly; retrain at least quarterly or when recall/F1 drops below baseline.
- **Drift Monitoring:** Track feature distribution shifts (tenure, monthly charges, contract mix) and prediction drift (churn rate, probability distribution).
- **Rollback:** Retain previous validated `models/random_forest*.pkl` artifacts for rapid rollback if a new release degrades.
