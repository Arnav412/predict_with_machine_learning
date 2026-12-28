import pandas as pd
from pathlib import Path

LOG_FILE = Path("logs/api_predictions.csv")

if not LOG_FILE.exists():
    print("No prediction log found.")
    raise SystemExit

log = pd.read_csv(LOG_FILE)

print("Total predictions:", len(log))
print(
    "Average latency (ms):",
    round(log["latency_ms"].mean(), 2),
)
print(
    "95th percentile latency (ms):",
    round(log["latency_ms"].quantile(0.95), 2),
)
print(
    "Predicted churn rate:",
    round(log["prediction"].mean(), 4),
)
print(
    "Average churn probability:",
    round(log["churn_probability"].mean(), 4),
)

# Basic alert examples
if log["latency_ms"].mean() > 500:
    print("ALERT: Average API latency is above 500 ms.")

if log["prediction"].mean() > 0.80:
    print("ALERT: Predicted churn rate is unusually high.")
