import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

# Load the trained model once, when the server starts
bundle = joblib.load("model.joblib")
model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]

app = FastAPI(title="Fraud Detection API")


class Transaction(BaseModel):
    """One card transaction: Time, V1..V28 and Amount (same columns as the dataset)."""

    Time: float
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float


@app.get("/")
def health():
    """Simple check that the server is running."""
    return {"status": "ok", "threshold": threshold}


@app.post("/predict")
def predict(tx: Transaction):
    """Return the fraud probability and whether it crosses the chosen threshold."""
    row = pd.DataFrame([tx.model_dump()])[features]
    score = float(model.predict_proba(row)[0, 1])
    return {"fraud": score >= threshold, "score": round(score, 4), "threshold": threshold}
