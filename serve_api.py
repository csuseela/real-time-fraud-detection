from fastapi import FastAPI
import joblib
import pandas as pd
import shap

app = FastAPI(title="Real-Time Fraud Scoring API")

model = joblib.load("models/model.pkl")
scalers = joblib.load("models/scalers.pkl")
explainer = shap.TreeExplainer(model)

@app.post("/score")
def score_transaction(payload: dict):
    """
    Expects JSON with keys:
      Time, Amount, V1, V2, ..., V28
    """
    df = pd.DataFrame([payload])

    # apply stored scalers
    df["scaled_amount"] = scalers["amount"].transform(df[["Amount"]])
    df["scaled_time"] = scalers["time"].transform(df[["Time"]])
    df = df.drop(columns=["Amount", "Time"], errors="ignore")

    proba = model.predict_proba(df)[0][1]
    shap_values = explainer.shap_values(df)[0]

    return {
        "fraud_probability": float(proba),
        "shap_values": shap_values.tolist(),
    }
