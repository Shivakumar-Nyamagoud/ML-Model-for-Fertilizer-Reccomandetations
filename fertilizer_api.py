from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model + encoder
model = joblib.load("fertilizer_full_model.pkl")
soil_encoder = joblib.load("soil_encoder.pkl")


@app.post("/predict-fertilizer")
def predict_fertilizer(data: dict):

    # -------------------------
    # Encode Soil Type
    # -------------------------
    try:
        soil_encoded = soil_encoder.transform([data["SoilType"]])[0]
    except:
        return {
            "error": "Unknown soil type. Please provide valid soil type."
        }

    # -------------------------
    # Build input dataframe
    # -------------------------
    df = pd.DataFrame([{
        "Temparature": data["Temparature"],
        "Humidity": data["Humidity"],
        "Moisture": data["Moisture"],
        "Nitrogen": data["Nitrogen"],
        "Potassium": data["Potassium"],
        "phosphorus": data["phosphorus"],
        "soil_encoded": soil_encoded
    }])

    # -------------------------
    # Prediction
    # -------------------------
    probs = model.predict_proba(df)[0]
    classes = model.classes_

    # Top 3 predictions
    top_indices = np.argsort(probs)[-3:][::-1]

    top_preds = [
        {
            "fertilizer": classes[i],
            "confidence": round(probs[i] * 100, 2)
        }
        for i in top_indices
    ]

    best_conf = probs[top_indices[0]] * 100

    # -------------------------
    # Confidence message
    # -------------------------
    if best_conf > 60:
        message = "High confidence prediction ✅"
    elif best_conf > 40:
        message = "Moderate confidence ⚠️"
    else:
        message = "Low confidence ❌ - consider soil testing"

    return {
        "best_prediction":  top_preds,
        
    }