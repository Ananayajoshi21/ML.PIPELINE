from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Cancer Detection API", version="1.0")

model = joblib.load("app/model.pkl")

class PredictRequest(BaseModel):
    features: list[float]

@app.get("/")
def root():
    return {"message": "ML Model is live!", "status": "healthy"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(request: PredictRequest):
    data = np.array(request.features).reshape(1, -1)
    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0].max()
    
    return {
        "prediction": int(prediction),
        "label": "Malignant" if prediction == 0 else "Benign",
        "confidence": round(float(probability), 4)
    }