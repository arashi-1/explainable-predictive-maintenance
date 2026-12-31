import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.api.schemas import MachineInput, PredictionResponse
from src.api.predictor import predict_machine, MODEL_PATH


app = FastAPI(
    title="Explainable Predictive Maintenance API",
    description=(
        "Predict machine failure risk using XGBoost "
        "and explain predictions using SHAP."
    ),
    version="1.0.0",
)


# Allow the React development server to call this API.

# Allow local development and configured production frontend origins.
frontend_origins = os.getenv("FRONTEND_ORIGINS", "")

allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

allowed_origins.extend(
    origin.strip().rstrip("/")
    for origin in frontend_origins.split(",")
    if origin.strip()
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.get("/")
def home():
    return {
        "message": "Predictive Maintenance API is running",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": MODEL_PATH.exists(),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(machine: MachineInput):
    try:
        return predict_machine(machine)
    except Exception as exc:
        # Keep implementation details out of API responses.
        print(f"Prediction error: {exc}")
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check the backend terminal.",
        ) from exc
