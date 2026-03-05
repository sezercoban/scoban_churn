import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import os
from pathlib import Path
from contextlib import asynccontextmanager
import logging

PROJECT_ROOT = Path(__file__).resolve().parents[3]

logger = logging.getLogger("zendesk_churn_api")
logging.basicConfig(level=logging.INFO)
_state: dict = {
    "model": None
}


# Field definitions can get by predict endpoint
# All are optional to allow prediction with limited set of fields, will decrease prediction accuracy.
class FlexibleCustomerData(BaseModel):
    gender: Optional[str] = None
    SeniorCitizen: Optional[int] = None
    Partner: Optional[str] = None
    Dependents: Optional[str] = None
    tenure: Optional[int] = None
    PhoneService: Optional[str] = None
    MultipleLines: Optional[str] = None
    InternetService: Optional[str] = None
    OnlineSecurity: Optional[str] = None
    OnlineBackup: Optional[str] = None
    DeviceProtection: Optional[str] = None
    TechSupport: Optional[str] = None
    StreamingTV: Optional[str] = None
    StreamingMovies: Optional[str] = None
    Contract: Optional[str] = None
    PaperlessBilling: Optional[str] = None
    PaymentMethod: Optional[str] = None
    MonthlyCharges: Optional[float] = None
    TotalCharges: Optional[float] = None


# Expected columns from the request
# Betterment: Instead of hard coding, this can be created while training into a file, and read here.
EXPECTED_COLUMNS = [
    'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
    'MonthlyCharges', 'TotalCharges'
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Read the model in lifespan as singleton, keep it in memory.
    Free up memory for graceful shutdown
    """
    model_output_path = os.getenv("MODEL_OUTPUT_PATH")
    if not os.path.isabs(model_output_path):
        model_output_path = str(PROJECT_ROOT / model_output_path)
    _state["model"] = joblib.load(model_output_path + "/model_v1.pkl")

    yield
    # Shutdown
    del _state["model"]


app = FastAPI(
    title="Zendesk Churn Prediction API",
    description="Software engineer offline task demo",
    version="1.2.3",
    lifespan=lifespan,
)


@app.post("/predict")
def predict(data: FlexibleCustomerData):
    try:
        user_input = data.model_dump()

        # Fill the missing fields with NaN, it's already known by trained data.
        full_data_dict = {col: user_input.get(col) for col in EXPECTED_COLUMNS}

        input_df = pd.DataFrame([full_data_dict])

        # Empty fields are handled in trainer with pipeline imputers
        prediction = _state["model"].predict(input_df)[0]
        probability = _state["model"].predict_proba(input_df)[0][1]

        return {
            "prediction": "Yes" if prediction == 1 else "No",
            "probability": round(float(probability), 4),
            # print received fields to user, significantly effects accuracy
            "received_fields": [k for k, v in user_input.items() if v is not None]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction Error: {str(e)}")


@app.get("/")
def home():
    """To be used in docker healthcheck or kubernetes healthcheck endpoitn"""
    return {"message": "Healthy"}
