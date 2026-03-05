import os
import joblib
import pytest
import pytest_asyncio
import httpx
from httpx import ASGITransport

from src.churn.api.app import app, _state


@pytest_asyncio.fixture()
async def client(trained_pipeline, tmp_path):
    """Provide an async httpx client with a trained model loaded into the app."""
    model_file = tmp_path / "model_v1.pkl"
    joblib.dump(trained_pipeline, model_file)
    os.environ["MODEL_OUTPUT_PATH"] = str(tmp_path)

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testbase") as ac:
        _state["model"] = joblib.load(model_file)
        yield ac
        _state["model"] = None


@pytest.mark.asyncio
class TestAPI:
    async def test_predict_full_data(self, client):
        payload = {
            "gender": "Female",
            "SeniorCitizen": 0,
            "Partner": "Yes",
            "Dependents": "No",
            "tenure": 12,
            "PhoneService": "Yes",
            "MultipleLines": "No",
            "InternetService": "DSL",
            "OnlineSecurity": "Yes",
            "OnlineBackup": "No",
            "DeviceProtection": "No",
            "TechSupport": "No",
            "StreamingTV": "No",
            "StreamingMovies": "No",
            "Contract": "Month-to-month",
            "PaperlessBilling": "Yes",
            "PaymentMethod": "Electronic check",
            "MonthlyCharges": 29.85,
            "TotalCharges": 358.2,
        }
        response = await client.post("/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["prediction"] in ("Yes", "No")
        assert 0.0 <= body["probability"] <= 1.0
        assert len(body["received_fields"]) == 19

    async def test_predict_partial_data(self, client):
        payload = {"tenure": 24, "MonthlyCharges": 65.5}
        response = await client.post("/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["prediction"] in ("Yes", "No")
        assert set(body["received_fields"]) == {"tenure", "MonthlyCharges"}
