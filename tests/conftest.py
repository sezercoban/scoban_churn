import numpy as np
import pandas as pd
import pytest
import joblib
from pathlib import Path

from src.churn.model.train import preprocess_data, build_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "datasets" / "Telco-Customer-Churn.csv"


@pytest.fixture(scope="session")
def real_dataset_path():
    return str(DATASET_PATH)


@pytest.fixture(scope="session")
def sample_df():
    """Small synthetic DataFrame mimicking the Telco churn dataset schema."""
    np.random.seed(42)
    n = 30
    return pd.DataFrame({
        "gender": np.random.choice(["Male", "Female"], n),
        "SeniorCitizen": np.random.choice([0, 1], n),
        "Partner": np.random.choice(["Yes", "No"], n),
        "Dependents": np.random.choice(["Yes", "No"], n),
        "tenure": np.random.randint(1, 72, n),
        "PhoneService": np.random.choice(["Yes", "No"], n),
        "MultipleLines": np.random.choice(["Yes", "No", "No phone service"], n),
        "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": np.random.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": np.random.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": np.random.choice(["Yes", "No", "No internet service"], n),
        "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": np.random.choice(["Yes", "No"], n),
        "PaymentMethod": np.random.choice([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"
        ], n),
        "MonthlyCharges": np.round(np.random.uniform(18.0, 120.0, n), 2),
        "TotalCharges": np.round(np.random.uniform(18.0, 8700.0, n), 2),
        "Churn": np.random.choice(["Yes", "No"], n),
    })


@pytest.fixture(scope="session")
def preprocessed_df(sample_df):
    """Sample DataFrame after preprocessing."""
    return preprocess_data(sample_df.copy())


@pytest.fixture(scope="session")
def trained_pipeline(preprocessed_df):
    """Pipeline trained on the synthetic sample data."""
    X = preprocessed_df.drop("Churn", axis=1)
    y = preprocessed_df["Churn"]
    pipeline = build_pipeline(X)
    pipeline.fit(X, y)
    return pipeline


@pytest.fixture()
def trained_model_path(trained_pipeline, tmp_path):
    """Save trained pipeline to a temp directory and return the file path."""
    model_file = tmp_path / "model_v1.pkl"
    joblib.dump(trained_pipeline, model_file)
    return tmp_path
