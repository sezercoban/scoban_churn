import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src.churn.model.train import load_training_data, preprocess_data, build_pipeline


class TestBuildPipeline:
    """Testing the pipeline creation"""

    def test_pipeline_structure(self, preprocessed_df):
        X = preprocessed_df.drop("Churn", axis=1)
        pipeline = build_pipeline(X)
        step_names = [name for name, _ in pipeline.steps]
        assert step_names == ["preprocessor", "classifier"]

    def test_pipeline_fit_predict(self, trained_pipeline, preprocessed_df):
        X = preprocessed_df.drop("Churn", axis=1)
        predictions = trained_pipeline.predict(X)
        assert set(predictions).issubset({0, 1})

    def test_model_accuracy_above_threshold(self, real_dataset_path):
        data = load_training_data(real_dataset_path)
        data = preprocess_data(data)
        X = data.drop("Churn", axis=1)
        y = data["Churn"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        pipeline = build_pipeline(X)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        assert accuracy >= 0.70, f"Accuracy {accuracy:.4f} is below 0.70 threshold"

    def test_pipeline_handles_missing_values(self, trained_pipeline, preprocessed_df):
        X = preprocessed_df.drop("Churn", axis=1)
        row_with_nans = pd.DataFrame(
            {col: [np.nan] for col in X.columns}
        )
        prediction = trained_pipeline.predict(row_with_nans)
        assert len(prediction) == 1
        assert prediction[0] in (0, 1)
