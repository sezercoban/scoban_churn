import numpy as np
import joblib
from sklearn.pipeline import Pipeline


class TestModelSerialization:

    def test_save_and_load_model(self, trained_pipeline, preprocessed_df, tmp_path):
        X = preprocessed_df.drop("Churn", axis=1)

        model_file = tmp_path / "model_v1.pkl"
        joblib.dump(trained_pipeline, model_file)
        loaded_pipeline = joblib.load(model_file)

        original_preds = trained_pipeline.predict(X)
        loaded_preds = loaded_pipeline.predict(X)
        np.testing.assert_array_equal(original_preds, loaded_preds)

    def test_loaded_model_type(self, trained_pipeline, tmp_path):
        model_file = tmp_path / "model_v1.pkl"
        joblib.dump(trained_pipeline, model_file)
        loaded = joblib.load(model_file)
        assert isinstance(loaded, Pipeline)
