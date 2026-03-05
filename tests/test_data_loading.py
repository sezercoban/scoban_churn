import pandas as pd

from src.churn.model.train import load_training_data


class TestLoadTrainingData:

    def test_load_returns_dataframe(self, real_dataset_path):
        df = load_training_data(real_dataset_path)
        assert isinstance(df, pd.DataFrame)
        assert df.shape[0] > 7000

    def test_customer_id_dropped(self, real_dataset_path):
        df = load_training_data(real_dataset_path)
        assert "customerID" not in df.columns

    def test_chunked_loading_matches_full(self, real_dataset_path):
        df_small_chunks = load_training_data(real_dataset_path, chunk_size=500)
        df_large_chunks = load_training_data(real_dataset_path, chunk_size=5000)
        assert df_small_chunks.shape == df_large_chunks.shape
