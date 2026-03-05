import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os
from pathlib import Path
import logging

PROJECT_ROOT = Path(__file__).resolve().parents[3]

logger = logging.getLogger("zendesk_churn_trainer")
logging.basicConfig(level=logging.INFO)


def load_training_data(file_path: str, chunk_size: int = 2000):
    """
    Load the CVS data into memory - to make memory usage sensible, reading the data with chunks.
    This might make process slower, but as this training is async process, limiting memory is more important.
    :param file_path: path of CVS file
    :param chunk_size: size of the chunks to read per each iteraton
    :return: dataframe with all columns read.
    """

    processed_chunks = []

    logger.info("Processing with chunksize: %s.", chunk_size)

    for chunk in pd.read_csv(file_path, chunksize=chunk_size):
        if 'TotalCharges' in chunk.columns:
            #  errors=coerce converts invalid data to NaNs.
            chunk['TotalCharges'] = pd.to_numeric(chunk['TotalCharges'], errors='coerce')

        # customerId is useless for training, early dropping not to fill memory unnecessarily.
        if 'customerID' in chunk.columns:
            chunk = chunk.drop('customerID', axis=1)

        processed_chunks.append(chunk)

    full_df = pd.concat(processed_chunks, axis=0)

    logger.info("Total processed rows/columns: %s.", full_df.shape)
    return full_df


def preprocess_data(df):
    """Prepare the data for training"""

    # TotalCharges field is empty for some rows, filling with NaNs to have entire data.
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())

    # Transform target field to 1/0
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    return df


def build_pipeline(X):
    """Build a pipeline containing transformers"""

    # Distinguish Numerical and categorical features to apply different transformers.
    numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object']).columns.tolist()

    # Applying 2 transformers: fill in missing fields if any with median, and scale.
    # Scaling is important that big numbers can dominate results.
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Applying 2 transformers: fill in missing fields with missing, convert numerical matrices.
    # Update: Contract field seems to have an order () so could be good to apply LabelEncoder
    # it might perform better results.
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine transformers into one
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Using RandomForest, as researched a bit and suitable for this kind/size of data.
    # For production, better to test different classifiers and compare.
    model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)

    # Creating pipeline to include transformers and apply when predict api call requested.
    full_pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', model)
    ])

    return full_pipeline


if __name__ == "__main__":
    dataset_path = os.getenv("DATASET_PATH")
    model_output_path = os.getenv("MODEL_OUTPUT_PATH")

    if not os.path.isabs(dataset_path):
        dataset_path = str(PROJECT_ROOT / dataset_path)
    if not os.path.isabs(model_output_path):
        model_output_path = str(PROJECT_ROOT / model_output_path)

    data = load_training_data(dataset_path)
    data = preprocess_data(data)

    # X: Training data
    # Y: Target data
    X = data.drop('Churn', axis=1)
    y = data['Churn']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    pipeline = build_pipeline(X)
    logger.info("Traininng..")
    pipeline.fit(X_train, y_train)

    # Evaluate and print evaluation result
    y_pred = pipeline.predict(X_test)
    logger.info("\n --- MODEL PERFORMANCE ---")
    logger.info(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    logger.info("\nClassification Report:")
    logger.info(classification_report(y_test, y_pred))

    # Put pipeline to allow transformers to be used in api
    joblib.dump(pipeline, model_output_path + '/model_v1.pkl')
    logger.info("\n Model saved as 'model_v1.pkl'")
