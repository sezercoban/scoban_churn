# Preface

Tried to make project with provided sources, and tried to put comments in the code for defining why's.
Project will work on IDE (e.g pycharm) or within docker container. Strictly made this task timeboxed to a few hours.

## Training model

The dataset provided in task details(telco-customer-churn.csv) is used. The early first and important thing is
to understand the data. As I checked the data, saw that some fields might be empty, and handled accordingly.

For Such a small dataset, it would be fair to put all csv data into memory while loading, but still made it with chunks
as an optimization.

Used RandomForestClassifier, Researched a bit about alternatives, RandomForest seems best fit for this task. I'd want to
make some testing with other Classifiers and compare, it'd take time and I wanted to timebox this task.

Training should be in another pipeline and should be isolated from api, only connection should be model path with 
a semantic versioning. I wanted to put training into dockerbuild for demonstration purposes as every build
will create a new model. 


## Api

I've chosen async fast api for demo and run it with uvicorn. ML processes are CPU intensive tasks, so with high traffic,
uvicorn might create bottleneck because predict() method will block the worker, Gunicorn with multi worker infra
would be a good optimisation. In prod, would be good
to apply load balancer and horizontal scaling. 

Model will be stored in memory for this demo. For huge models, it's not feasible, will consume a lot of memory and cost
in larger scales. Should find a better solution to make it centralized(maybe redisAI) and/or optimize model
with quantization and compression.


# Project Details

## Project Structure

```
├── main.py                        # API entry point (uvicorn)
├── requirements.txt               # Pinned dependencies
├── local.env                      # Local environment variables
├── Dockerfile                     # Multi-stage build (train + serve)
├── datasets/
│   └── Telco-Customer-Churn.csv   # Training dataset
├── src/churn/
│   ├── model/
│   │   └── train.py               # Training pipeline
│   └── api/
│       └── app.py                 # FastAPI application
└── tests/                         # Pytest test suite
```

## Prerequisites

- Python 3.10+
- pip

## Setup

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## Training the Model

The training script reads two environment variables:

| Variable | Description | Default (in `local.env`) |
|---|---|---|
| `DATASET_PATH` | Path to the CSV dataset | `datasets/Telco-Customer-Churn.csv` |
| `MODEL_OUTPUT_PATH` | Directory where the trained model is saved | `models` |

### Run training locally

Make sure the output directory exists, set the environment variables, and run the script:

```bash
mkdir models
```

**Windows (PowerShell):**

```powershell
$env:DATASET_PATH="datasets/Telco-Customer-Churn.csv"
$env:MODEL_OUTPUT_PATH="models"
python -m src.churn.model.train
```

**macOS/Linux:**

```bash
export DATASET_PATH=datasets/Telco-Customer-Churn.csv
export MODEL_OUTPUT_PATH=models
python -m src.churn.model.train
```

The script will:
1. Load the CSV in chunks to limit memory usage
2. Preprocess the data (handle missing values, encode the target)
3. Split into 80/20 train/test sets
4. Fit a RandomForest pipeline (imputation + scaling + one-hot encoding + classifier)
5. Print accuracy and a classification report
6. Save the pipeline as `models/model_v1.pkl`

## Running the API

The API loads the trained model at startup and serves predictions. It requires `MODEL_OUTPUT_PATH` to point to the directory containing `model_v1.pkl`.

### Option 1: Run locally

```powershell
$env:MODEL_OUTPUT_PATH="models"
python main.py
```

```bash
export MODEL_OUTPUT_PATH=models
python main.py
```

The API starts at **http://localhost:8000**. Interactive docs are available at http://localhost:8000/docs.

### Option 2: Docker

The Dockerfile uses a multi-stage build: the first stage trains the model, the second stage copies only the model and API code into a slim runtime image.

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## API Endpoints

### Health Check

```
GET /
```

```bash
curl http://localhost:8000/
```

Response:

```json
{"message": "Healthy"}
```

### Predict Churn

```
POST /predict
```

All fields are optional. Providing more fields improves prediction accuracy.

#### Full request (all 19 features)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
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
    "TotalCharges": 358.20
  }'
```

Response:

```json
{
  "prediction": "No",
  "probability": 0.3241,
  "received_fields": [
    "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
    "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
    "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
    "MonthlyCharges", "TotalCharges"
  ]
}
```

#### Partial request (subset of features)

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure": 3,
    "MonthlyCharges": 95.50,
    "Contract": "Month-to-month"
  }'
```

Response:

```json
{
  "prediction": "Yes",
  "probability": 0.6812,
  "received_fields": ["tenure", "MonthlyCharges", "Contract"]
}
```

#### PowerShell (Invoke-RestMethod)

```powershell
$body = @{
    gender = "Male"
    tenure = 48
    MonthlyCharges = 75.0
    TotalCharges = 3600.0
    Contract = "Two year"
    InternetService = "Fiber optic"
} | ConvertTo-Json

Invoke-RestMethod -Uri http://localhost:8000/predict -Method Post -Body $body -ContentType "application/json"
```

## Running Tests

```bash
python -m pytest tests/ -v
```

The test suite covers data loading, preprocessing, pipeline training and evaluation, model serialization, and the API endpoints.
