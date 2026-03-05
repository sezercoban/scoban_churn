
FROM python:3.10-slim AS builder

WORKDIR /app

# Install necessary packages
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY src .
COPY datasets datasets/

# Set Env variables - should be set by instance in production
ENV DATASET_PATH=/app/datasets/Telco-Customer-Churn.csv
ENV MODEL_OUTPUT_PATH=/app/models

# For testing purposes, training the model on docker build time.
# In production,  model file could be provided in a volume, built with another pipeline.
RUN mkdir -p /app/models && python /app/churn/model/train.py

# Run app
FROM python:3.10-slim

WORKDIR /app

COPY --from=builder /usr/local/lib/python3.10/site-packages /usr/local/lib/python3.10/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Pull the model and API code into runner container
COPY --from=builder /app/models /app/models
COPY --from=builder /app/churn /app/churn
COPY main.py .

# Api env variables
ENV MODEL_OUTPUT_PATH=/app/models

# Default port
EXPOSE 8000

# Run
CMD ["uvicorn", "churn.api.app:app", "--host", "0.0.0.0", "--port", "8000"]