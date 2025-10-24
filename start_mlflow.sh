#!/bin/bash

echo "Starting MLflow server..."

# Create directories
mkdir -p mlflow-artifacts
mkdir -p mlflow-data

# Start MLflow server
mlflow server \
    --backend-store-uri sqlite:///mlflow-data/mlflow.db \
    --default-artifact-root ./mlflow-artifacts \
    --host 0.0.0.0 \
    --port 5050 \
    --serve-artifacts

echo "MLflow server started at http://localhost:5050"