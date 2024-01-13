#!/usr/bin/env bash
# Start a local mlflow tracking server with S3 artifact backend.
set -euo pipefail

: "${MLFLOW_HOST:=0.0.0.0}"
: "${MLFLOW_PORT:=5000}"
: "${MLFLOW_BACKEND_STORE_URI:=sqlite:///./mlflow.db}"
: "${MLFLOW_ARTIFACT_ROOT:=s3://med-seg-artifacts/mlflow}"

exec mlflow server \
  --host "$MLFLOW_HOST" \
  --port "$MLFLOW_PORT" \
  --backend-store-uri "$MLFLOW_BACKEND_STORE_URI" \
  --default-artifact-root "$MLFLOW_ARTIFACT_ROOT"
