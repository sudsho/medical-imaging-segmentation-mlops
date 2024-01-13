# MLflow setup

Local tracking server with SQLite backend + S3 artifact backend.

```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export MLFLOW_ARTIFACT_ROOT=s3://med-seg-artifacts/mlflow
bash server.sh
```

Then training scripts log to `MLFLOW_TRACKING_URI=http://localhost:5000`.

For shared / production: run `mlflow server` on an EC2 box with a Postgres backend store and S3 artifact root, fronted by an ALB. See `aws/` for a Terraform stub.
