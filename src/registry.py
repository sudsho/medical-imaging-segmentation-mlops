"""MLflow model registry helpers (register / promote / fetch)."""
from __future__ import annotations


def register_model(run_id: str, model_path: str, name: str = "lung_seg_3d"):
    import mlflow
    from mlflow import MlflowClient
    src = f"runs:/{run_id}/{model_path}"
    return mlflow.register_model(src, name)


def promote_to_production(name: str, version: int):
    from mlflow import MlflowClient
    client = MlflowClient()
    client.transition_model_version_stage(
        name=name, version=version, stage="Production",
        archive_existing_versions=True,
    )


def latest_production(name: str):
    from mlflow import MlflowClient
    client = MlflowClient()
    versions = client.get_latest_versions(name, stages=["Production"])
    return versions[0] if versions else None
