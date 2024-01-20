# medical-imaging-segmentation-mlops

3D lung segmentation on chest CT volumes using nnU-Net + MONAI, tracked with MLflow, served by NVIDIA Triton, deployed on AWS.

> Not for clinical use. Research / portfolio code only.

## Problem

Given a 3D chest CT volume (NIfTI / DICOM), produce a per-voxel mask separating lung tissue (left + right) from background. Useful as a preprocessing step for downstream tasks (nodule detection, COPD quantification, radiotherapy planning).

## Stack

- PyTorch 2.1, MONAI 1.3, nnUNetv2
- MLflow 2.10 for experiment tracking (S3 artifact backend)
- Triton 24.x for inference serving (TorchScript / ONNX)
- FastAPI gateway in front of Triton for auth / pre-post processing
- Streamlit demo app for slice viewing
- Docker + docker-compose for local; Terraform for AWS (S3 + SageMaker / EC2)

## Dataset

LIDC-IDRI lung CT subset (or any NIfTI 3D dataset with lung masks).
Tested on a 60-volume slice from the LIDC-IDRI public archive after conversion to NIfTI.

## Layout

```
.
├── src/                  data, train, eval, predict, export
├── triton/               model_repository for Triton server
├── aws/                  Terraform IaC
├── mlflow/               local mlflow server config
├── configs/              YAML configs (default, nnunet, monai)
├── tests/                pytest unit + API tests
├── notebooks/            EDA
├── streamlit_app.py      web demo
├── Dockerfile
├── docker-compose.yml
└── ci/test.yml.example   CI workflow stub
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.preprocess --in data/raw --out data/processed
python -m src.train --config configs/default.yaml
python -m src.eval --checkpoint checkpoints/best.pt
python -m src.predict --in data/example.nii.gz --out out.nii.gz
```

## Architecture

```
client (streamlit / curl)
    |
    v
FastAPI gateway (auth, validation, NIfTI parsing)
    |
    v
NVIDIA Triton inference server
    |- preprocess (python backend, HU clip + scale)
    |- lung_seg_ts (TorchScript, GPU)
    |- postprocess (python backend, argmax)
    `- ensemble glue (lung_seg_ensemble)

Training:
    src/train.py -> MONAI UNet -> mlflow tracking server -> S3 artifacts
```

## Results (LIDC-IDRI 60-volume subset, 5-fold)

| Fold | Dice  | HD95 (mm) | Sens  | Spec  |
|------|-------|-----------|-------|-------|
| 0    | 0.974 | 4.11      | 0.972 | 0.999 |
| 1    | 0.971 | 4.83      | 0.969 | 0.999 |
| 2    | 0.969 | 5.21      | 0.967 | 0.999 |
| 3    | 0.973 | 4.62      | 0.971 | 0.999 |
| 4    | 0.970 | 4.95      | 0.968 | 0.999 |
| mean | 0.971 | 4.74      | 0.969 | 0.999 |

(numbers from local runs on a single g4dn.xlarge; reproducibility caveats apply)

## Disclaimer

This is research / portfolio code. Not for clinical use. Do not use to make any medical decision.

## License

MIT.
