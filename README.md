# medical-imaging-segmentation-mlops

3D lung segmentation on chest CT volumes using nnU-Net + MONAI, tracked with MLflow, served by NVIDIA Triton, deployed on AWS.

> Not for clinical use. Research / portfolio code only.

## Quick start (tiny-CPU smoke, no GPU/download)

A fully offline smoke that proves the segmentation pipeline runs end-to-end on a
laptop CPU: it trains a tiny 3D U-Net on tiny SYNTHETIC volumes (a bright sphere
to segment), runs inference producing a mask of the right shape, and reports Dice
+ Hausdorff95. No MONAI, nnU-Net, Triton, AWS, or downloads are required. If MONAI
is installed it is used for the model; otherwise a plain-torch `TinyUNet3D`
fallback is used. Needs only `torch`, `numpy`, `scipy`.

```bash
make smoke          # or: python scripts/smoke.py
```

Real output:

```
[smoke] device=cpu  volume=32^3  (synthetic, no download)
[smoke] model: plain-torch TinyUNet3D (MONAI fallback)  params=85,346
[smoke] train=(6, 1, 32, 32, 32)  val=(3, 1, 32, 32, 32)  fg fraction=0.0607
[smoke] val Dice before training: 0.0000
[smoke] step   0 | loss 0.5730 | val Dice 0.0038
[smoke] step  10 | loss 0.1907 | val Dice 0.2938
[smoke] step  20 | loss 0.0714 | val Dice 0.7832
[smoke] step  30 | loss 0.0338 | val Dice 0.9375
[smoke] step  39 | loss 0.0214 | val Dice 0.9871
[smoke] inference mask shape: (1, 32, 32, 32)  (expected (1, 32, 32, 32))
[smoke] fixture Dice=0.9872  Hausdorff95=0.000  sens=0.999  spec=0.998
[smoke] val Dice improved: 0.0000 -> 0.9871
[smoke] RESULT: PASS
```

Run the tests (the smoke path is covered by `tests/test_smoke.py`):

```bash
python -m pytest tests/          # 24 passed, 5 skipped (MONAI/tritonclient absent)
```

The headline result (3D lung segmentation on real chest CT with the MONAI/nnU-Net
UNet, Triton serving, MLflow, and AWS) needs a GPU and the real LIDC-IDRI data via
the full `Quickstart` below. The CPU smoke only proves the training/inference/metric
plumbing is correct on synthetic data with a tiny model.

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
