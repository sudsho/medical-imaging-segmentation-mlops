# AWS deployment

This Terraform stack provisions:

- S3 bucket for datasets + MLflow artifacts (`var.bucket_name`)
- IAM role + S3 access policy for SageMaker
- SageMaker Model + EndpointConfig + Endpoint pointing at a packaged model in S3

## Usage

```bash
cd aws
terraform init
terraform plan -var "env=dev"
terraform apply -var "env=dev"
```

## Pre-reqs

- AWS CLI configured with access to the target account
- Pre-built model artifact at `s3://<bucket>/models/lung_seg/v1/model.tar.gz` containing the TorchScript / ONNX file under `1/` plus `code/inference.py`

## EC2 alternative

For a Triton-on-EC2 path: spin up a `g4dn.xlarge`, install nvidia driver, run `docker compose up triton api`. ALB + ACM cert in front. (Not in this stack; see `docker-compose.yml`.)

## Notes

- Default region: us-east-1.
- Endpoint variant uses `ml.g4dn.xlarge`. For larger volumes try `ml.g5.xlarge`.
- Lifecycle: SageMaker endpoints bill while running. Tear down with `terraform destroy` when not in use.
