variable "region" {
  type        = string
  description = "AWS region"
  default     = "us-east-1"
}

variable "env" {
  type        = string
  description = "deployment env tag"
  default     = "dev"
}

variable "bucket_name" {
  type        = string
  description = "S3 bucket name for artifacts/datasets"
  default     = "med-seg-artifacts"
}

variable "model_s3_uri" {
  type        = string
  description = "S3 URI of the packaged model.tar.gz"
  default     = "s3://med-seg-artifacts/models/lung_seg/v1/model.tar.gz"
}

variable "instance_type" {
  type    = string
  default = "ml.g4dn.xlarge"
}
