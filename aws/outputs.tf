output "bucket_name" {
  value = aws_s3_bucket.artifacts.bucket
}

output "sagemaker_endpoint_name" {
  value = aws_sagemaker_endpoint.lung_seg_ep.name
}

output "sagemaker_role_arn" {
  value = aws_iam_role.sagemaker_role.arn
}
