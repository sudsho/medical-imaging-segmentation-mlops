resource "aws_sagemaker_model" "lung_seg" {
  name               = "med-seg-lung-${var.env}"
  execution_role_arn = aws_iam_role.sagemaker_role.arn

  primary_container {
    image          = "763104351884.dkr.ecr.${var.region}.amazonaws.com/pytorch-inference:2.1.0-gpu-py310"
    model_data_url = var.model_s3_uri
    environment = {
      SAGEMAKER_PROGRAM        = "inference.py"
      SAGEMAKER_SUBMIT_DIRECTORY = "/opt/ml/model/code"
    }
  }
}

resource "aws_sagemaker_endpoint_configuration" "lung_seg_cfg" {
  name = "med-seg-lung-cfg-${var.env}"

  production_variants {
    variant_name           = "AllTraffic"
    model_name             = aws_sagemaker_model.lung_seg.name
    instance_type          = var.instance_type
    initial_instance_count = 1
  }
}

resource "aws_sagemaker_endpoint" "lung_seg_ep" {
  name                 = "med-seg-lung-ep-${var.env}"
  endpoint_config_name = aws_sagemaker_endpoint_configuration.lung_seg_cfg.name
}
