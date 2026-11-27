variable "aws_region" {
  description = "Región de AWS"
  type        = string
  default     = "us-east-2"
}

variable "instance_type" {
  description = "Tipo de instancia EC2 (2 vCPU, 8 GB RAM)"
  type        = string
  default     = "m7i-flex.large"
}

variable "ssh_public_key_path" {
  description = "Ruta a tu llave pública SSH"
  type        = string
  default     = "~/.ssh/mnist_aws.pub"
}
variable "mlflow_instance_type" {
  description = "Instance type for the MLflow tracking server (free-plan eligible, 2 vCPU, 2 GB RAM)"
  type        = string
  default     = "t3.small"
}

variable "mlflow_version" {
  description = "MLflow server version; keep it equal to mlflow-skinny in app/requirements.txt"
  type        = string
  default     = "3.18.0"
}
