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

variable "worker_count" {
  description = "Number of worker instances (mnist-worker-1 .. mnist-worker-N)"
  type        = number
  default     = 2

  validation {
    condition     = var.worker_count >= 1
    error_message = "worker_count must be at least 1."
  }
}
