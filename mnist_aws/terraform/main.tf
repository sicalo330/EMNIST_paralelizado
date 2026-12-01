terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.aws_region
}

data "aws_ami" "ubuntu" {
  most_recent = true
  owners      = ["099720109477"] # Canonical

  filter {
    name   = "name"
    values = ["ubuntu/images/hvm-ssd/ubuntu-jammy-22.04-amd64-server-*"]
  }

  filter {
    name   = "virtualization-type"
    values = ["hvm"]
  }
}

resource "aws_key_pair" "mnist_key" {
  key_name   = "mnist-aws-key"
  public_key = file(pathexpand(var.ssh_public_key_path))
}

resource "aws_security_group" "mnist_sg" {
  name        = "mnist-distribuido-sg"
  description = "SSH y sockets TCP 5001-5002 para MNIST distribuido"

  ingress {
    description = "SSH"
    from_port   = 22
    to_port     = 22
    protocol    = "tcp"
    cidr_blocks = ["0.0.0.0/0"]
  }

  ingress {
    description = "Sockets Master-Worker internos"
    from_port   = 5001
    to_port     = 5002
    protocol    = "tcp"
    self        = true
  }

  ingress {
    description = "MLflow tracking server (internal only, use an SSH tunnel for the UI)"
    from_port   = 5000
    to_port     = 5000
    protocol    = "tcp"
    self        = true
  }

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

locals {
  # mnist-master plus mnist-worker-1 .. mnist-worker-N. Existing names never
  # change, so raising worker_count only creates the new instances.
  worker_names = [for i in range(1, var.worker_count + 1) : "mnist-worker-${i}"]
  nodes        = concat(["mnist-master"], local.worker_names)
}

resource "aws_instance" "nodes" {
  for_each               = toset(local.nodes)
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = var.instance_type
  key_name               = aws_key_pair.mnist_key.key_name
  vpc_security_group_ids = [aws_security_group.mnist_sg.id]

  root_block_device {
    volume_size = 20
    volume_type = "gp3"
  }

  user_data = <<-EOT
    #!/bin/bash
    apt-get update -y
    apt-get install -y python3-pip python3-venv
  EOT

  tags = {
    Name = each.value
  }

  # A newer Ubuntu AMI must not force the replacement of running nodes.
  lifecycle {
    ignore_changes = [ami]
  }
}

resource "aws_instance" "mlflow" {
  ami                    = data.aws_ami.ubuntu.id
  instance_type          = var.mlflow_instance_type
  key_name               = aws_key_pair.mnist_key.key_name
  vpc_security_group_ids = [aws_security_group.mnist_sg.id]

  root_block_device {
    volume_size = 8
    volume_type = "gp3"
  }

  user_data = <<-EOT
    #!/bin/bash
    set -euxo pipefail

    # Swap gives the small instance headroom while installing and serving MLflow.
    fallocate -l 1G /swapfile
    chmod 600 /swapfile
    mkswap /swapfile
    swapon /swapfile
    echo '/swapfile none swap sw 0 0' >> /etc/fstab

    apt-get update -y
    apt-get install -y python3-pip python3-venv
    python3 -m venv /opt/mlflow
    /opt/mlflow/bin/pip install --no-cache-dir "mlflow==${var.mlflow_version}"

    # Both directories need explicit ownership: install -d leaves parents owned by root.
    install -d -o ubuntu -g ubuntu /home/ubuntu/mlflow /home/ubuntu/mlflow/artifacts

    cat > /etc/systemd/system/mlflow.service <<'UNIT'
    [Unit]
    Description=MLflow tracking server
    After=network-online.target
    Wants=network-online.target

    [Service]
    User=ubuntu
    WorkingDirectory=/home/ubuntu/mlflow
    Environment=MLFLOW_DISABLE_AGENT_HINT=1
    # Background jobs (huey queue) are only used by GenAI features, not by tracking.
    Environment=MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false
    ExecStart=/opt/mlflow/bin/mlflow server \
      --host 0.0.0.0 \
      --port 5000 \
      --workers 2 \
      --backend-store-uri sqlite:////home/ubuntu/mlflow/mlflow.db \
      --serve-artifacts \
      --artifacts-destination /home/ubuntu/mlflow/artifacts
    Restart=on-failure
    RestartSec=5

    [Install]
    WantedBy=multi-user.target
    UNIT

    systemctl daemon-reload
    systemctl enable --now mlflow
  EOT

  tags = {
    Name = "mnist-mlflow"
  }

  lifecycle {
    ignore_changes = [ami]
  }
}