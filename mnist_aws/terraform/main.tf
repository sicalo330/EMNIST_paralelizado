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

# Deep Learning AMI: Ubuntu 22.04 with the NVIDIA driver and CUDA already
# installed. Used by master and workers; on the CPU master torch uses the CPU.
data "aws_ami" "dlami" {
  most_recent = true
  owners      = ["amazon"]

  filter {
    name   = "name"
    values = ["Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)*"]
  }

  filter {
    name   = "architecture"
    values = ["x86_64"]
  }
}

locals {
  # mnist-worker-1 .. mnist-worker-N. Existing names never change, so raising
  # worker_count only creates the new instances.
  worker_names = [for i in range(1, var.worker_count + 1) : "mnist-worker-${i}"]

  # Mounts the worker's ephemeral instance store NVMe on /mnt/nvme. It runs on
  # every boot (systemd), because the disk comes back empty after a stop.
  mount_nvme_script = <<-SCRIPT
    #!/bin/bash
    set -euo pipefail
    MOUNT_POINT=/mnt/nvme
    mountpoint -q "$MOUNT_POINT" && exit 0

    # Never touch the root disk: resolve the disk that holds "/" and skip it.
    ROOT_PART=$(findmnt -no SOURCE /)
    ROOT_DISK=/dev/$(lsblk -no PKNAME "$ROOT_PART" | head -n1)
    NVME_DEV=""
    for dev in $(lsblk -dpno NAME,TYPE | awk '$2=="disk" {print $1}'); do
      [ "$dev" = "$ROOT_DISK" ] && continue
      # Only whole disks without partitions.
      [ "$(lsblk -no NAME "$dev" | wc -l)" -eq 1 ] || continue
      # Only the instance store (EBS volumes report "Amazon Elastic Block Store").
      lsblk -dno MODEL "$dev" | grep -q "Instance Storage" || continue
      NVME_DEV=$dev
      break
    done
    if [ -z "$NVME_DEV" ]; then
      echo "mount-nvme: no unpartitioned instance store disk found" >&2
      exit 1
    fi

    # After a reboot (not a stop) the filesystem survives: only format when empty.
    blkid "$NVME_DEV" >/dev/null 2>&1 || mkfs.ext4 -q -F "$NVME_DEV"
    mkdir -p "$MOUNT_POINT"
    mount "$NVME_DEV" "$MOUNT_POINT"
    chown ubuntu:ubuntu "$MOUNT_POINT"
  SCRIPT
}

# ---------------------------------------------------------------------------
# Dataset storage: the prepared dataset lives once in S3; every worker
# downloads only its shard to its local NVMe (data locality).
# ---------------------------------------------------------------------------
resource "aws_s3_bucket" "dataset" {
  bucket_prefix = "mnist-dist-dataset-"
  # Keep the data if someone runs terraform destroy by mistake: the bucket
  # must be emptied by hand first.
  force_destroy = false
}

resource "aws_s3_bucket_public_access_block" "dataset" {
  bucket                  = aws_s3_bucket.dataset.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

data "aws_iam_policy_document" "ec2_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

data "aws_iam_policy_document" "dataset_read" {
  statement {
    actions   = ["s3:ListBucket"]
    resources = [aws_s3_bucket.dataset.arn]
  }
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.dataset.arn}/*"]
  }
}

data "aws_iam_policy_document" "dataset_write" {
  statement {
    actions   = ["s3:PutObject", "s3:AbortMultipartUpload"]
    resources = ["${aws_s3_bucket.dataset.arn}/*"]
  }
}

# Workers: read-only access to the dataset.
resource "aws_iam_role" "worker" {
  name_prefix        = "mnist-worker-"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json
}

resource "aws_iam_role_policy" "worker_read" {
  role   = aws_iam_role.worker.id
  policy = data.aws_iam_policy_document.dataset_read.json
}

resource "aws_iam_instance_profile" "worker" {
  name_prefix = "mnist-worker-"
  role        = aws_iam_role.worker.name
}

# Master: read and write, it uploads the dataset once (./mnist.sh prepare).
resource "aws_iam_role" "master" {
  name_prefix        = "mnist-master-"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json
}

resource "aws_iam_role_policy" "master_read" {
  role   = aws_iam_role.master.id
  policy = data.aws_iam_policy_document.dataset_read.json
}

resource "aws_iam_role_policy" "master_write" {
  role   = aws_iam_role.master.id
  policy = data.aws_iam_policy_document.dataset_write.json
}

resource "aws_iam_instance_profile" "master" {
  name_prefix = "mnist-master-"
  role        = aws_iam_role.master.name
}

# ---------------------------------------------------------------------------
# Compute: CPU master + GPU workers
# ---------------------------------------------------------------------------
resource "aws_instance" "master" {
  ami                    = data.aws_ami.dlami.id
  instance_type          = var.master_instance_type
  key_name               = aws_key_pair.mnist_key.key_name
  vpc_security_group_ids = [aws_security_group.mnist_sg.id]
  iam_instance_profile   = aws_iam_instance_profile.master.name

  # DLAMI (75 GB snapshot) + the dataset archive while it is chunked.
  root_block_device {
    volume_size = 110
    volume_type = "gp3"
  }

  user_data = <<-EOT
    #!/bin/bash
    apt-get update -y
    apt-get install -y python3-pip python3-venv
  EOT

  tags = {
    Name = "mnist-master"
  }

  # A newer DLAMI release must not force the replacement of running nodes.
  lifecycle {
    ignore_changes = [ami]
  }
}

resource "aws_instance" "workers" {
  for_each               = toset(local.worker_names)
  ami                    = data.aws_ami.dlami.id
  instance_type          = var.worker_instance_type
  key_name               = aws_key_pair.mnist_key.key_name
  vpc_security_group_ids = [aws_security_group.mnist_sg.id]
  iam_instance_profile   = aws_iam_instance_profile.worker.name

  # The DLAMI snapshot is 75 GB; the dataset shard goes to the local NVMe.
  root_block_device {
    volume_size = 75
    volume_type = "gp3"
  }

  user_data = <<-EOT
    #!/bin/bash
    set -x
    apt-get update -y
    apt-get install -y python3-pip python3-venv

    cat > /usr/local/sbin/mount-nvme.sh <<'SCRIPT'
    ${local.mount_nvme_script}
    SCRIPT
    chmod 755 /usr/local/sbin/mount-nvme.sh

    cat > /etc/systemd/system/mount-nvme.service <<'UNIT'
    [Unit]
    Description=Mount the instance store NVMe on /mnt/nvme
    After=local-fs.target

    [Service]
    Type=oneshot
    ExecStart=/usr/local/sbin/mount-nvme.sh
    RemainAfterExit=yes

    [Install]
    WantedBy=multi-user.target
    UNIT
    systemctl daemon-reload
    systemctl enable --now mount-nvme.service

    # The DLAMI ships the NVIDIA driver; install it only if it is missing.
    if ! nvidia-smi >/dev/null 2>&1; then
      apt-get install -y ubuntu-drivers-common
      ubuntu-drivers install --gpgpu
      reboot
    fi
  EOT

  tags = {
    Name = each.value
  }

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