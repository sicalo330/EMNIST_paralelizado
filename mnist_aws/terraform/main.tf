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

  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

locals {
  nodes = ["mnist-master", "mnist-worker-1", "mnist-worker-2"]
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
}