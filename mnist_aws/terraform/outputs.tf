output "public_ips" {
  description = "IPs públicas para conectarte por SSH"
  value       = { for k, v in aws_instance.nodes : k => v.public_ip }
}

output "private_ips" {
  description = "IPs privadas para configurar master.py"
  value       = { for k, v in aws_instance.nodes : k => v.private_ip }
}
output "mlflow_tracking_uri" {
  description = "Value for MLFLOW_TRACKING_URI on the master (private network)"
  value       = "http://${aws_instance.mlflow.private_ip}:5000"
}

output "mlflow_public_ip" {
  description = "Public IP of the MLflow server (SSH only)"
  value       = aws_instance.mlflow.public_ip
}

output "mlflow_ui_tunnel" {
  description = "Run locally, then open http://localhost:5000"
  value       = "ssh -i ~/.ssh/mnist_aws -N -L 5000:localhost:5000 ubuntu@${aws_instance.mlflow.public_ip}"
}

output "worker_hosts" {
  description = "Value for WORKER_HOSTS on the master: workers' private IPs, in order"
  value       = join(",", [for name in local.worker_names : aws_instance.nodes[name].private_ip])
}

output "worker_public_ips" {
  description = "Workers' public IPs (SSH), in the same order as worker_hosts"
  value       = [for name in local.worker_names : aws_instance.nodes[name].public_ip]
}
