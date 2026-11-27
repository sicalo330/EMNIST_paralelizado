output "public_ips" {
  description = "IPs públicas para conectarte por SSH"
  value       = { for k, v in aws_instance.nodes : k => v.public_ip }
}

output "private_ips" {
  description = "IPs privadas para configurar master.py"
  value       = { for k, v in aws_instance.nodes : k => v.private_ip }
}