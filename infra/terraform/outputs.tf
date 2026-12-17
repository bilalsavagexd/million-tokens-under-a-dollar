output "public_ip" {
  description = "Public IP of the GPU instance (empty when gpu_count = 0)."
  value       = try(data.aws_instances.gpu.public_ips[0], "")
}

output "ssh_command" {
  description = "Copy and paste to connect, with vLLM's port tunnelled to your laptop."
  value = length(data.aws_instances.gpu.public_ips) > 0 ? format(
    "ssh -i ~/.ssh/%s.pem -L 8000:127.0.0.1:8000 ubuntu@%s", var.key_name, data.aws_instances.gpu.public_ips[0]
  ) : "No instance running. Set gpu_count = 1 and apply."
}

output "availability_zones" {
  description = "Zones the group can launch in (those offering this instance type)."
  value       = sort(data.aws_ec2_instance_type_offerings.gpu.locations)
}
