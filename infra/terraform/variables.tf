variable "region" {
  description = "AWS region. GPU quotas are per region, and ours were raised in us-east-1."
  type        = string
  default     = "us-east-1"
}

variable "ami_id" {
  description = "Image to launch: l4-vllm-ready, made from the working L4 instance (vLLM, CUDA fix and model already on it)."
  type        = string
}

variable "instance_types" {
  description = <<-EOT
    Instance types to try, in order of preference. All need one 24 GB GPU and
    vLLM works on each. If the first has no capacity in any zone, the group
    tries the next. Keep them within your GPU vCPU quota (g6.xlarge and
    g5.xlarge use 4 vCPUs, g6.2xlarge 8).
      g6.xlarge : 1x NVIDIA L4,   4 vCPUs, 16 GiB RAM, ~$0.80/h (the benchmark machine)
      g5.xlarge : 1x NVIDIA A10G, 4 vCPUs, 16 GiB RAM, ~$1.01/h
      g6.2xlarge: 1x NVIDIA L4,   8 vCPUs, 32 GiB RAM, ~$0.98/h
  EOT
  type        = list(string)
  default     = ["g6.xlarge", "g5.xlarge"]

  validation {
    condition     = length(var.instance_types) > 0
    error_message = "List at least one instance type."
  }
}

variable "key_name" {
  description = "Name of the EC2 key pair used for SSH."
  type        = string
  default     = "demo"
}

variable "ssh_cidr" {
  description = "The only address allowed to SSH in: your public IP with /32, e.g. 203.0.113.7/32."
  type        = string

  validation {
    condition     = can(cidrhost(var.ssh_cidr, 0)) && var.ssh_cidr != "0.0.0.0/0"
    error_message = "Use your own IP as a /32, never 0.0.0.0/0."
  }
}

variable "gpu_count" {
  description = "How many GPU instances to run: 1 during a session, 0 when done (the instance is terminated)."
  type        = number
  default     = 0

  validation {
    condition     = var.gpu_count == 0 || var.gpu_count == 1
    error_message = "gpu_count must be 0 or 1."
  }
}
