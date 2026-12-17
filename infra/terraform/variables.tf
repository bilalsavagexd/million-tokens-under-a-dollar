variable "region" {
  description = "AWS region. GPU quotas are per region, and ours were raised in us-east-1."
  type        = string
  default     = "us-east-1"
}

variable "ami_id" {
  description = "Image to launch: l4-vllm-ready, made from the working L4 instance (vLLM, CUDA fix and model already on it)."
  type        = string
}

variable "instance_type" {
  description = "GPU instance type. g6.xlarge = 1x NVIDIA L4, 4 vCPUs, 16 GiB RAM."
  type        = string
  default     = "g6.xlarge"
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
