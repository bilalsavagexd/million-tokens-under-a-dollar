# ---------------------------------------------------------------- network
# Use the account's default VPC and its default subnets: one per availability
# zone, all with public IPs, which is what the console used too.
data "aws_vpc" "default" {
  default = true
}

# Only the zones that offer at least one of these instance types.
data "aws_ec2_instance_type_offerings" "gpu" {
  location_type = "availability-zone"

  filter {
    name   = "instance-type"
    values = var.instance_types
  }
}

data "aws_subnets" "gpu" {
  filter {
    name   = "vpc-id"
    values = [data.aws_vpc.default.id]
  }

  filter {
    name   = "default-for-az"
    values = ["true"]
  }

  filter {
    name   = "availability-zone"
    values = distinct(data.aws_ec2_instance_type_offerings.gpu.locations)
  }
}

# ---------------------------------------------------------------- firewall
# SSH from one IP, nothing else in. vLLM and (later) Grafana stay on
# 127.0.0.1 on the instance and are reached through an SSH tunnel.
resource "aws_security_group" "gpu" {
  name        = "mtud-gpu"
  description = "SSH from my IP only"
  vpc_id      = data.aws_vpc.default.id
}

resource "aws_vpc_security_group_ingress_rule" "ssh" {
  security_group_id = aws_security_group.gpu.id
  description       = "SSH from my IP"
  ip_protocol       = "tcp"
  from_port         = 22
  to_port           = 22
  cidr_ipv4         = var.ssh_cidr
}

resource "aws_vpc_security_group_egress_rule" "all" {
  security_group_id = aws_security_group.gpu.id
  description       = "Outbound: model downloads, pip, GitHub"
  ip_protocol       = "-1"
  cidr_ipv4         = "0.0.0.0/0"
}

# ---------------------------------------------------------------- instance recipe
resource "aws_launch_template" "gpu" {
  name                   = "mtud-gpu"
  image_id               = var.ami_id
  instance_type          = var.instance_types[0]
  key_name               = var.key_name
  vpc_security_group_ids = [aws_security_group.gpu.id]
  update_default_version = true

  # Require IMDSv2 (token-based instance metadata), the safer default.
  metadata_options {
    http_endpoint = "enabled"
    http_tokens   = "required"
  }

  tag_specifications {
    resource_type = "instance"
    tags          = { Name = "mtud-gpu" }
  }

  tag_specifications {
    resource_type = "volume"
    tags          = { Name = "mtud-gpu" }
  }
}

# ---------------------------------------------------------------- 0 or 1 GPU
# An Auto Scaling Group of size 0 or 1. Given subnets in several zones and a
# list of instance types, AWS tries other zones and other types when one has
# no capacity, which a plain aws_instance can't do.
resource "aws_autoscaling_group" "gpu" {
  name                = "mtud-gpu"
  min_size            = 0
  max_size            = 1
  desired_capacity    = var.gpu_count
  vpc_zone_identifier = data.aws_subnets.gpu.ids
  health_check_type   = "EC2"

  # If a zone has no capacity, launch in another one instead of retrying the
  # same zone (this is also AWS's default; set here so it's visible).
  availability_zone_distribution {
    capacity_distribution_strategy = "balanced-best-effort"
  }

  # Wait (up to 15 min) for the instance to be running before apply returns,
  # so the outputs below can show its address. A failed launch in one zone is
  # expected with scarce GPUs, so don't stop waiting at the first one: the
  # group goes on to try the other zones.
  wait_for_capacity_timeout        = "15m"
  ignore_failed_scaling_activities = true

  # Try the instance types in the order given ("prioritized").
  mixed_instances_policy {
    instances_distribution {
      on_demand_allocation_strategy            = "prioritized"
      on_demand_base_capacity                  = 0
      on_demand_percentage_above_base_capacity = 100
    }

    launch_template {
      launch_template_specification {
        launch_template_id = aws_launch_template.gpu.id
        version            = aws_launch_template.gpu.latest_version
      }

      dynamic "override" {
        for_each = var.instance_types
        content {
          instance_type = override.value
        }
      }
    }
  }

  # A new launch template version replaces a running instance with one built
  # from the new recipe.
  instance_refresh {
    strategy = "Rolling"
    preferences {
      min_healthy_percentage = 0
    }
  }
}

# The running instance, if any, read after the group has finished launching.
data "aws_instances" "gpu" {
  instance_tags = {
    "aws:autoscaling:groupName" = aws_autoscaling_group.gpu.name
  }
  instance_state_names = ["pending", "running"]

  depends_on = [aws_autoscaling_group.gpu]
}
