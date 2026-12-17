# GPU instance as code

One GPU instance in an Auto Scaling Group of size 0 or 1, launched from the `l4-vllm-ready` image, with SSH from one IP only.

Why an Auto Scaling Group for a single machine: GPUs are often sold out. Given subnets in several availability zones and a list of instance types, the group tries other zones and then other types until one launches. A plain instance is stuck with the zone and type it was created with.

By default it prefers `g6.xlarge` (NVIDIA L4, the benchmark machine) and falls back to `g5.xlarge` (NVIDIA A10G, also 24 GB). Change the list with `instance_types` in `terraform.tfvars`. If a run is meant to be compared with earlier L4 results, use `instance_types = ["g6.xlarge"]` so it can only be an L4.

## Files

| File | What it holds |
|---|---|
| `versions.tf` | Terraform and AWS provider versions; tags added to everything |
| `variables.tf` | The settings you can change, with descriptions |
| `main.tf` | Default VPC and subnets, security group, launch template, Auto Scaling Group |
| `outputs.tf` | The instance's IP and a ready-made SSH command |
| `terraform.tfvars.example` | Copy to `terraform.tfvars` and fill in (git ignores the real one) |

## Use

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars   # then edit: AMI ID and your IP
terraform init                                 # once: downloads the AWS provider
```

Start a session: set `gpu_count = 1` in `terraform.tfvars`, then

```bash
terraform plan    # shows what will change, changes nothing
terraform apply   # makes the change, asks for "yes" first
```

It returns when the instance is running (up to 15 minutes if AWS has to try several zones) and prints the SSH command. On the instance, start vLLM with [`serving/serve.sh`](../../serving/serve.sh): it checks which GPU it landed on and picks a model that fits.

End a session: copy anything you need off the instance, set `gpu_count = 0`, `terraform apply`. **The instance is terminated, not stopped,** and its disk is deleted. Software and the model live in the image, and results go to GitHub, so nothing important should be on it.

Remove everything Terraform created (security group, launch template, group): `terraform destroy`. The image and the key pair aren't managed here and stay.

## State

`terraform.tfstate` is Terraform's record of what it created. It stays on your machine (git ignores it). Don't delete it while resources exist, or Terraform loses track of them.
