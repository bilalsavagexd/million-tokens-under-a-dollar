terraform {
  required_version = ">= 1.6"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = ">= 5.50, < 7.0"
    }
  }
}

provider "aws" {
  region = var.region

  # Every resource Terraform creates gets these tags, so they're easy to find
  # (and to see on the bill).
  default_tags {
    tags = {
      Project   = "million-tokens-under-a-dollar"
      ManagedBy = "terraform"
    }
  }
}
