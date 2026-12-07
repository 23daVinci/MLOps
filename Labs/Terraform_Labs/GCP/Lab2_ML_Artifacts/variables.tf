variable "project_id" {
  description = "GCP project ID to deploy into."
  type        = string
}

variable "region" {
  description = "Region for the bucket. us-central1 is free-tier eligible."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "Zone for the VM. Must be inside var.region."
  type        = string
  default     = "us-central1-a"
}

variable "bucket_name" {
  description = "Globally unique bucket name. Leave null to use <project_id>-model-artifacts."
  type        = string
  default     = null
}

locals {
  bucket_name = coalesce(var.bucket_name, "${var.project_id}-model-artifacts")
}
