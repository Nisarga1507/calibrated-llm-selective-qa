terraform {
  required_version = ">= 1.5.0"
}

variable "image_tag" {
  type    = string
  default = "ghcr.io/nisarga1507/calibrated-llm-selective-qa:latest"
}

output "container_image" {
  value = var.image_tag
}
