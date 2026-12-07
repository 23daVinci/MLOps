output "bucket_url" {
  description = "Model artifacts bucket."
  value       = google_storage_bucket.models.url
}

output "model_uri" {
  description = "Full path of the uploaded model."
  value       = "${google_storage_bucket.models.url}/${google_storage_bucket_object.model.name}"
}

output "vm_external_ip" {
  description = "Public IP of the model server VM."
  value       = google_compute_instance.model_server.network_interface[0].access_config[0].nat_ip
}

output "vm_service_account" {
  description = "Identity the VM runs as (read-only on the bucket)."
  value       = google_service_account.model_server.email
}

output "ssh_command" {
  description = "Paste this to SSH into the VM."
  value       = "gcloud compute ssh ${google_compute_instance.model_server.name} --zone ${var.zone} --project ${var.project_id}"
}
