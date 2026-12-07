provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone
}

# ---------------------------------------------------------------------------
# Model artifacts bucket
# ---------------------------------------------------------------------------
resource "google_storage_bucket" "models" {
  name     = local.bucket_name
  location = var.region

  # Permissions apply to the whole bucket (IAM only, no per-object ACLs).
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  # Keep old copies when a model file is overwritten...
  versioning {
    enabled = true
  }

  # ...but delete those old copies after 30 days.
  lifecycle_rule {
    condition {
      days_since_noncurrent_time = 30
    }
    action {
      type = "Delete"
    }
  }

  # Lab only: lets `terraform destroy` remove the bucket even if it has files.
  force_destroy = true
}

# ---------------------------------------------------------------------------
# Least-privilege identity for the VM
# ---------------------------------------------------------------------------
resource "google_service_account" "model_server" {
  account_id   = "model-server-sa"
  display_name = "Model server (read-only access to model bucket)"
}

# Read-only on THIS bucket only. No project-wide role.
resource "google_storage_bucket_iam_member" "model_server_read" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.model_server.email}"
}

# ---------------------------------------------------------------------------
# Sample model artifact
# ---------------------------------------------------------------------------
resource "google_storage_bucket_object" "model" {
  bucket = google_storage_bucket.models.name
  name   = "model/model.json"
  source = "${path.module}/model/model.json"

  # Re-upload whenever the local file changes.
  source_md5hash = filemd5("${path.module}/model/model.json")
}

# ---------------------------------------------------------------------------
# Model server VM: downloads the model from the bucket at boot
# ---------------------------------------------------------------------------
resource "google_compute_instance" "model_server" {
  name         = "model-server"
  machine_type = "e2-micro" # free tier in us-central1
  zone         = var.zone

  labels = {
    app = "model-server"
    lab = "terraform-lab2"
  }

  boot_disk {
    initialize_params {
      image = "debian-cloud/debian-12" # ships with gcloud preinstalled
    }
  }

  network_interface {
    network = "default"
    access_config {} # gives the VM an external IP so you can SSH in
  }

  # Run as the read-only service account, not the default compute account.
  # The scope is broad on purpose: IAM (bucket-only objectViewer) is what limits access.
  service_account {
    email  = google_service_account.model_server.email
    scopes = ["cloud-platform"]
  }

  metadata_startup_script = templatefile("${path.module}/startup.sh", {
    bucket = google_storage_bucket.models.name
    object = google_storage_bucket_object.model.name
  })

  # Make sure the read permission exists before the VM boots and tries to download.
  depends_on = [google_storage_bucket_iam_member.model_server_read]
}
