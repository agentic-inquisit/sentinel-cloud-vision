# Sentinel Cloud Vision: model hosting on GCP Cloud Run.
#
# One container image (cloud/model_server) deployed as one Cloud Run service
# per model group. Every /v1 route requires an API key; see cloud/model_server/README.md.

terraform {
  required_version = ">= 1.5"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

locals {
  apis = [
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
    "secretmanager.googleapis.com",
    "storage.googleapis.com",
    "iam.googleapis.com",
  ]
  tcn_mount = "/mnt/tcn-weights"
}

resource "google_project_service" "apis" {
  for_each           = toset(local.apis)
  service            = each.value
  disable_on_destroy = false
}

# --- Container registry -------------------------------------------------------

resource "google_artifact_registry_repository" "models" {
  location      = var.region
  repository_id = "sentinel-models"
  format        = "DOCKER"
  depends_on    = [google_project_service.apis]
}

# --- Runtime identity ---------------------------------------------------------

resource "google_service_account" "model_server" {
  account_id   = "sentinel-model-server"
  display_name = "Sentinel model server (Cloud Run)"
  depends_on   = [google_project_service.apis]
}

# --- API keys (only SHA-256 hashes are stored) ---------------------------------

resource "google_secret_manager_secret" "api_key_hashes" {
  secret_id = "sentinel-model-api-key-hashes"
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_version" "api_key_hashes" {
  secret      = google_secret_manager_secret.api_key_hashes.id
  secret_data = join(",", var.api_key_hashes)
}

resource "google_secret_manager_secret_iam_member" "model_server" {
  secret_id = google_secret_manager_secret.api_key_hashes.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.model_server.email}"
}

# --- TCN checkpoints (you upload tcn-segmenter.pt / tcn-sequence.pt) ------------

resource "google_storage_bucket" "tcn_weights" {
  name                        = "${var.project_id}-sentinel-tcn-weights"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  depends_on                  = [google_project_service.apis]
}

resource "google_storage_bucket_iam_member" "tcn_reader" {
  bucket = google_storage_bucket.tcn_weights.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.model_server.email}"
}

# --- Cloud Run services ---------------------------------------------------------

resource "google_cloud_run_v2_service" "models" {
  for_each            = var.services
  name                = "sentinel-${each.key}"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account                  = google_service_account.model_server.email
    execution_environment            = "EXECUTION_ENVIRONMENT_GEN2" # required for the GCS volume
    max_instance_request_concurrency = 4
    timeout                          = "120s"

    scaling {
      min_instance_count = each.value.min_instances
      max_instance_count = each.value.max_instances
    }

    containers {
      image = var.image

      resources {
        limits = {
          cpu    = each.value.cpu
          memory = each.value.memory
        }
        cpu_idle          = true
        startup_cpu_boost = true
      }

      env {
        name  = "MODEL_GROUP"
        value = each.value.group
      }
      env {
        name  = "TCN_WEIGHTS_DIR"
        value = local.tcn_mount
      }
      env {
        name = "API_KEY_HASHES"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.api_key_hashes.secret_id
            version = google_secret_manager_secret_version.api_key_hashes.version # new keys => new revision
          }
        }
      }

      dynamic "volume_mounts" {
        for_each = contains(["timeseries", "all"], each.value.group) ? [1] : []
        content {
          name       = "tcn-weights"
          mount_path = local.tcn_mount
        }
      }

      # Models load before the port opens; allow up to 5 minutes.
      startup_probe {
        http_get {
          path = "/healthz"
        }
        period_seconds    = 10
        timeout_seconds   = 5
        failure_threshold = 30
      }
    }

    dynamic "volumes" {
      for_each = contains(["timeseries", "all"], each.value.group) ? [1] : []
      content {
        name = "tcn-weights"
        gcs {
          bucket    = google_storage_bucket.tcn_weights.name
          read_only = true
        }
      }
    }
  }

  depends_on = [
    google_secret_manager_secret_iam_member.model_server,
    google_storage_bucket_iam_member.tcn_reader,
  ]
}

# Cloud Run lets requests through; the app enforces the API key on every /v1 route.
resource "google_cloud_run_v2_service_iam_member" "public" {
  for_each = google_cloud_run_v2_service.models
  name     = each.value.name
  location = each.value.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}
