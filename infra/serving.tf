# Serving stack on Cloud Run: user_app, admin_app, dashboard, and a migrate job,
# backed by Cloud SQL for PostgreSQL. Same image and env names as docker-compose.yml.

data "google_project" "this" {}

locals {
  # Deterministic Cloud Run URLs, so CORS and the dashboard config don't form a cycle.
  run_url = { for name in ["web", "user-app"] :
  name => "https://sentinel-${name}-${data.google_project.this.number}.${var.region}.run.app" }
  cloudsql_mount = "/cloudsql"
}

# --- Secrets (generated; only Terraform state and Secret Manager hold them) ---

resource "random_password" "db" {
  length  = 32
  special = false
}

resource "random_password" "jwt" {
  for_each = toset(["user", "admin"]) # separate keys: user tokens never validate on admin
  length   = 64
  special  = false
}

resource "google_service_account" "serving" {
  account_id   = "sentinel-serving"
  display_name = "Sentinel user/admin apps (Cloud Run)"
  depends_on   = [google_project_service.apis]
}

resource "google_project_iam_member" "serving_sql_client" {
  project = var.project_id
  role    = "roles/cloudsql.client"
  member  = "serviceAccount:${google_service_account.serving.email}"
}

locals {
  serving_secrets = {
    "database-url" = "postgresql+psycopg://${google_sql_user.app.name}:${random_password.db.result}@/${google_sql_database.app.name}?host=${local.cloudsql_mount}/${google_sql_database_instance.main.connection_name}"
    "user-jwt"     = random_password.jwt["user"].result
    "admin-jwt"    = random_password.jwt["admin"].result
  }
}

resource "google_secret_manager_secret" "serving" {
  for_each  = local.serving_secrets
  secret_id = "sentinel-${each.key}"
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_version" "serving" {
  for_each    = local.serving_secrets
  secret      = google_secret_manager_secret.serving[each.key].id
  secret_data = each.value
}

resource "google_secret_manager_secret_iam_member" "serving" {
  for_each  = local.serving_secrets
  secret_id = google_secret_manager_secret.serving[each.key].id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.serving.email}"
}

# --- Cloud SQL ---

resource "google_project_service" "sqladmin" {
  service            = "sqladmin.googleapis.com"
  disable_on_destroy = false
}

resource "google_sql_database_instance" "main" {
  name                = "sentinel-pg"
  database_version    = "POSTGRES_16"
  region              = var.region
  deletion_protection = true

  settings {
    edition           = "ENTERPRISE" # PG16 defaults to Enterprise Plus, which has no small tiers
    tier              = var.db_tier
    availability_type = "ZONAL"

    ip_configuration {
      ipv4_enabled = true # reached only via the Cloud SQL connector; no authorized networks
      ssl_mode     = "ENCRYPTED_ONLY"
    }
    backup_configuration {
      enabled                        = true
      point_in_time_recovery_enabled = true
    }
  }
  depends_on = [google_project_service.sqladmin]
}

resource "google_sql_database" "app" {
  name     = "sentinel"
  instance = google_sql_database_instance.main.name
}

resource "google_sql_user" "app" {
  name     = "sentinel"
  instance = google_sql_database_instance.main.name
  password = random_password.db.result
}

# --- Cloud Run: user app, admin app ---

locals {
  serving_apps = {
    "user-app" = { app = "user_app", jwt = "user-jwt", cors = local.run_url["web"], max_instances = 3 }
    # Admins reach it via `gcloud run services proxy sentinel-admin-app --port 8002`
    "admin-app" = { app = "admin_app", jwt = "admin-jwt", cors = "http://localhost:8002", max_instances = 1 }
  }
}

resource "google_cloud_run_v2_service" "serving" {
  for_each            = local.serving_apps
  name                = "sentinel-${each.key}"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL" # tighten to internal-and-cloud-load-balancing once the ALB exists (doc 63)
  deletion_protection = false

  template {
    service_account = google_service_account.serving.email
    # bcrypt (signup/login) and /preprocess are CPU-bound on 1 vCPU: cap the
    # requests per instance instead of the default 80, and fail slow requests fast.
    max_instance_request_concurrency = 20
    timeout                          = "30s"
    # Each instance holds at most 5 DB connections (DB_POOL_SIZE + DB_MAX_OVERFLOW):
    # 3 user-app + 1 admin-app instances = 20, under db-f1-micro's ~25.
    scaling {
      min_instance_count = 0
      max_instance_count = each.value.max_instances
    }

    containers {
      image = var.serving_image
      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
        cpu_idle = true
      }
      env {
        name  = "APP"
        value = each.value.app
      }
      env {
        name  = "CORS_ORIGINS"
        value = each.value.cors
      }
      env {
        name = "DATABASE_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.serving["database-url"].secret_id
            version = google_secret_manager_secret_version.serving["database-url"].version
          }
        }
      }
      env {
        name = "JWT_SECRET"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.serving[each.value.jwt].secret_id
            version = google_secret_manager_secret_version.serving[each.value.jwt].version
          }
        }
      }
      volume_mounts {
        name       = "cloudsql"
        mount_path = local.cloudsql_mount
      }
      startup_probe {
        http_get {
          path = "/health"
        }
        period_seconds    = 5
        failure_threshold = 12
      }
      liveness_probe {
        http_get {
          path = "/health"
        }
        period_seconds    = 30
        timeout_seconds   = 5
        failure_threshold = 3
      }
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.main.connection_name]
      }
    }
  }

  depends_on = [
    google_secret_manager_secret_iam_member.serving,
    google_project_iam_member.serving_sql_client,
  ]
}

# --- Cloud Run job: schema migrations (run before first deploy and after schema changes) ---

resource "google_cloud_run_v2_job" "migrate" {
  name                = "sentinel-migrate"
  location            = var.region
  deletion_protection = false

  template {
    template {
      service_account = google_service_account.serving.email
      max_retries     = 1
      containers {
        image   = var.serving_image
        command = ["python", "-m", "serving.migrate"]
        env {
          name = "DATABASE_URL"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.serving["database-url"].secret_id
              version = google_secret_manager_secret_version.serving["database-url"].version
            }
          }
        }
        volume_mounts {
          name       = "cloudsql"
          mount_path = local.cloudsql_mount
        }
      }
      volumes {
        name = "cloudsql"
        cloud_sql_instance {
          instances = [google_sql_database_instance.main.connection_name]
        }
      }
    }
  }

  depends_on = [
    google_secret_manager_secret_iam_member.serving,
    google_project_iam_member.serving_sql_client,
  ]
}

# --- Cloud Run: dashboard ---

resource "google_cloud_run_v2_service" "web" {
  name                = "sentinel-web"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }
    containers {
      image = var.web_image
      resources {
        limits = {
          cpu    = "1"
          memory = "256Mi"
        }
        cpu_idle = true
      }
      env {
        name  = "USER_API_URL"
        value = local.run_url["user-app"]
      }
      env {
        name  = "ADMIN_URL"
        value = "http://localhost:8002/docs" # through gcloud run services proxy (admin app is not public)
      }
      env {
        name  = "VISION_API_URL"
        value = var.vision_api_url
      }
    }
  }
}

# --- Who can call what ---
# Web and user app are public (the user app enforces its own JWT auth).
# Admin app: not public. Only admin_invokers may call it, through
# `gcloud run services proxy` (doc 64: no public admin route).

resource "google_cloud_run_v2_service_iam_member" "serving_public" {
  for_each = {
    web        = google_cloud_run_v2_service.web.name
    "user-app" = google_cloud_run_v2_service.serving["user-app"].name
  }
  name     = each.value
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}

resource "google_cloud_run_v2_service_iam_member" "admin_invokers" {
  for_each = toset(var.admin_invokers)
  name     = google_cloud_run_v2_service.serving["admin-app"].name
  location = var.region
  role     = "roles/run.invoker"
  member   = each.value
}
