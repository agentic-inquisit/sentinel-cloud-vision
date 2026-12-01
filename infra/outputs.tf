output "service_urls" {
  description = "Base URL of each model service"
  value       = { for k, s in google_cloud_run_v2_service.models : k => s.uri }
}

output "image_repository" {
  description = "Push the model server image here"
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.models.repository_id}"
}

output "tcn_weights_bucket" {
  description = "Upload tcn-segmenter.pt and tcn-sequence.pt here"
  value       = "gs://${google_storage_bucket.tcn_weights.name}"
}

output "serving_urls" {
  description = "Dashboard and user API. The admin app is private: use `gcloud run services proxy sentinel-admin-app --region REGION --port 8002`"
  value = {
    web      = google_cloud_run_v2_service.web.uri
    user_app = google_cloud_run_v2_service.serving["user-app"].uri
  }
}

output "cloud_sql_connection_name" {
  value = google_sql_database_instance.main.connection_name
}
