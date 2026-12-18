# Private GKE cluster for the detectors and the model server (target home of the
# models; Cloud Run hosts them only as pre-staging). Created only when enable_gke = true.

resource "google_service_account" "gke_nodes" {
  count        = local.gke
  account_id   = "sentinel-gke-nodes"
  display_name = "Sentinel GKE nodes"
}

# Minimum node permissions: logs, metrics and image pulls. Workloads get their
# own identities through Workload Identity.
resource "google_project_iam_member" "gke_nodes" {
  for_each = var.enable_gke ? toset([
    "roles/logging.logWriter",
    "roles/monitoring.metricWriter",
    "roles/monitoring.viewer",
    "roles/stackdriver.resourceMetadata.writer",
    "roles/artifactregistry.reader",
  ]) : toset([])
  project = var.project_id
  role    = each.value
  member  = "serviceAccount:${google_service_account.gke_nodes[0].email}"
}

resource "google_container_cluster" "main" {
  count    = local.gke
  name     = "sentinel-gke"
  location = var.gke_location # a zone: one control plane, node counts are not tripled

  network         = google_compute_network.main[0].id
  subnetwork      = google_compute_subnetwork.gke[0].id
  networking_mode = "VPC_NATIVE"
  ip_allocation_policy {
    cluster_secondary_range_name  = "pods"
    services_secondary_range_name = "services"
  }

  # Node pools are managed below.
  remove_default_node_pool = true
  initial_node_count       = 1
  deletion_protection      = true

  release_channel {
    channel = "REGULAR"
  }

  private_cluster_config {
    enable_private_nodes    = true
    enable_private_endpoint = false # public endpoint, limited to gke_authorized_networks
    master_ipv4_cidr_block  = var.network_cidrs.control_plane
  }

  master_authorized_networks_config {
    dynamic "cidr_blocks" {
      for_each = var.gke_authorized_networks
      content {
        display_name = cidr_blocks.value.name
        cidr_block   = cidr_blocks.value.cidr
      }
    }
  }

  datapath_provider = "ADVANCED_DATAPATH" # Dataplane V2: enforces NetworkPolicy

  gateway_api_config {
    channel = "CHANNEL_STANDARD"
  }

  workload_identity_config {
    workload_pool = "${var.project_id}.svc.id.goog"
  }

  depends_on = [
    google_project_service.network,
    google_compute_router_nat.main,
  ]
}

locals {
  gke_node_config = {
    service_account = var.enable_gke ? google_service_account.gke_nodes[0].email : null
    oauth_scopes    = ["https://www.googleapis.com/auth/cloud-platform"]
    tags            = ["sentinel-gke-node"]
  }
}

# Gateway controllers, system pods and CPU-only workloads.
resource "google_container_node_pool" "system" {
  count    = local.gke
  name     = "system"
  cluster  = google_container_cluster.main[0].id
  location = var.gke_location

  autoscaling {
    min_node_count = 1
    max_node_count = 3
  }

  management {
    auto_repair  = true
    auto_upgrade = true
  }

  node_config {
    machine_type    = "e2-standard-4"
    service_account = local.gke_node_config.service_account
    oauth_scopes    = local.gke_node_config.oauth_scopes
    tags            = local.gke_node_config.tags
    labels          = { "sentinel/pool" = "system" }

    workload_metadata_config {
      mode = "GKE_METADATA"
    }
    shielded_instance_config {
      enable_secure_boot = true
    }
  }
}

# Detectors and models. Scales to zero when idle. GKE adds the
# nvidia.com/gpu=present:NoSchedule taint itself, so only pods that request a
# GPU land here.
resource "google_container_node_pool" "gpu" {
  count    = local.gke
  name     = "gpu-l4"
  cluster  = google_container_cluster.main[0].id
  location = var.gke_location

  autoscaling {
    min_node_count = 0
    max_node_count = var.gpu_max_nodes
  }

  management {
    auto_repair  = true
    auto_upgrade = true
  }

  node_config {
    machine_type    = "g2-standard-8"
    spot            = var.gpu_spot
    service_account = local.gke_node_config.service_account
    oauth_scopes    = local.gke_node_config.oauth_scopes
    tags            = local.gke_node_config.tags
    labels          = { "sentinel/pool" = "gpu" }

    guest_accelerator {
      type  = "nvidia-l4"
      count = 1
      gpu_driver_installation_config {
        gpu_driver_version = "LATEST"
      }
    }

    workload_metadata_config {
      mode = "GKE_METADATA"
    }
    shielded_instance_config {
      enable_secure_boot = true
    }
  }
}
