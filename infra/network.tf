# VPC for the GKE inference cluster and for Cloud Run ingest (Direct VPC egress).
# Created only when enable_gke = true; the Cloud Run services in main.tf and
# serving.tf don't use it (they reach Cloud SQL through the connector).
#
#   sentinel-vpc
#   ├── sentinel-gke         nodes, with secondary ranges for pods and services
#   ├── sentinel-run-egress  Cloud Run ingest instances (Direct VPC egress)
#   ├── sentinel-proxy-only  Envoy proxies of the internal Gateway
#   └── Cloud Router + NAT   outbound access for private nodes

locals {
  gke = var.enable_gke ? 1 : 0
}

resource "google_project_service" "network" {
  for_each           = var.enable_gke ? toset(["compute.googleapis.com", "container.googleapis.com"]) : toset([])
  service            = each.value
  disable_on_destroy = false
}

resource "google_compute_network" "main" {
  count                   = local.gke
  name                    = "sentinel-vpc"
  auto_create_subnetworks = false
  routing_mode            = "REGIONAL"
  depends_on              = [google_project_service.network]
}

resource "google_compute_subnetwork" "gke" {
  count                    = local.gke
  name                     = "sentinel-gke"
  region                   = var.region
  network                  = google_compute_network.main[0].id
  ip_cidr_range            = var.network_cidrs.nodes
  private_ip_google_access = true

  secondary_ip_range {
    range_name    = "pods"
    ip_cidr_range = var.network_cidrs.pods
  }
  secondary_ip_range {
    range_name    = "services"
    ip_cidr_range = var.network_cidrs.services
  }
}

# Cloud Run Direct VPC egress: each ingest instance takes IPs from this range.
# Use it on the ingest service with:
#   vpc_access {
#     network_interfaces { network = "sentinel-vpc"  subnetwork = "sentinel-run-egress" }
#     egress = "PRIVATE_RANGES_ONLY"
#   }
resource "google_compute_subnetwork" "run_egress" {
  count                    = local.gke
  name                     = "sentinel-run-egress"
  region                   = var.region
  network                  = google_compute_network.main[0].id
  ip_cidr_range            = var.network_cidrs.run_egress
  private_ip_google_access = true
}

# Required by the internal Gateway (regional internal Application Load Balancer).
resource "google_compute_subnetwork" "proxy_only" {
  count         = local.gke
  name          = "sentinel-proxy-only"
  region        = var.region
  network       = google_compute_network.main[0].id
  ip_cidr_range = var.network_cidrs.proxy_only
  purpose       = "REGIONAL_MANAGED_PROXY"
  role          = "ACTIVE"
}

resource "google_compute_router" "main" {
  count   = local.gke
  name    = "sentinel-router"
  region  = var.region
  network = google_compute_network.main[0].id
}

# Private nodes have no public IPs: NAT lets them pull images and model weights.
resource "google_compute_router_nat" "main" {
  count                              = local.gke
  name                               = "sentinel-nat"
  router                             = google_compute_router.main[0].name
  region                             = var.region
  nat_ip_allocate_option             = "AUTO_ONLY"
  source_subnetwork_ip_ranges_to_nat = "ALL_SUBNETWORKS_ALL_IP_RANGES"

  log_config {
    enable = true
    filter = "ERRORS_ONLY"
  }
}

# Google health checkers and the internal Gateway's proxies reach the pods on
# the gRPC port (50051) and the model server port (8080).
resource "google_compute_firewall" "lb_to_pods" {
  count       = local.gke
  name        = "sentinel-allow-lb-to-pods"
  network     = google_compute_network.main[0].id
  direction   = "INGRESS"
  target_tags = ["sentinel-gke-node"]
  source_ranges = [
    "35.191.0.0/16",  # Google health checks
    "130.211.0.0/22", # Google health checks
    var.network_cidrs.proxy_only,
  ]

  allow {
    protocol = "tcp"
    ports    = ["50051", "8080"]
  }
}
