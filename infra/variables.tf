variable "project_id" {
  description = "GCP project ID"
  type        = string
}

variable "region" {
  description = "Region for Cloud Run, Artifact Registry and the TCN bucket"
  type        = string
  default     = "us-central1"
}

variable "image" {
  description = "Model server image, e.g. us-central1-docker.pkg.dev/PROJECT/sentinel-models/model-server:v1"
  type        = string
}

variable "api_key_hashes" {
  description = "SHA-256 hashes of valid API keys (from cloud/model_server/keys.py). Never raw keys."
  type        = list(string)
  sensitive   = true

  validation {
    condition     = length(var.api_key_hashes) > 0 && alltrue([for h in var.api_key_hashes : can(regex("^[0-9a-f]{64}$", h))])
    error_message = "api_key_hashes must contain at least one lowercase SHA-256 hex digest."
  }
}

variable "services" {
  description = "Cloud Run services to deploy, keyed by name. group = vision | nlp | timeseries | all."
  type = map(object({
    group         = string
    cpu           = string
    memory        = string
    min_instances = number
    max_instances = number
  }))
  default = {
    vision     = { group = "vision", cpu = "2", memory = "4Gi", min_instances = 0, max_instances = 3 }
    nlp        = { group = "nlp", cpu = "2", memory = "4Gi", min_instances = 0, max_instances = 3 }
    timeseries = { group = "timeseries", cpu = "1", memory = "2Gi", min_instances = 0, max_instances = 2 }
  }

  validation {
    condition     = alltrue([for s in values(var.services) : contains(["vision", "nlp", "timeseries", "all"], s.group)])
    error_message = "Each service group must be one of vision, nlp, timeseries, all."
  }
}

# --- Serving stack (infra/serving.tf) ---

variable "serving_image" {
  description = "Image built from serving/Dockerfile (user_app, admin_app, migrate)"
  type        = string
}

variable "web_image" {
  description = "Image built from web/Dockerfile (dashboard)"
  type        = string
}

variable "vision_api_url" {
  description = "Base URL of the vision module the dashboard polls. It runs on the device in the streaming design; empty leaves the panel offline."
  type        = string
  default     = ""
}

variable "db_tier" {
  description = "Cloud SQL machine tier. db-f1-micro is shared-core: fine for dev, not for production."
  type        = string
  default     = "db-f1-micro"
}

variable "admin_invokers" {
  description = "Identities allowed to reach the admin app, e.g. [\"user:you@example.com\"]"
  type        = list(string)
  default     = []
}

# --- VPC and GKE (infra/network.tf, infra/gke.tf) ---

variable "enable_gke" {
  description = "Create the VPC and the private GKE cluster with a GPU pool."
  type        = bool
  default     = false
}

variable "gke_location" {
  description = "Zone for the GKE cluster."
  type        = string
  default     = "us-central1-a"
}

variable "gke_authorized_networks" {
  description = "CIDRs allowed to reach the GKE control plane"
  type = list(object({
    name = string
    cidr = string
  }))
  default = []
}

variable "gpu_max_nodes" {
  description = "Maximum GPU nodes (one L4 each). The pool scales to zero when idle."
  type        = number
  default     = 2
}

variable "gpu_spot" {
  description = "Use Spot VMs for the GPU pool: much cheaper, but nodes can be reclaimed at any time."
  type        = bool
  default     = false
}

variable "network_cidrs" {
  description = "Address ranges in the VPC."
  type = object({
    nodes         = string
    pods          = string
    services      = string
    run_egress    = string
    proxy_only    = string
    control_plane = string
  })
  default = {
    nodes         = "10.10.0.0/20"
    pods          = "10.20.0.0/14"
    services      = "10.24.0.0/20"
    run_egress    = "10.30.0.0/24"
    proxy_only    = "10.40.0.0/23"
    control_plane = "172.16.0.0/28"
  }
}
