# Deploying Sentinel Cloud Vision

This guide covers what `infra/` deploys today on **GCP**, and how the same design
maps to **AWS** and **Azure**. Only the GCP Terraform exists in this repo; the AWS
and Azure sections describe equivalent services and steps. Nothing for those two
clouds has been written or tested.

## What gets deployed (and what doesn't)

`infra/` is one Terraform configuration. `main.tf`, `serving.tf`, `variables.tf`
and `outputs.tf` are applied together and share one state.

| Deployed by `infra/` | Not deployed yet |
|---|---|
| Cloud Run: `sentinel-vision`, `sentinel-nlp`, `sentinel-timeseries` (model server, **pre-staging**) | VPC and GKE cluster with a GPU pool (the target home of the models): written in `network.tf` and `gke.tf`, off until `enable_gke = true`. Steps: [`deploy/k8s/vlm/README.md`](../deploy/k8s/vlm/README.md) |
| Cloud Run: `sentinel-user-app`, `sentinel-admin-app`, `sentinel-web` | Ingest service (`streaming/ingest_server.py`): `streaming/Dockerfile` exists, no Cloud Run service yet |
| Cloud Run job: `sentinel-migrate` | Detectors (`streaming/inference_server.py`) |
| Cloud SQL for PostgreSQL 16: `sentinel-pg` | Load balancer / Gateway, WAF, custom domain, device mTLS |
| Secret Manager, Artifact Registry, a GCS bucket for TCN weights, service accounts and IAM | Pub/Sub, BigQuery, monitoring and alerts, CI, remote Terraform state |

In other words, this is a **pre-staging** environment. The target architecture
(Cloud Run for ingest only, models on GKE) needs the items in the right-hand column.

---

## GCP

### 0. Prerequisites
- A GCP project with billing enabled, and Owner on it (or the Run, Cloud SQL,
  Secret Manager, Artifact Registry, Storage, IAM and Service Usage admin roles)
- `gcloud`, Terraform >= 1.5, Docker, Python 3.11
- A clone that contains the serving files (`serving/admin_app.py`,
  `serving/create_admin.py`, `infra/serving.tf`, `cloud/model_server/keys.py`).
  The build fails without them

```bash
gcloud auth login
gcloud auth application-default login
gcloud config set project PROJECT_ID
export PROJECT=PROJECT_ID REGION=us-central1
export REPO=$REGION-docker.pkg.dev/$PROJECT/sentinel-models
```

### 1. Configure
```bash
cd infra
cp terraform.tfvars.example terraform.tfvars
python ../cloud/model_server/keys.py      # prints a key (give to the client) and its hash
```
Fill in `terraform.tfvars`:
```hcl
project_id     = "PROJECT_ID"
region         = "us-central1"
image          = "us-central1-docker.pkg.dev/PROJECT_ID/sentinel-models/model-server:v1"
serving_image  = "us-central1-docker.pkg.dev/PROJECT_ID/sentinel-models/serving:v1"
web_image      = "us-central1-docker.pkg.dev/PROJECT_ID/sentinel-models/web:v1"
api_key_hashes = ["<hash from keys.py>"]
admin_invokers = ["user:you@example.com"]
# db_tier      = "db-g1-small"   # default db-f1-micro is for dev only
```
`terraform.tfvars` and the state file are git-ignored. **The state holds the
generated database password and JWT secrets in plain text**: keep it safe, or
move it to a GCS backend before more than one person runs Terraform.

### 2. APIs and the image registry
```bash
terraform init
terraform apply -target=google_project_service.apis -target=google_artifact_registry_repository.models
```

### 3. Build and push the three images (from the repo root)
```bash
cd ..
gcloud auth configure-docker $REGION-docker.pkg.dev

# serving: user_app, admin_app and migrate. The build context must be the repo root.
docker build --platform linux/amd64 -f serving/Dockerfile -t $REPO/serving:v1 .
docker push $REPO/serving:v1

# dashboard
gcloud builds submit web --tag $REPO/web:v1

# model server (~15 min: downloads the weights and smoke-tests every model)
gcloud builds submit cloud/model_server --machine-type=e2-highcpu-8 --tag $REPO/model-server:v1
cd infra
```

### 4. Database, secrets and migrations first
The apps check the schema at startup and exit if the tables are missing, so the
migrate job has to run **before** the app services are created.
```bash
terraform apply -target=google_cloud_run_v2_job.migrate     # Cloud SQL takes ~10-15 min
gcloud run jobs execute sentinel-migrate --region $REGION --wait
```

### 5. Everything else
```bash
terraform apply
terraform output service_urls      # model server
terraform output serving_urls      # web, user_app
```

### 6. First admin (one-off job)
Admin creation is deliberately not available over HTTP.
```bash
read -rs ADMIN_PW && printf '%s' "$ADMIN_PW" | \
  gcloud secrets create sentinel-admin-password --data-file=-
gcloud secrets add-iam-policy-binding sentinel-admin-password \
  --member=serviceAccount:sentinel-serving@$PROJECT.iam.gserviceaccount.com \
  --role=roles/secretmanager.secretAccessor

gcloud run jobs create sentinel-create-admin --region $REGION \
  --image $REPO/serving:v1 \
  --service-account sentinel-serving@$PROJECT.iam.gserviceaccount.com \
  --set-cloudsql-instances "$(terraform output -raw cloud_sql_connection_name)" \
  --set-secrets DATABASE_URL=sentinel-database-url:latest,ADMIN_PASSWORD=sentinel-admin-password:latest \
  --command python --args=-m,serving.create_admin,admin,admin@example.com
gcloud run jobs execute sentinel-create-admin --region $REGION --wait

# clean up: the password should not stay in Secret Manager
gcloud run jobs delete sentinel-create-admin --region $REGION --quiet
gcloud secrets delete sentinel-admin-password --quiet
```

### 7. Check it works
```bash
USER_APP=$(terraform output -json serving_urls | python -c 'import json,sys; print(json.load(sys.stdin)["user_app"])')
curl $USER_APP/health                                    # {"status":"healthy",...}
# open the web URL, sign up, sign in, try /preprocess

# admin app: private, reached through an authenticated local proxy
gcloud run services proxy sentinel-admin-app --region $REGION --port 8002
# then open http://localhost:8002/docs and log in with /auth/admin-login

# model server
curl -H "X-API-Key: $KEY" https://sentinel-vision-....run.app/v1/models
```

### 8. Optional: TCN weights
See [`cloud/model_server/README.md`](../cloud/model_server/README.md#tcn-models).
Until you upload checkpoints the TCN endpoints return `503`.

### Updating
- **New code:** build and push a new tag (`:v2`), change it in `terraform.tfvars`, `terraform apply`.
- **Schema change:** after pushing, `terraform apply -target=google_cloud_run_v2_job.migrate`,
  run the job, then `terraform apply`. This keeps old revisions off a schema they don't know.
- **New API key / revoke:** edit `api_key_hashes`, `terraform apply` (rolls a new revision).

### Tearing down
`sentinel-pg` has `deletion_protection = true`, so `terraform destroy` stops at it.
Set it to `false` and apply first, and only if you mean to lose the data (backups
are deleted with the instance).

### Known limits of this deployment
- Every service is reachable on its `*.run.app` URL (`INGRESS_TRAFFIC_ALL`). There
  is no load balancer, WAF or custom domain yet.
- In the cloud the dashboard's vision panel is offline (`vision_api_url` is empty):
  the vision module runs on site, not in the cloud.
- The dashboard's admin link points to `http://localhost:8002/docs`, so it only works
  on a machine running the proxy from step 7.
- Capacity: user-app 3 instances x 20 requests, admin-app 1 x 20, web 2 x 80,
  model services 3 (timeseries 2) x 4.

---

## Equivalent services on AWS and Azure

| Role in Sentinel | GCP (this repo) | AWS | Azure |
|---|---|---|---|
| Containers that scale to zero (apps, dashboard, pre-staging models) | Cloud Run services | ECS on Fargate behind an ALB (App Runner is simpler but cannot scale to zero or serve gRPC streams) | **Azure Container Apps** (closest match) |
| One-off jobs (migrate, create admin) | Cloud Run jobs | ECS `run-task` on Fargate | Container Apps jobs |
| PostgreSQL | Cloud SQL | RDS for PostgreSQL (or Aurora Serverless v2) | Azure Database for PostgreSQL – Flexible Server |
| Secrets | Secret Manager | Secrets Manager | Key Vault |
| Image registry | Artifact Registry | ECR | Azure Container Registry |
| Remote image build | Cloud Build | CodeBuild | ACR Tasks (`az acr build`) |
| Object storage (TCN weights) | Cloud Storage, mounted as a volume | S3 (Fargate can't mount S3: download at startup or use EFS) | Blob Storage (Container Apps mount Azure Files, not Blob) |
| Runtime identity | Service accounts | IAM task roles | Managed identities |
| Private admin app | IAM-only invoker + `gcloud run services proxy` | Private subnet + SSM port forwarding or VPN, or ALB with OIDC auth | Internal-only ingress + VPN/Bastion, or Easy Auth (Entra ID) |
| GPU models (target) | GKE + GPU node pool | EKS + GPU node group (g5/g6) | AKS + GPU node pool (NC-series) |
| Internal gRPC routing by header | GKE Gateway + GRPCRoute | AWS Load Balancer Controller / Gateway API on EKS | Application Gateway for Containers on AKS |
| WAF / certificates | Cloud Armor / Certificate Manager | AWS WAF / ACM | Azure WAF (Front Door or App Gateway) / Key Vault certificates |
| Detection events | Pub/Sub | SNS + SQS, or Kinesis | Event Hubs or Service Bus |
| Analytics | BigQuery | Athena on S3, or Redshift | Fabric / Synapse, or Azure Data Explorer |
| Live dashboard store | Firestore | DynamoDB | Cosmos DB |
| Model registry | Vertex AI Model Registry | SageMaker Model Registry | Azure ML registry |
| Infrastructure as code | Terraform `google` provider | Terraform `aws` provider | Terraform `azurerm` provider |

### Code changes needed off GCP
- **`DATABASE_URL`**: GCP uses the Cloud SQL socket (`?host=/cloudsql/...`). On
  AWS and Azure use TCP with TLS: `postgresql+psycopg://USER:PW@HOST:5432/sentinel?sslmode=require`.
- **TCN weights**: the model server reads `TCN_WEIGHTS_DIR` from a mounted volume.
  Use EFS (AWS) or Azure Files, or add a download step at startup.
- **`PORT`**: the images read `PORT` (Cloud Run sets 8080). Set the container port
  to 8080 in the task definition / container app.
- Nothing else in the application code is GCP-specific.

## AWS (equivalent steps, not in this repo)

1. **Network:** a VPC with public and private subnets in 2 AZs; NAT gateway for image pulls.
2. **Registry:** create 3 ECR repositories; `aws ecr get-login-password | docker login ...`;
   build and push `serving`, `web`, `model-server` (same `docker build` commands as GCP step 3).
3. **Secrets:** in Secrets Manager create the database password, `USER_JWT_SECRET`,
   `ADMIN_JWT_SECRET` (different values, >= 32 chars) and `API_KEY_HASHES`.
4. **Database:** RDS for PostgreSQL 16 in the private subnets, not publicly
   accessible, encrypted, automated backups on; security group allows 5432 from the
   ECS tasks only. Store the full `DATABASE_URL` (TCP, `sslmode=require`) as a secret.
5. **Cluster and roles:** an ECS cluster (Fargate); a task execution role that can
   read the secrets and pull from ECR; task roles per app.
6. **Migrations:** register a task definition for the serving image with command
   `python -m serving.migrate`; `aws ecs run-task` it in the private subnets and wait for exit 0.
7. **Services:** task definitions and ECS services for `user-app` (APP=user_app),
   `admin-app` (APP=admin_app), `web`, and one per model group (`MODEL_GROUP`);
   1 vCPU / 2 GB for the apps (Fargate's smallest 1-vCPU size), 2 vCPU / 4 GB for models.
   Target-tracking autoscaling with the same maximums as GCP.
8. **Load balancer:** a public ALB with an ACM certificate on your domain; path or host
   rules to `web`, `user-app` and the model services. Health checks on `/health` and `/healthz`.
   Optionally attach AWS WAF.
9. **Admin app:** no public listener. Reach it with SSM port forwarding or a VPN,
   or put it behind an ALB rule with OIDC authentication.
10. **First admin:** `aws ecs run-task` with command
    `python -m serving.create_admin admin admin@example.com` and `ADMIN_PASSWORD` from
    a temporary secret; delete the secret afterwards.
11. **Later (target architecture):** EKS with a GPU node group for the models and
    detectors; ingest on Fargate behind an ALB (gRPC needs HTTP/2 target groups).

Fargate has no scale-to-zero: each running service costs money even when idle.

## Azure (equivalent steps, not in this repo)

1. **Resource group and registry:** `az group create`; `az acr create`; build with
   `az acr build -t serving:v1 -f serving/Dockerfile .` (and `web`, `model-server`).
2. **Key Vault:** create it and add the database URL, `USER_JWT_SECRET`,
   `ADMIN_JWT_SECRET` and `API_KEY_HASHES`.
3. **Database:** Azure Database for PostgreSQL Flexible Server 16, private access
   (VNet integration) or public access limited to the Container Apps environment;
   TLS required; backups on.
4. **Environment:** a Container Apps environment in a VNet; a user-assigned managed
   identity with `AcrPull` and Key Vault secret access.
5. **Migrations:** a Container Apps job with the serving image and command
   `python -m serving.migrate`; `az containerapp job start` and check it succeeds.
6. **Apps:** container apps for `user-app`, `web` and each model group (external
   ingress, target port 8080, min replicas 0, same max replicas as GCP); secrets
   referenced from Key Vault.
7. **Admin app:** internal-only ingress; reach it over VPN/Bastion, or enable
   built-in authentication (Easy Auth) with Entra ID.
8. **First admin:** a one-off Container Apps job running `serving.create_admin`
   with `ADMIN_PASSWORD` from a temporary Key Vault secret.
9. **Custom domain and WAF:** managed certificates on Container Apps, or Front Door with WAF.
10. **Later (target architecture):** AKS with a GPU node pool for the models and
    detectors; ingest on Container Apps (HTTP/2 transport for gRPC).

Container Apps is the closest match to Cloud Run: scale to zero, revisions, jobs
and gRPC are all supported, so this design moves with the least change.
