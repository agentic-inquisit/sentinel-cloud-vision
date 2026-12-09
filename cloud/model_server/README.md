# Sentinel model server

Hosts the dashboard's models behind API-key authentication. One image, deployed
as three services that each load one model group.

> **Pre-staging on Cloud Run.** In production the models run on GKE, and Cloud
> Run handles only ingest requests. Until the GKE cluster and manifests exist,
> `infra/main.tf` deploys the model server to Cloud Run as a pre-staging
> environment. The image doesn't change for GKE: it reads `PORT` and
> `MODEL_GROUP`, and only the TCN weights mount (a GCS volume on Cloud Run)
> has to be replaced.

| Service | Model | Endpoint | Source |
|---|---|---|---|
| `sentinel-vision` | `resnet18`, `resnet50` | `POST /v1/vision/classify` | torchvision, ImageNet-1k |
| | `yolov8` | `POST /v1/vision/detect` | Ultralytics YOLOv8n, COCO |
| `sentinel-nlp` | `siglip2` | `POST /v1/vision-text/match` | `google/siglip2-base-patch16-224` |
| | `bert` | `POST /v1/text/fill-mask` | `google-bert/bert-base-uncased` |
| `sentinel-timeseries` | `tcn-segmenter`, `tcn-sequence` | `POST /v1/timeseries/{model}` | your checkpoints |
| `gpt-2-summary` | `gpt-2`, `gpt-2-text` | `POST /v1/summary/{model}` | weights local |

Every service also serves `GET /v1/models` (status of all models) and
`GET /healthz` (public, no key). Interactive docs are at `/docs` on each service.

SigLIP 2 (Google, 2025) replaces ViL-BERT, whose weights are no longer maintained.

GPT-2 (`POST /v1/text/generate`) is disabled: its route in `app.py` and its entry
in `catalog.py` are commented out, so the image no longer downloads it.

## Deploy

Needs `gcloud` and Terraform >= 1.5, and a GCP project with billing enabled.

`infra/` deploys the model server (`main.tf`) and the serving stack
(`serving.tf`: `user-app`, `admin-app`, `web`, Cloud SQL and the `migrate` job)
together. A full `terraform apply` therefore also needs `serving_image`,
`web_image` and `admin_invokers` in `terraform.tfvars`. To deploy only the model
server, target its resources:
`terraform apply -target=google_cloud_run_v2_service.models -target=google_cloud_run_v2_service_iam_member.public`.

```bash
gcloud auth login && gcloud auth application-default login
cd infra
cp terraform.tfvars.example terraform.tfvars          # set project_id, region

# 1. API keys: one per client. Give the key to the client, put the hash in tfvars.
python ../cloud/model_server/keys.py

# 2. Create the registry first, then build the image with Cloud Build (~15 min,
#    downloads the weights and runs one inference per model during the build).
terraform init
terraform apply -target=google_project_service.apis -target=google_artifact_registry_repository.models
gcloud builds submit ../cloud/model_server --machine-type=e2-highcpu-8 \
  --tag "$(terraform output -raw image_repository)/model-server:v1"
#    set image = ".../model-server:v1" in terraform.tfvars

# 3. Deploy everything
terraform apply
terraform output service_urls
```

The first request to an idle service is a cold start: about 30–60 s while the
models load. Set `min_instances = 1` on a service in `terraform.tfvars` to keep
it warm (you then pay for that instance all the time).

## Access

Send the key in the `X-API-Key` header. Requests without a valid key get `401`.

```bash
VISION=https://sentinel-vision-xxxx.run.app   # from `terraform output service_urls`
NLP=https://sentinel-nlp-xxxx.run.app
KEY=scv_...

curl -H "X-API-Key: $KEY" $VISION/v1/models

curl -H "X-API-Key: $KEY" -F file=@photo.jpg -F model=resnet50 -F top_k=5 $VISION/v1/vision/classify
curl -H "X-API-Key: $KEY" -F file=@photo.jpg -F conf=0.3 $VISION/v1/vision/detect

curl -H "X-API-Key: $KEY" -F file=@photo.jpg -F labels="a bus" -F labels="a cat" $NLP/v1/vision-text/match
curl -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d '{"text": "Paris is the [MASK] of France."}' $NLP/v1/text/fill-mask
```

Calling a model on the wrong service returns `404` and names the right one.

### Managing keys

* **Add a client:** run `keys.py`, append the hash to `api_key_hashes`, `terraform apply`.
* **Revoke:** delete its hash and `terraform apply`. Each change rolls out a new
  revision, so old keys stop working once it is live.
* Never put a key in `web/index.html` or any other browser code: anyone can read
  it there. Call the models from a backend (for example `serving/user_app.py`).

### Limits

Images up to 10 MB (`MAX_UPLOAD_BYTES`); 1–32 labels of at most 100 characters
for `match`; BERT text up to 1000 characters with exactly one `[MASK]`; time
series up to 10 000 steps. Each service scales to at most
3 instances (2 for time-series) with 4 concurrent requests each, which caps cost.

## TCN models

There are no public pretrained TCN weights. Until you upload checkpoints, the
TCN endpoints return `503` and `/v1/models` shows them as `unavailable`.

```python
from tcn import TCN, save_tcn_checkpoint
model = TCN(in_channels=3, num_classes=4, mode="segmenter")  # or mode="sequence"
# ... train on your data; input shape is (batch, channels, time) ...
save_tcn_checkpoint(model, ["idle", "walk", "run", "fall"], "tcn-segmenter.pt",
                in_channels=3, num_classes=4, mode="segmenter")
```

```bash
gcloud storage cp tcn-segmenter.pt tcn-sequence.pt "$(terraform output -raw tcn_weights_bucket)"
gcloud run services update sentinel-timeseries --region us-central1 \
  --update-labels weights-updated="$(date +%s)"   # restart so the new weights load
```

Request body: `{"series": [[c1, c2, c3], ...]}`, one row per time step.

## Tests

```bash
cd cloud/model_server
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
pip install -r requirements.txt pytest httpx
python -m pytest tests -v
```

The tests load every model (about 3 GB downloaded into `~/.cache` the first
time) and check real predictions, e.g. YOLOv8 finds the bus and people in
Ultralytics' `bus.jpg` and BERT completes "Paris is the [MASK] of France." with
"capital". They train both TCNs on synthetic signals first.

Three tests still call the disabled GPT-2 route and fail until it is restored
or the tests are removed: `test_gpt2_greedy_is_deterministic`,
`test_generate_validates_input` and `test_missing_tcn_weights_is_503` (its
second half posts to `/v1/text/generate`).

## Notes

* **YOLOv8 is AGPL-3.0.** Offering it over a network obliges you to share the
  source of the service. This repo is public under GPL-3.0, so that is met as
  long as it stays public.
* Cloud Run is opened to `allUsers` at the IAM level so that API keys can work,
  and the app checks the key on every `/v1` route. If your organisation's policy
  blocks `allUsers` (domain-restricted sharing), the last `terraform apply` step fails.
