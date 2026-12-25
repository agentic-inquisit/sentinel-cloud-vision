# Sentinel Cloud Vision

> **Cloud vision platform for high-throughput inference on frame streams from remote devices over gRPC.** Cameras stream frames over gRPC to a Cloud Run ingest service; detection models run on GKE. A user app, an admin app and a dashboard sit on top, backed by Cloud SQL.

**[Project site](https://agentic-inquisit.github.io/sentinel-cloud-vision/)**: interactive experiment results and an ingest simulation.

<img width="250" height="357" alt="image" src="https://github.com/user-attachments/assets/33f79a13-39c6-4754-9a9f-059e638d4d95" />

### Recent update: experiments

**Inside the detector, stage by stage.** We ran a bean-leaf photo (the
[beans](https://huggingface.co/datasets/AI-Lab-Makerere/beans) dataset) through
the Faster R-CNN detector (ResNet-50 + FPN) one stage at a time and saved what
the image looks like at each step: input, backbone, FPN, region proposals,
RoI Align, box head and post-processing. The staged run produces exactly the
same 11 boxes as the normal one-call model.

![FPN stage: backbone maps C2–C5 (top), FPN outputs P2–P6 (middle), overlaid on the leaf (bottom)](experiments/results/frcnn_stages_beans_angular_leaf_spot_0/03_fpn.png)

*The Feature Pyramid Network (FPN) passes high-level meaning from the deepest
backbone layer (C5) back down to the detailed layers. C2 responds to texture
everywhere, while P2–P6 light up on the leaf itself. That is what lets the
detector find both small and large objects.*

**What it costs on a laptop CPU** (Intel i5-9300H, 4 threads):

| Input | Compute | Latency (median) | Memory |
|---|---|---|---|
| 500×500 photo (resized to 800×800) | 269 GFLOP | 2.19 s | 938 MiB peak |
| Largest input (1333×800) | 432 GFLOP | 3.68 s | 1.19 GiB peak |

The model has 41.8 M parameters (159 MiB of fp32 weights). Two thirds of the
compute goes to the backbone and FPN, which is why a GPU node pool serves
detection in the cloud.

**Fine-tuning in JAX/Flax.** An ImageNet-pretrained ResNet-18 was ported to
Flax and checked against the PyTorch original: logits match to within 7e-6.
Fine-tuned on 90 bean-leaf photos, it reaches **78% accuracy on the 128
held-out test images**, where guessing would give 33% across the 3 classes.
Each run is saved as a versioned checkpoint that can be promoted or rolled
back.

Code and outputs: [`experiments/`](experiments/)
([`frcnn_stages.py`](experiments/frcnn_stages.py),
[`jax_train.py`](experiments/jax_train.py), 
[frcnn_stages](experiments/results/frcnn_stages_beans_angular_leaf_spot_0/), 
[results](experiments/results/)).

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![JAX/Flax](https://img.shields.io/badge/JAX%2FFlax-0.4-purple)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-orange)
![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0-green)

---

## Progress

| Area | State |
|---|---|
| User app, admin app, Postgres schema and migrations | Built; runs locally with Docker Compose |
| Dashboard (`web/`) | Built; some buttons still need backend routes |
| Model server (`cloud/model_server/`) | Built; **pre-staging on Cloud Run** until the GKE cluster exists |
| gRPC ingest and detector services (`streaming/`, `proto/`) | Code, stubs and `streaming/Dockerfile` written; no GKE manifests yet |
| Terraform (`infra/`) | Model server, serving apps, Cloud SQL and secrets on Cloud Run. VPC and GKE cluster written, off by default and not deployed yet. No external Gateway |
| Vision-language model (`deploy/k8s/vlm/`) | Manifest and deployment steps written; not deployed or connected to the cameras yet |
| Experiments (`experiments/`) | Faster R-CNN stage visualiser and JAX/Flax fine-tuning (see above) |
| Camera edge agent and device enrolment | Not started |
| CI | Not started |
| Step-by-step image tensor transformations | visualize an image's state at each step during neural network inference |

**Target vs. today.** In production, Cloud Run handles only ingest requests and
the models run on a GKE GPU pool behind an internal Gateway. Until that cluster
is built, `infra/main.tf` deploys the model server to Cloud Run as a pre-staging
environment. The same image runs on GKE, but on CPU only until it gets GPU support.

### Optimization proposal: frame resolution

Detect on small frames and describe from full ones. The detectors shrink every
frame before they run (Faster R-CNN to a short side of 800 px, YOLOv8n to
640 px), and resolution drives cost: in the CPU benchmark above, 1333×800 needs
1.6× the compute and 1.7× the time of 800×800.

1. **Resize at the edge.** The edge agent resizes sub-stream frames to the
   detector's input size before sending. This means fewer bytes per gRPC
   message, faster decoding and more frames per second through ingest and the
   detectors. It also saves upload bandwidth, and the full-resolution main
   stream stays on site.
2. **Send crops to the vision-language model.** For keyframes with
   detections, the caption worker sends the detected regions, cropped from the
   full-resolution frame, instead of a shrunken whole frame. Small objects stay
   detailed, and a crop costs far fewer tokens: a 2560×1440 frame is about
   3,600 image tokens, 720p about 900.
3. **Cap the image size in vLLM.** A maximum image size in
   `deploy/k8s/vlm/vlm.yaml` bounds the cost of any single request.
4. **Keep captions off the stream path.** The vision-language model gets
   keyframes through Pub/Sub, so if captions run late, detections don't wait.
5. **Quantize the KV cache.** `--kv-cache-dtype=fp8` roughly doubles the
   tokens the cache holds on the L4, so more frames can be captioned at once.
6. **Choose the resolution from measurements.** Objects far from the camera
   can get too small to detect. Measure the detection rate by object size and
   the end-to-end frames per second at each candidate resolution, on site
   footage.

---

## Key features

● built · ◐ experiment · ○ planned

### Performance
- ◐ **Measured CPU cost of Faster R-CNN** (ResNet-50 + FPN): 269 GFLOP, 2.19 s
  median, 938 MiB peak for an 800×800 input on an i5-9300H (see above)
- ◐ **XLA-compiled training and serving** in JAX: `jax.jit` steps on fixed,
  padded batch shapes, so each step compiles once
- ○ GPU latency and throughput targets, to be measured on the GKE GPU pool

### Training
- ◐ **JAX/Flax ResNet-18 fine-tuning** from ImageNet weights: 78% on held-out
  bean-leaf images (33% chance)
- ◐ **Data parallel** across all local JAX devices; XLA inserts the gradient all-reduce
- ◐ **Versioned checkpoints** (msgpack, never overwritten) with promote and rollback
- ○ Training from the dashboard (the Train panel has no backend route yet)

### Inference
- ● **Object detection**: Faster R-CNN ResNet-50 + FPN (`edge/vision_module.py`,
  detector v1) and YOLOv8n (model server, detector v2)
- ● **Model server**: ResNet-18/50, YOLOv8n, SigLIP 2, BERT and TCN behind API keys
- ● **Input sources**: webcam and mobile WebSocket (`/mobile-stream`) on the vision module
- ● **Frame backpressure** in ingest: keeps only the newest frame per stream
- ○ RTSP camera input through the edge agent

### Deployment
- ● **Cloud Run**: user app, admin app, dashboard, migrate job; model server as pre-staging
- ● **Docker Compose** for the whole local stack
- ○ **GKE GPU pool** for the models, behind an internal Gateway with header routing
- ○ TFLite/ONNX export and quantization for mobile and edge devices

### Data pipeline
- ● **gRPC ingest** (`StreamFrames`, `SubmitImage`) replaces the earlier Kafka feed
- ● **Postgres** (Cloud SQL) for users, roles and the audit log
- ○ **Pub/Sub → BigQuery** for detections, Firestore for live dashboard events
  (replaces the earlier Spark batch path)

### Monitoring
- ● **Prometheus metrics** on the vision module and the admin app
- ● **System stats and audit log** in the admin app
- ○ `/metrics` on the user app and model server

---

![GCP deployment architecture: Cloud Run gRPC ingestion → VPC → GKE inference](assets/gcp-architecture.svg)

## Camera ingestion pipeline (target)

The gRPC contracts and both services are written (`proto/`, `streaming/`). The
edge agent and the GKE deployment are next.

```
Hikvision DS-2CD2043G2-I (4 MP, PoE)
   │ RTSP over the site LAN only (never exposed to the internet)
   │   main stream: rtsp://<user>:<pass>@<cam-ip>:554/Streaming/Channels/101
   │   sub-stream:  rtsp://<user>:<pass>@<cam-ip>:554/Streaming/Channels/102   ← used for inference
   ▼
Edge agent (small box or PC on site)                                   
   decode the sub-stream → sample N fps → motion filter → JPEG
   │ gRPC StreamFrames over TLS, device token; reconnects before 60 min
   ▼
Cloud Run: ingest  (streaming/ingest_server.py)                       
   auth, validate, backpressure, preprocess (downscale to model size)
   │ unary Detect + routing headers, over Direct VPC egress + an ID token
   ▼
GKE: internal Gateway ──► detector v1 (Faster R-CNN) / v2 (YOLOv8n)   
     (streaming/inference_server.py, GPU pool)                        
```

The ingest service sets the routing headers (`x-sentinel-model`,
`x-sentinel-model-version`, `x-sentinel-device-class`) itself and drops any that
a client sends; see `streaming/routing.py`.

---

## Quick start (local)

Needs Docker with Compose. Create `.env` in the repo root with:

```bash
POSTGRES_PASSWORD=...
USER_JWT_SECRET=...      # at least 32 characters
ADMIN_JWT_SECRET=...     # at least 32 characters, different from the user secret
```

```bash
docker compose up --build

# create the first admin (once)
ADMIN_PASSWORD=... docker compose run --rm -e ADMIN_PASSWORD admin-app \
    python -m serving.create_admin admin admin@example.com
```

| Service | URL | What it is |
|---|---|---|
| `web` | http://localhost | Dashboard (nginx) |
| `user-app` | http://localhost:8000/docs | Sign-up, login and user features |
| `admin-app` | http://127.0.0.1:8002/docs | Admin API, bound to localhost only |
| `vision-module` | http://localhost:8001 | Faster R-CNN detector (edge) |
| `prometheus` | http://localhost:9090 | Metrics |
| `postgres` | internal | Cloud SQL in the cloud; `migrate` runs once before the apps start |

---

## Architecture

| Component | Code | Image | Runs on |
|---|---|---|---|
| User app | `serving/user_app.py` | `serving/Dockerfile` (`APP=user_app`) | Cloud Run `user-app` |
| Admin app | `serving/admin_app.py` | `serving/Dockerfile` (`APP=admin_app`) | Cloud Run `admin-app` (private, IAM only) |
| DB migrations | `serving/migrate.py`, `migrations/` | `serving/Dockerfile` | Cloud Run job `sentinel-migrate` |
| Dashboard | `web/` | `web/Dockerfile` | Cloud Run `web` |
| Model server | `cloud/model_server/` | `cloud/model_server/Dockerfile` | Cloud Run per `MODEL_GROUP` (pre-staging) → GKE |
| Ingest | `streaming/ingest_server.py` | not built yet | Cloud Run |
| Detectors | `streaming/inference_server.py` | not built yet | GKE GPU pool |
| Vision module | `edge/vision_module.py` | `edge/Dockerfile` | Local / on-site only |
| Database | `models.py` | — | Cloud SQL Postgres `sentinel-pg` |

The user and admin apps share one image and sign tokens with separate secrets,
so a user token never works on the admin app.

---

## Project structure

```
sentinel-cloud-vision/
├── serving/              user_app, admin_app, create_admin, migrate, shared code (common.py)
├── migrations/           SQL schema
├── models.py             SQLAlchemy models
├── web/                  dashboard (nginx); config.js is written at container start
├── cloud/model_server/   model server: ResNet, YOLOv8, SigLIP 2, BERT, TCN (see its README)
├── streaming/            gRPC ingest and detector servers, routing contract, generated stubs (gen/)
├── proto/sentinel/v1/    ingest.proto, inference.proto
├── edge/                 vision_module (Faster R-CNN), preprocess
├── experiments/          Faster R-CNN stage visualiser, JAX/Flax fine-tuning, A/B and validation helpers
├── infra/                Terraform: Cloud Run services, Cloud SQL, Secret Manager, VPC, GKE
├── deploy/k8s/vlm/       vision-language model on GKE: manifest and steps
├── site/                 project site for GitHub Pages (static, no backend)
├── monitoring/           prometheus.yml
├── tests/                serving, streaming, JAX fine-tuning, vision module
└── docker-compose.yml    local stack
```

---

## API

### User app (`:8000`)
| Method | Path | Auth |
|---|---|---|
| `GET` | `/health` | public |
| `POST` | `/auth/signup`, `/auth/login` | public |
| `POST` | `/preprocess` | user token. Resizes and pads an image to 224×224 |
| `POST` | `/generate-video` | **Paused.** Commented out until a video model is hosted; hidden in the dashboard |

### Admin app (`:8002`)
| Method | Path | Auth |
|---|---|---|
| `GET` | `/health` | public |
| `POST` | `/auth/admin-login` | public |
| `GET` | `/users`, `/audit-log`, `/system-stats`, `/metrics` | admin token |
| `POST` | `/promote` | admin token |
| `DELETE` | `/users/{username}` | admin token |

Every admin action is written to the audit log.

### Model server
`/v1/vision/classify`, `/v1/vision/detect`, `/v1/vision-text/match`,
`/v1/text/fill-mask`, `/v1/timeseries/{model}`, with an API key in `X-API-Key`.
See [`cloud/model_server/README.md`](cloud/model_server/README.md).

### gRPC (`sentinel.v1`)
- `Ingest.StreamFrames` (bidirectional stream) and `Ingest.SubmitImage`
- `Inference.Detect` (internal, called by ingest only)

---

## Deploy to GCP

`infra/` holds the Terraform for the Cloud Run services, Cloud SQL, Secret
Manager and Artifact Registry. Copy `infra/terraform.tfvars.example` to
`terraform.tfvars` and fill it in, then follow the deploy steps in
[`infra/DEPLOY.md`](infra/DEPLOY.md). Run the `sentinel-migrate` job before the
full `terraform apply`: the apps don't start without their tables.

| Guide | Deploys |
|---|---|
| [`infra/DEPLOY.md`](infra/DEPLOY.md) | Apps, database and model server on Cloud Run |
| [`deploy/k8s/vlm/README.md`](deploy/k8s/vlm/README.md) | GKE cluster and the vision-language model on a GPU |

The admin app has no public access. Reach it with:

```bash
gcloud run services proxy sentinel-admin-app --region REGION --port 8002
```

---

## Tests

The first run downloads the model weights.

```bash
pytest tests/                    # serving, streaming, JAX fine-tuning, vision module
pytest cloud/model_server/tests  # model server (about 3 GB of weights)
```

`tests/test_jax_finetune.py` needs the packages in `experiments/requirements.txt`.

---

## Next

- [ ] GKE manifests for the detectors and the internal Gateway
- [ ] Deploy the GKE cluster; move the model server from Cloud Run pre-staging to GKE
- [ ] Edge agent and device simulator for the camera pipeline
- [ ] Device enrolment and mTLS for ingest
- [ ] Results path: Pub/Sub, BigQuery and live dashboard events
- [ ] Model checkpoints in GCS with a registry
- [ ] Dashboard calls to the models through a backend route
- [ ] CI for tests, `terraform validate` and image builds

---

## License

GPL-3.0. See [LICENSE](LICENSE).

The YOLOv8 model used by the model server and detector v2 is AGPL-3.0.
