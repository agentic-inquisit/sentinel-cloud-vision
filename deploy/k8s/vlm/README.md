# Deploy the vision-language model on GKE

Runs `Qwen/Qwen3-VL-4B-Instruct-FP8` with [vLLM](https://docs.vllm.ai) on one
NVIDIA L4 in the Sentinel GKE cluster. It answers questions about images over an
OpenAI-compatible HTTP API that is reachable only inside the cluster.

> **Status:** not yet deployed to a cluster. The Terraform and the manifest pass
> validation. Nothing in Sentinel calls the model yet: the worker that would send
> it camera keyframes isn't built.

| | |
|---|---|
| Weights | 6.0 GB, Apache-2.0, downloaded from Hugging Face at startup |
| Image | `vllm/vllm-openai:v0.34.0`, about 11 GB compressed |
| Node | `g2-standard-8` with one L4 (24 GB), from the `gpu-l4` pool |

## 1. Prerequisites

- `gcloud`, `kubectl`, `gke-gcloud-auth-plugin` and Terraform >= 1.5
- A GCP project with billing, set up as in steps 0 and 1 of
  [`infra/DEPLOY.md`](../../../infra/DEPLOY.md)
- Quota for one NVIDIA L4 GPU in your region. New projects often have none, and
  approval can take time
- The files from the GKE setup: `infra/network.tf` and `infra/gke.tf`

Add to `infra/terraform.tfvars`:

```hcl
enable_gke              = true
gke_authorized_networks = [{ name = "me", cidr = "YOUR_IP/32" }]
gpu_max_nodes           = 1   # add one for each detector that runs at the same time
```

**Costs start with the next step.** The cluster, one system node and NAT are
billed while they exist; the GPU node only while a pod uses it.

## 2. Create the cluster

From `infra/`:

```bash
terraform init
terraform validate
terraform apply \
  -target=google_container_node_pool.system \
  -target=google_container_node_pool.gpu \
  -target=google_project_iam_member.gke_nodes

gcloud container clusters get-credentials sentinel-gke --zone us-central1-a
kubectl get nodes
```

The targets create the cluster without the Cloud Run services. If those are
already deployed, run a plain `terraform apply`. No GPU node appears yet: the pool
starts at zero.

## 3. Create the namespace and API key

```bash
kubectl create namespace vlm
kubectl -n vlm create secret generic vlm-api-key \
  --from-literal=key="$(openssl rand -hex 32)"
```

This key protects your own server. It isn't a Hugging Face or OpenAI key.

## 4. Deploy

From the repo root:

```bash
kubectl apply -f deploy/k8s/vlm/vlm.yaml
kubectl -n vlm rollout status deploy/vlm --timeout=30m
```

The first start adds a GPU node, pulls the image and downloads the weights. To
follow it: `kubectl -n vlm logs deploy/vlm -f`

## 5. Test

In one terminal:

```bash
kubectl -n vlm port-forward svc/vlm 8080:80
```

In another, with any JPEG saved as `frame.jpg`:

```bash
KEY=$(kubectl -n vlm get secret vlm-api-key -o jsonpath='{.data.key}' | base64 -d)
IMG=$(base64 < frame.jpg | tr -d '\n')
cat > req.json <<JSON
{"model": "vlm", "max_tokens": 100, "messages": [{"role": "user", "content": [
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,$IMG"}},
  {"type": "text", "text": "Describe what is happening in one sentence."}]}]}
JSON
curl http://localhost:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d @req.json
```

The answer is in `choices[0].message.content`. The same request without the
`Authorization` header must return `401`.

## 6. Connect a client

Inside the cluster the address is `http://vlm.vlm.svc.cluster.local/v1`. A client
pod needs the label `sentinel/vlm-client: "true"` and the API key. The network
policy blocks other pods.

Secrets can't be read across namespaces, so run clients in `vlm` or copy the
secret to their namespace.

## 7. Stop

```bash
kubectl -n vlm scale deploy/vlm --replicas=0   # the GPU node is removed after a while
```

Use `--replicas=1` to start again. This doesn't stop the cluster, system node and
NAT charges. To delete the cluster and its network, set
`deletion_protection = false` in `infra/gke.tf`, then from `infra/`:

```bash
terraform apply -target=google_container_cluster.main
terraform destroy -target=google_compute_network.main   # review the plan first
```

## Troubleshooting

| Symptom | Check |
|---|---|
| Pod stays `Pending` | `kubectl -n vlm describe pod`: usually no L4 quota, no L4 capacity in the zone, or `gpu_max_nodes` is too low |
| `CreateContainerConfigError` | The `vlm-api-key` secret is missing from the `vlm` namespace |
| CUDA or driver error in the logs | This image uses CUDA 13, which needs NVIDIA driver R580 or newer. The node pool asks GKE for its latest driver; check what it installed |
| `libcuda.so` not found | Set `LD_LIBRARY_PATH=/usr/local/nvidia/lib64` in the manifest, where GKE mounts the driver |
| CUDA out of memory | Lower `--max-model-len` or `--max-num-seqs` |
| `kubectl` times out | Your IP has changed or isn't in `gke_authorized_networks` |
| `401` from the API | Wrong key. Restart the pod after changing the secret |

## Before production

- Keep the weights in your own bucket, so a restart doesn't depend on Hugging Face
- Run an evaluation on your own footage, and measure requests per second on the L4
- Don't raise alarms from descriptions alone: the model can describe things that
  aren't in the image
