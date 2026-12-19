# gRPC streaming services. Two targets; build from the repo root:
#
#   docker build -f streaming/Dockerfile --target ingest    -t sentinel-ingest .
#   docker build -f streaming/Dockerfile --target inference -t sentinel-inference .
#
# ingest     Cloud Run. Needs INGEST_JWT_SECRET and INFERENCE_TARGET.
# inference  GKE GPU pool. MODEL_VERSION=v1 (Faster R-CNN) | v2 (YOLOv8n); the
#            image holds both. For a CPU-only image add:
#              --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu
#
# PORT sets the gRPC port in both (default 50051; Cloud Run sets its own).

FROM python:3.11-slim-bookworm AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=50051

WORKDIR /app
RUN useradd --uid 10001 --no-create-home app


# --- Inference: detectors v1 and v2 --------------------------------------------
FROM base AS inference

ARG TORCH_INDEX=https://download.pytorch.org/whl/cu124

ENV MODEL_VERSION=v1 \
    MODEL_DIR=/models \
    TORCH_HOME=/models/torch \
    YOLO_CONFIG_DIR=/tmp/ultralytics

# libGL / glib are needed by opencv-python (pulled in by ultralytics)
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --index-url ${TORCH_INDEX} torch==2.5.1 torchvision==0.20.1
COPY streaming/requirements-inference.txt streaming/
RUN pip install -r streaming/requirements-inference.txt

COPY edge/__init__.py edge/vision_module.py edge/
COPY cloud/model_server/catalog.py cloud/model_server/
COPY streaming/__init__.py streaming/routing.py streaming/inference_server.py streaming/
COPY streaming/gen/ streaming/gen/

RUN mkdir /models && chown app /models
USER app

# Bake both detectors' weights into the image and run each once, so a broken
# model fails the build instead of the deploy.
RUN python -m streaming.inference_server --download-weights

EXPOSE 50051
CMD ["python", "-m", "streaming.inference_server"]


# --- Ingest: no model libraries ------------------------------------------------
FROM base AS ingest

COPY streaming/requirements-ingest.txt streaming/
RUN pip install -r streaming/requirements-ingest.txt

COPY streaming/__init__.py streaming/routing.py streaming/devices.py streaming/ingest_server.py streaming/
COPY streaming/gen/ streaming/gen/

USER app

EXPOSE 50051
CMD ["python", "-m", "streaming.ingest_server"]
