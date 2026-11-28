"""Detector backend: one Deployment per model version, behind the internal Gateway.

    MODEL_VERSION=v1 python -m streaming.inference_server     # FasterRCNN ResNet50
    MODEL_VERSION=v2 python -m streaming.inference_server     # YOLOv8n
    python -m streaming.inference_server --download-weights   # image build step

Env: MODEL_VERSION (v1|v2), PORT (default 50051), MODEL_DIR (YOLO weights dir).
Serves sentinel.v1.Inference, the standard gRPC health service (used by the GKE
health check and the pods' grpc probes) and server reflection.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time
from pathlib import Path

import cv2
import grpc
import numpy as np
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection

import streaming  # noqa: F401  (puts generated stubs on sys.path)
from sentinel.v1 import inference_pb2, inference_pb2_grpc
from streaming.routing import MODEL, ROUTING_HEADERS, VERSIONS

log = logging.getLogger("inference")
REPO = Path(__file__).resolve().parents[1]
SERVICE_NAME = inference_pb2.DESCRIPTOR.services_by_name["Inference"].full_name
MAX_MESSAGE_BYTES = 4 * 1024 * 1024
DEFAULT_MIN_SCORE = 0.5


class Detector:
    """Wraps the repo's existing detectors behind one interface: BGR image -> objects."""

    def __init__(self, version: str):
        if version not in VERSIONS:
            raise ValueError(f"MODEL_VERSION must be one of {sorted(VERSIONS)}, got {version!r}")
        self.version, self.backend = version, VERSIONS[version]
        if version == "v1":
            sys.path.insert(0, str(REPO))
            from edge.vision_module import ObjectDetector

            # Low load threshold; requests filter by their own min_score.
            self._model = ObjectDetector(threshold=0.05)
        else:
            sys.path.insert(0, str(REPO / "cloud" / "model_server"))
            from catalog import YoloDetector

            self._model = YoloDetector(os.path.join(os.environ.get("MODEL_DIR", str(REPO)), "yolov8n.pt"))

    def detect(self, image_bgr: np.ndarray, min_score: float) -> list[tuple[str, float, list[float]]]:
        if self.version == "v1":
            found = self._model.get_labels(self._model.detect(image_bgr))
        else:
            found = [(d["label"], d["score"], d["box_xyxy"])
                     for d in self._model.predict(image_bgr, conf=min(min_score, 0.25))]
        return [(label, float(score), box) for label, score, box in found if score >= min_score]


class InferenceServicer(inference_pb2_grpc.InferenceServicer):
    def __init__(self, detector: Detector):
        self.detector = detector
        self._lock = asyncio.Lock()  # one inference at a time per pod; the LB spreads load

    async def Detect(self, request, context):
        image = await asyncio.to_thread(cv2.imdecode, np.frombuffer(request.jpeg, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "jpeg is not a decodable image")
        min_score = request.min_score or DEFAULT_MIN_SCORE
        seen = {k: v for k, v in context.invocation_metadata() if k in ROUTING_HEADERS}
        async with self._lock:
            start = time.perf_counter()
            objects = await asyncio.to_thread(self.detector.detect, image, min_score)
            elapsed_ms = (time.perf_counter() - start) * 1000
        log.info("request %s: %d objects in %.0f ms (headers %s)", request.request_id, len(objects), elapsed_ms, seen)
        height, width = image.shape[:2]

        def clamp(v: float, hi: int) -> float:  # model float maths can overshoot the edge slightly
            return min(max(v, 0.0), float(hi))

        return inference_pb2.DetectResponse(
            objects=[inference_pb2.DetectedObject(label=label, score=score, box=inference_pb2.Box(
                x1=clamp(box[0], width), y1=clamp(box[1], height), x2=clamp(box[2], width), y2=clamp(box[3], height)))
                for label, score, box in objects],
            served_by=inference_pb2.ServedBy(model=MODEL, version=self.detector.version,
                                             backend=self.detector.backend, routing_headers_seen=seen),
            inference_ms=elapsed_ms,
            image_height=height,
            image_width=width,
        )


async def create_server(version: str, port: int, host: str = "[::]") -> tuple[grpc.aio.Server, int]:
    """Load the model, then start serving. Returns the server and the bound port."""
    detector = await asyncio.to_thread(Detector, version)
    server = grpc.aio.server(options=[("grpc.max_receive_message_length", MAX_MESSAGE_BYTES + 64 * 1024)])
    inference_pb2_grpc.add_InferenceServicer_to_server(InferenceServicer(detector), server)

    health_servicer = health.aio.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    reflection.enable_server_reflection((SERVICE_NAME, health.SERVICE_NAME, reflection.SERVICE_NAME), server)

    bound = server.add_insecure_port(f"{host}:{port}")
    await server.start()
    for name in ("", SERVICE_NAME):
        await health_servicer.set(name, health_pb2.HealthCheckResponse.SERVING)
    log.info("detector %s (%s) serving on port %d", version, detector.backend, bound)
    return server, bound


def download_weights() -> None:
    """Image build step: load both detectors once and run them on a blank frame."""
    blank = np.full((224, 224, 3), 127, np.uint8)
    for version in VERSIONS:
        detector = Detector(version)
        print(f"{version}: {detector.backend} ok, {len(detector.detect(blank, 0.5))} objects on blank")


async def _serve() -> None:
    server, _ = await create_server(os.environ.get("MODEL_VERSION", "v1"), int(os.environ.get("PORT", "50051")))
    await server.wait_for_termination()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-weights", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    if args.download_weights:
        download_weights()
    else:
        asyncio.run(_serve())


if __name__ == "__main__":
    main()
