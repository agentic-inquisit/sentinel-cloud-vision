"""Ingest service: devices stream frames in, detections stream back.

    INGEST_JWT_SECRET=... INFERENCE_TARGET=host:port python -m streaming.ingest_server

Env:
  INGEST_JWT_SECRET    device-token key (>= 32 chars); refuses to start without it
  INFERENCE_TARGET     detector address, i.e. the internal Gateway (host:port)
  INFERENCE_TLS        "1" to use TLS to INFERENCE_TARGET (required through a Google LB)
  INFERENCE_TLS_CA     optional CA bundle file for that TLS connection
  MAX_FPS              frames forwarded per stream per second (default 5)
  MAX_FRAME_BYTES      per-frame limit (default 4 MiB)
  INFERENCE_TIMEOUT_S  per-frame deadline for the detector call (default 5)
  PORT                 listen port (default 50051)

Per frame it: authenticates the device, validates the frame, applies backpressure
(keeps only the newest unprocessed frame per stream; older ones are dropped and
counted), then calls Inference.Detect with routing headers built from the device
token. Clients cannot set the device class, and any routing header they send is
ignored.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

import grpc
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection

import streaming  
from sentinel.v1 import inference_pb2, inference_pb2_grpc, ingest_pb2, ingest_pb2_grpc
from streaming import devices
from streaming.routing import HEADER_VERSION, routing_metadata

log = logging.getLogger("ingest")
SERVICE_NAME = ingest_pb2.DESCRIPTOR.services_by_name["Ingest"].full_name
JPEG_MAGIC = b"\xff\xd8\xff"


@dataclass
class Settings:
    jwt_secret: str
    inference_target: str
    max_fps: float = 5.0
    max_frame_bytes: int = 4 * 1024 * 1024
    inference_timeout_s: float = 5.0
    inference_tls: bool = False
    inference_tls_ca: Optional[str] = None

    @classmethod
    def from_env(cls) -> "Settings":
        target = os.environ.get("INFERENCE_TARGET", "").strip()
        if not target:
            raise RuntimeError("INFERENCE_TARGET is not set")
        return cls(
            jwt_secret=devices.load_secret(),
            inference_target=target,
            max_fps=float(os.environ.get("MAX_FPS", "5")),
            max_frame_bytes=int(os.environ.get("MAX_FRAME_BYTES", str(4 * 1024 * 1024))),
            inference_timeout_s=float(os.environ.get("INFERENCE_TIMEOUT_S", "5")),
            inference_tls=os.environ.get("INFERENCE_TLS", "0") == "1",
            inference_tls_ca=os.environ.get("INFERENCE_TLS_CA") or None,
        )


class FrameError(Exception):
    def __init__(self, code: grpc.StatusCode, message: str):
        super().__init__(message)
        self.code = code


def validate_jpeg(data: bytes, max_bytes: int) -> None:
    if len(data) > max_bytes:
        raise FrameError(grpc.StatusCode.RESOURCE_EXHAUSTED, f"frame is {len(data)} bytes; limit is {max_bytes}")
    if not data.startswith(JPEG_MAGIC):
        raise FrameError(grpc.StatusCode.INVALID_ARGUMENT, "frame is not a JPEG")


@dataclass
class LatestFrame:
    """Holds at most one unprocessed frame per stream. A newer frame replaces it
    and the replaced one counts as dropped: real-time detection wants fresh frames."""

    max_bytes: int
    pending: Optional[tuple] = None          # (Frame, receive time)
    dropped: int = 0
    closed: bool = False
    error: Optional[FrameError] = None
    _event: asyncio.Event = field(default_factory=asyncio.Event)

    def _put(self, item: tuple) -> None:
        if self.pending is not None:
            self.dropped += 1
        self.pending = item
        self._event.set()

    async def fill_from(self, frames: AsyncIterator) -> None:
        try:
            async for frame in frames:
                validate_jpeg(frame.jpeg, self.max_bytes)
                self._put((frame, time.monotonic()))
        except FrameError as exc:
            self.error = exc
        finally:
            self.closed = True
            self._event.set()

    async def take(self) -> Optional[tuple]:
        while self.pending is None and not self.closed:
            self._event.clear()
            await self._event.wait()
        item, self.pending = self.pending, None
        return item

    def newest(self, current: tuple) -> tuple:
        """After waiting for the rate limit: switch to a newer frame if one arrived."""
        if self.pending is None:
            return current
        self.dropped += 1
        item, self.pending = self.pending, None
        return item


class IngestServicer(ingest_pb2_grpc.IngestServicer):
    def __init__(self, settings: Settings, channel: grpc.aio.Channel):
        self.settings = settings
        self.inference = inference_pb2_grpc.InferenceStub(channel)

    async def _authenticate(self, context) -> devices.Device:
        token = ""
        for key, value in context.invocation_metadata():
            if key == "authorization" and value.lower().startswith("bearer "):
                token = value[7:].strip()
        try:
            return devices.verify(self.settings.jwt_secret, token)
        except devices.InvalidDeviceToken:
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "missing or invalid device token")

    async def _routing(self, context, device: devices.Device) -> tuple:
        pin = next((v for k, v in context.invocation_metadata() if k == HEADER_VERSION), None)
        try:
            return routing_metadata(device.device_class, pin)  # rebuilt; client routing headers ignored
        except ValueError as exc:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

    async def _detect(self, jpeg: bytes, metadata: tuple, context) -> inference_pb2.DetectResponse:
        try:
            return await self.inference.Detect(
                inference_pb2.DetectRequest(jpeg=jpeg, request_id=uuid.uuid4().hex),
                metadata=metadata, timeout=self.settings.inference_timeout_s)
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.INVALID_ARGUMENT:
                await context.abort(grpc.StatusCode.INVALID_ARGUMENT, exc.details())
            log.warning("inference call failed: %s %s", exc.code().name, exc.details())
            await context.abort(grpc.StatusCode.UNAVAILABLE, "inference unavailable; retry with backoff")

    async def SubmitImage(self, request, context):
        received = time.monotonic()
        device = await self._authenticate(context)
        metadata = await self._routing(context, device)
        try:
            validate_jpeg(request.jpeg, self.settings.max_frame_bytes)
        except FrameError as exc:
            await context.abort(exc.code, str(exc))
        result = await self._detect(request.jpeg, metadata, context)
        return ingest_pb2.DetectionResult(objects=result.objects, served_by=result.served_by,
                                          latency_ms=(time.monotonic() - received) * 1000)

    async def StreamFrames(self, request_iterator, context):
        device = await self._authenticate(context)
        metadata = await self._routing(context, device)
        slot = LatestFrame(self.settings.max_frame_bytes)
        reader = asyncio.create_task(slot.fill_from(request_iterator))
        interval = 1.0 / self.settings.max_fps
        next_allowed = 0.0
        log.info("stream opened: device=%s class=%s tenant=%s", device.device_id, device.device_class, device.tenant)
        try:
            while True:
                item = await slot.take()
                if slot.error:
                    await context.abort(slot.error.code, str(slot.error))
                if item is None:
                    return
                wait = next_allowed - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                    item = slot.newest(item)
                    if slot.error:
                        await context.abort(slot.error.code, str(slot.error))
                next_allowed = time.monotonic() + interval
                frame, received = item
                result = await self._detect(frame.jpeg, metadata, context)
                yield ingest_pb2.Detection(
                    stream_id=frame.stream_id, seq=frame.seq, capture_ts_us=frame.capture_ts_us,
                    objects=result.objects, served_by=result.served_by, frames_dropped=slot.dropped,
                    latency_ms=(time.monotonic() - received) * 1000)
        finally:
            reader.cancel()
            log.info("stream closed: device=%s dropped=%d", device.device_id, slot.dropped)


def inference_channel(settings: Settings) -> grpc.aio.Channel:
    if settings.inference_tls:
        root = open(settings.inference_tls_ca, "rb").read() if settings.inference_tls_ca else None
        return grpc.aio.secure_channel(settings.inference_target, grpc.ssl_channel_credentials(root))
    return grpc.aio.insecure_channel(settings.inference_target)


async def create_server(settings: Settings, port: int, host: str = "[::]") -> tuple[grpc.aio.Server, int]:
    server = grpc.aio.server(options=[("grpc.max_receive_message_length", settings.max_frame_bytes + 64 * 1024)])
    ingest_pb2_grpc.add_IngestServicer_to_server(IngestServicer(settings, inference_channel(settings)), server)
    health_servicer = health.aio.HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)
    reflection.enable_server_reflection((SERVICE_NAME, health.SERVICE_NAME, reflection.SERVICE_NAME), server)
    bound = server.add_insecure_port(f"{host}:{port}")  # TLS terminates at the external Gateway
    await server.start()
    for name in ("", SERVICE_NAME):
        await health_servicer.set(name, health_pb2.HealthCheckResponse.SERVING)
    log.info("ingest serving on port %d -> inference at %s", bound, settings.inference_target)
    return server, bound


async def _serve() -> None:
    server, _ = await create_server(Settings.from_env(), int(os.environ.get("PORT", "50051")))
    await server.wait_for_termination()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(_serve())


if __name__ == "__main__":
    main()
