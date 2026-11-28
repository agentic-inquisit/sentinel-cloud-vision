"""gRPC ingest + inference services, tested over real gRPC with the real detectors.

Needs the streaming dependencies (streaming/requirements-*.txt plus CPU torch).
First run downloads the FasterRCNN and YOLOv8n weights.
    python -m pytest tests/test_streaming.py -v
"""

import asyncio
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import timedelta
from pathlib import Path

import grpc
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
os.environ.setdefault("MODEL_DIR", str(Path.home() / ".cache" / "sentinel-models"))
Path(os.environ["MODEL_DIR"]).mkdir(parents=True, exist_ok=True)

import streaming  # noqa: E402,F401
from grpc_health.v1 import health_pb2, health_pb2_grpc  # noqa: E402
from sentinel.v1 import inference_pb2, inference_pb2_grpc, ingest_pb2, ingest_pb2_grpc  # noqa: E402
from streaming import devices, inference_server, ingest_server  # noqa: E402
from streaming.routing import HEADER_DEVICE_CLASS, HEADER_MODEL, HEADER_VERSION  # noqa: E402

SECRET = "s" * 48
BUS_JPG = (Path(__import__("ultralytics").__file__).parent / "assets" / "bus.jpg").read_bytes()


# grpc.aio supports one event loop per process, as in production: every test
# server runs on this single loop thread; test clients use the sync API.
_LOOP = asyncio.new_event_loop()
threading.Thread(target=_LOOP.run_forever, daemon=True).start()


class AioServer:
    def __init__(self, factory):
        self.server, self.port = asyncio.run_coroutine_threadsafe(factory(), _LOOP).result(timeout=600)
        self.address = f"localhost:{self.port}"

    def stop(self):
        asyncio.run_coroutine_threadsafe(self.server.stop(0), _LOOP).result(timeout=10)


@pytest.fixture(scope="session")
def detectors():
    servers = {v: AioServer(lambda v=v: inference_server.create_server(v, 0, "localhost")) for v in ("v1", "v2")}
    yield servers
    for s in servers.values():
        s.stop()


def make_ingest(target, **overrides):
    settings = ingest_server.Settings(jwt_secret=SECRET, inference_target=target, **overrides)
    return AioServer(lambda: ingest_server.create_server(settings, 0, "localhost"))


@pytest.fixture(scope="session")
def ingest(detectors):
    server = make_ingest(detectors["v2"].address, max_fps=5)
    yield server
    server.stop()


def token(device_class="camera", secret=SECRET, ttl=timedelta(hours=1)):
    return devices.issue(secret, "cam-001", device_class, "tenant-a", ttl)


def auth(tok):
    return (("authorization", f"Bearer {tok}"),)


def inference_stub(server):
    return inference_pb2_grpc.InferenceStub(grpc.insecure_channel(server.address))


def ingest_stub(server):
    return ingest_pb2_grpc.IngestStub(grpc.insecure_channel(server.address))


def labels(objects):
    return [o.label for o in objects]


# --------------------------------------------------------------------------- #
# Contracts
# --------------------------------------------------------------------------- #

def test_generated_stubs_match_protos():
    with tempfile.TemporaryDirectory() as out:
        subprocess.run([sys.executable, "-m", "grpc_tools.protoc", "-I", "proto",
                        f"--python_out={out}", f"--pyi_out={out}", f"--grpc_python_out={out}",
                        "proto/sentinel/v1/inference.proto", "proto/sentinel/v1/ingest.proto"],
                       cwd=REPO, check=True)
        fresh = {p.relative_to(out): p.read_text() for p in Path(out).rglob("*_pb2*.py*")}
    committed = {p.relative_to(REPO / "streaming" / "gen"): p.read_text()
                 for p in (REPO / "streaming" / "gen").rglob("*_pb2*.py*") if "__pycache__" not in p.parts}
    assert fresh == committed, "streaming/gen is stale: run streaming/gen_protos.sh"


# --------------------------------------------------------------------------- #
# Detectors (one backend per version)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("version,backend", [("v1", "fasterrcnn_resnet50_fpn"), ("v2", "yolov8n")])
def test_detector_finds_bus_and_people(detectors, version, backend):
    sent = ((HEADER_MODEL, "detector"), (HEADER_DEVICE_CLASS, "camera"), (HEADER_VERSION, version))
    r = inference_stub(detectors[version]).Detect(inference_pb2.DetectRequest(jpeg=BUS_JPG), metadata=sent)
    found = labels(r.objects)
    assert "bus" in found and found.count("person") >= 3, found
    assert (r.served_by.model, r.served_by.version, r.served_by.backend) == ("detector", version, backend)
    assert dict(r.served_by.routing_headers_seen) == dict(sent)
    assert (r.image_width, r.image_height) == (810, 1080)
    for o in r.objects:
        assert 0 <= o.box.x1 < o.box.x2 <= 810 and 0 <= o.box.y1 < o.box.y2 <= 1080 and o.score >= 0.5


def test_detector_min_score_filters(detectors):
    r = inference_stub(detectors["v1"]).Detect(inference_pb2.DetectRequest(jpeg=BUS_JPG, min_score=0.95))
    assert all(o.score >= 0.95 for o in r.objects)


def test_detector_health_serving(detectors):
    for server in detectors.values():
        stub = health_pb2_grpc.HealthStub(grpc.insecure_channel(server.address))
        for name in ("", "sentinel.v1.Inference"):
            assert stub.Check(health_pb2.HealthCheckRequest(service=name)).status == health_pb2.HealthCheckResponse.SERVING


def test_detector_rejects_undecodable_image(detectors):
    with pytest.raises(grpc.RpcError) as e:
        inference_stub(detectors["v2"]).Detect(inference_pb2.DetectRequest(jpeg=b"\xff\xd8\xffnot really"))
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_unknown_model_version_refuses_to_load():
    with pytest.raises(ValueError):
        inference_server.Detector("v9")


# --------------------------------------------------------------------------- #
# Ingest: auth
# --------------------------------------------------------------------------- #

def test_ingest_refuses_to_start_without_secret(monkeypatch):
    monkeypatch.setenv("INFERENCE_TARGET", "localhost:1")
    monkeypatch.setenv("INGEST_JWT_SECRET", "short")
    with pytest.raises(RuntimeError):
        ingest_server.Settings.from_env()


@pytest.mark.parametrize("metadata", [
    (),
    (("authorization", "Bearer not-a-jwt"),),
    auth(devices.issue("x" * 48, "cam", "camera", "t")), 
    auth(devices.issue(SECRET, "cam", "camera", "t", timedelta(seconds=-5))),  
])
def test_ingest_rejects_bad_tokens(ingest, metadata):
    with pytest.raises(grpc.RpcError) as e:
        ingest_stub(ingest).SubmitImage(ingest_pb2.Image(jpeg=BUS_JPG), metadata=metadata)
    assert e.value.code() == grpc.StatusCode.UNAUTHENTICATED


def test_serving_app_tokens_are_not_device_tokens():
    from serving.common import RoleEnum, TokenService
    user_token = TokenService(SECRET, 5).issue("alice", RoleEnum.USER).access_token
    with pytest.raises(devices.InvalidDeviceToken):
        devices.verify(SECRET, user_token)  


def test_device_token_cli(monkeypatch, capsys):
    monkeypatch.setenv("INGEST_JWT_SECRET", SECRET)
    assert devices.main(["edge-7", "edge-agent", "tenant-b"]) == 0
    d = devices.verify(SECRET, capsys.readouterr().out.strip())
    assert (d.device_id, d.device_class, d.tenant) == ("edge-7", "edge-agent", "tenant-b")
    assert devices.main(["x", "drone", "t"]) == 1


# --------------------------------------------------------------------------- #
# Ingest: routing headers
# --------------------------------------------------------------------------- #

def test_ingest_sets_routing_headers_from_token(ingest):
    r = ingest_stub(ingest).SubmitImage(ingest_pb2.Image(jpeg=BUS_JPG), metadata=auth(token("mobile")))
    assert "bus" in labels(r.objects)
    assert dict(r.served_by.routing_headers_seen) == {HEADER_MODEL: "detector", HEADER_DEVICE_CLASS: "mobile"}


def test_ingest_ignores_spoofed_routing_headers(ingest):
    spoofed = auth(token("mobile")) + ((HEADER_DEVICE_CLASS, "camera"), (HEADER_MODEL, "something-else"))
    r = ingest_stub(ingest).SubmitImage(ingest_pb2.Image(jpeg=BUS_JPG), metadata=spoofed)
    assert dict(r.served_by.routing_headers_seen) == {HEADER_MODEL: "detector", HEADER_DEVICE_CLASS: "mobile"}


def test_ingest_forwards_valid_version_pin(ingest):
    md = auth(token("camera")) + ((HEADER_VERSION, "v1"),)
    r = ingest_stub(ingest).SubmitImage(ingest_pb2.Image(jpeg=BUS_JPG), metadata=md)
    assert dict(r.served_by.routing_headers_seen)[HEADER_VERSION] == "v1"


def test_ingest_rejects_unknown_version_pin(ingest):
    with pytest.raises(grpc.RpcError) as e:
        ingest_stub(ingest).SubmitImage(ingest_pb2.Image(jpeg=BUS_JPG),
                                        metadata=auth(token()) + ((HEADER_VERSION, "v9"),))
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


# --------------------------------------------------------------------------- #
# Ingest: frame validation
# --------------------------------------------------------------------------- #

def test_ingest_rejects_non_jpeg(ingest):
    with pytest.raises(grpc.RpcError) as e:
        ingest_stub(ingest).SubmitImage(ingest_pb2.Image(jpeg=b"\x89PNG\r\n\x1a\n"), metadata=auth(token()))
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_ingest_rejects_oversized_frame(detectors):
    small = make_ingest(detectors["v2"].address, max_frame_bytes=50_000)
    try:
        with pytest.raises(grpc.RpcError) as e:
            ingest_stub(small).SubmitImage(ingest_pb2.Image(jpeg=BUS_JPG), metadata=auth(token()))
        assert e.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
    finally:
        small.stop()


def test_ingest_reports_unavailable_backend():
    dead = make_ingest("localhost:1", inference_timeout_s=2)
    try:
        with pytest.raises(grpc.RpcError) as e:
            ingest_stub(dead).SubmitImage(ingest_pb2.Image(jpeg=BUS_JPG), metadata=auth(token()))
        assert e.value.code() == grpc.StatusCode.UNAVAILABLE
    finally:
        dead.stop()


# --------------------------------------------------------------------------- #
# Ingest: streaming and backpressure
# --------------------------------------------------------------------------- #

def frames(n, delay=0.0, jpeg=BUS_JPG):
    for seq in range(1, n + 1):
        yield ingest_pb2.Frame(stream_id="s1", seq=seq, capture_ts_us=seq, jpeg=jpeg)
        if delay:
            time.sleep(delay)


def test_stream_burst_keeps_newest_and_counts_drops(ingest):
    out = list(ingest_stub(ingest).StreamFrames(frames(30), metadata=auth(token())))
    assert 1 <= len(out) < 30
    assert out[-1].seq == 30, [d.seq for d in out]           # newest frame always gets through
    assert [d.seq for d in out] == sorted(d.seq for d in out)
    assert out[-1].frames_dropped == 30 - len(out)
    assert "bus" in labels(out[-1].objects)


def test_stream_rate_limited_to_max_fps(ingest):
    start = time.monotonic()
    out = list(ingest_stub(ingest).StreamFrames(frames(40, delay=0.05), metadata=auth(token())))
    elapsed = time.monotonic() - start
    assert len(out) <= elapsed * 5 + 1, (len(out), elapsed)
    assert len(out) >= 3
    gaps = [b.capture_ts_us - a.capture_ts_us for a, b in zip(out, out[1:])]
    assert all(g >= 1 for g in gaps)


def test_stream_aborts_on_invalid_frame(ingest):
    def bad():
        yield from frames(2)
        yield ingest_pb2.Frame(stream_id="s1", seq=3, jpeg=b"GIF89a")

    with pytest.raises(grpc.RpcError) as e:
        list(ingest_stub(ingest).StreamFrames(bad(), metadata=auth(token())))
    assert e.value.code() == grpc.StatusCode.INVALID_ARGUMENT


def test_stream_requires_auth(ingest):
    with pytest.raises(grpc.RpcError) as e:
        list(ingest_stub(ingest).StreamFrames(frames(1)))
    assert e.value.code() == grpc.StatusCode.UNAUTHENTICATED
