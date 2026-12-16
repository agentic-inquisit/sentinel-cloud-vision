"""End-to-end tests for the model server.

First run downloads ~3 GB of weights into ~/.cache. Run from cloud/model_server:
    python -m pytest tests -v

The session fixture trains both TCNs on synthetic signals, saves checkpoints
with save_tcn_checkpoint(), and the server loads them as it would from the bucket.
"""

import os
import sys
from pathlib import Path

import pytest

CACHE = Path(os.environ.get("SENTINEL_TEST_CACHE", Path.home() / ".cache" / "sentinel-models"))
CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MODEL_DIR", str(CACHE))  # yolov8n.pt lands here
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

import catalog  # noqa: E402
from app import create_app  # noqa: E402
from auth import hash_key, parse_key_hashes  # noqa: E402
from catalog import ModelCatalog  # noqa: E402
from tcn import TCN, save_tcn_checkpoint  # noqa: E402

KEY = "scv_" + os.urandom(16).hex()
HEADERS = {"X-API-Key": KEY}
BUS_JPG = Path(__import__("ultralytics").__file__).parent / "assets" / "bus.jpg"


# --------------------------------------------------------------------------- #
# TCN training data
# --------------------------------------------------------------------------- #

def _segment_batch(n=64, t=200):
    """Label each step 'high' when the noisy square wave is above 0."""
    period = torch.randint(20, 60, (n, 1)).float()
    steps = torch.arange(t).float().unsqueeze(0)
    clean = torch.sign(torch.sin(2 * torch.pi * steps / period + torch.rand(n, 1) * 6.28))
    x = (clean + 0.3 * torch.randn(n, t)).unsqueeze(1)
    return x, (clean > 0).long()


def _sequence_batch(n=64, t=100):
    """Label a sequence 'rising' if it trends up, else 'falling'."""
    slope = torch.where(torch.rand(n, 1) > 0.5, 1.0, -1.0)
    x = (slope * torch.linspace(0, 1, t).unsqueeze(0) + 0.1 * torch.randn(n, t)).unsqueeze(1)
    return x, (slope.squeeze(1) > 0).long()


def _train(mode, batch_fn, steps=300):
    torch.manual_seed(0)
    config = dict(in_channels=1, num_classes=2, channels=(16, 16, 16, 16), kernel_size=3,
                  dropout=0.0, mode=mode)
    model = TCN(**config)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(steps):
        x, y = batch_fn()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model, config


@pytest.fixture(scope="session")
def tcn_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("tcn-weights")
    for name, mode, fn, labels in [
        ("tcn-segmenter", "segmenter", _segment_batch, ["low", "high"]),
        ("tcn-sequence", "sequence", _sequence_batch, ["falling", "rising"]),
    ]:
        model, config = _train(mode, fn)
        save_tcn_checkpoint(model, labels, str(d / f"{name}.pt"), **config)
    return d


@pytest.fixture(scope="session")
def client(tcn_dir):
    mp = pytest.MonkeyPatch()
    mp.setattr(catalog, "TCN_WEIGHTS_DIR", str(tcn_dir))
    app = create_app(ModelCatalog.for_group("all"), frozenset({hash_key(KEY)}))
    with TestClient(app) as c:  # lifespan loads every model
        yield c
    mp.undo()


def upload(path=BUS_JPG):
    return {"file": (path.name, path.read_bytes(), "image/jpeg")}


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #

def test_healthz_is_public_and_all_models_loaded(client):
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["ready"] == sorted(s.name for s in catalog.SPECS)


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_bad_keys_rejected(client, headers):
    r = client.get("/v1/models", headers=headers)
    assert r.status_code == 401 and r.headers["www-authenticate"] == "ApiKey"


def test_every_v1_route_requires_key(client):
    for route in client.app.routes:
        if getattr(route, "path", "").startswith("/v1"):
            for method in route.methods:
                path = route.path.replace("{model}", "tcn-segmenter")
                assert client.request(method, path).status_code == 401, path


@pytest.mark.parametrize("raw", [None, "", " , ", "not-a-hash", KEY])
def test_server_refuses_to_start_without_valid_hashes(raw):
    with pytest.raises(RuntimeError):
        parse_key_hashes(raw)


# --------------------------------------------------------------------------- #
# Model behaviour
# --------------------------------------------------------------------------- #

def test_models_endpoint(client):
    models = client.get("/v1/models", headers=HEADERS).json()["models"]
    assert {m["name"]: m["status"] for m in models} == {s.name: "ready" for s in catalog.SPECS}


@pytest.mark.parametrize("model", ["resnet18", "resnet50"])
def test_resnet_recognises_bus(client, model):
    r = client.post("/v1/vision/classify", headers=HEADERS, files=upload(), data={"model": model})
    assert r.status_code == 200, r.text
    labels = [p["label"] for p in r.json()["predictions"]]
    assert any("bus" in label for label in labels), labels


def test_yolo_detects_bus_and_people(client):
    r = client.post("/v1/vision/detect", headers=HEADERS, files=upload())
    assert r.status_code == 200, r.text
    labels = [d["label"] for d in r.json()["detections"]]
    assert "bus" in labels and labels.count("person") >= 3, labels
    w, h = Image.open(BUS_JPG).size
    for d in r.json()["detections"]:
        x1, y1, x2, y2 = d["box_xyxy"]
        assert 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h


def test_siglip2_matches_image_to_text(client):
    r = client.post("/v1/vision-text/match", headers=HEADERS, files=upload(),
                    data={"labels": ["a bus on a street", "a cat on a sofa", "a bowl of soup"]})
    assert r.status_code == 200, r.text
    assert r.json()["predictions"][0]["label"] == "a bus on a street"


def test_bert_fills_mask(client):
    r = client.post("/v1/text/fill-mask", headers=HEADERS, json={"text": "Paris is the [MASK] of France."})
    assert r.status_code == 200, r.text
    assert r.json()["predictions"][0]["token"] == "capital"


def test_gpt2_greedy_is_deterministic(client):
    body = {"prompt": "The quick brown fox", "max_new_tokens": 10, "temperature": 0}
    a = client.post("/v1/text/generate", headers=HEADERS, json=body)
    b = client.post("/v1/text/generate", headers=HEADERS, json=body)
    assert a.status_code == 200, a.text
    assert a.json()["generated_text"].strip() and a.json() == b.json()


def test_tcn_segmenter_accuracy(client):
    torch.manual_seed(1)
    x, y = _segment_batch(n=1)
    r = client.post("/v1/timeseries/tcn-segmenter", headers=HEADERS, json={"series": x[0].T.tolist()})
    assert r.status_code == 200, r.text
    predicted = r.json()["labels"]
    expected = ["high" if v else "low" for v in y[0].tolist()]
    accuracy = sum(p == e for p, e in zip(predicted, expected)) / len(expected)
    assert accuracy > 0.9, accuracy


@pytest.mark.parametrize("slope,label", [(1.0, "rising"), (-1.0, "falling")])
def test_tcn_sequence_classifies_trend(client, slope, label):
    series = [[slope * i / 99] for i in range(100)]
    r = client.post("/v1/timeseries/tcn-sequence", headers=HEADERS, json={"series": series})
    assert r.status_code == 200, r.text
    assert r.json()["predictions"][0]["label"] == label


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #

def test_fill_mask_without_mask_is_422(client):
    r = client.post("/v1/text/fill-mask", headers=HEADERS, json={"text": "no mask here"})
    assert r.status_code == 422 and "[MASK]" in r.json()["detail"]


def test_tcn_wrong_channel_count_is_422(client):
    r = client.post("/v1/timeseries/tcn-segmenter", headers=HEADERS, json={"series": [[0.1, 0.2]] * 5})
    assert r.status_code == 422


def test_non_image_upload_is_400(client):
    r = client.post("/v1/vision/detect", headers=HEADERS, files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_oversized_upload_is_413(client, monkeypatch):
    import app as app_module
    monkeypatch.setattr(app_module, "MAX_UPLOAD_BYTES", 1000)
    r = client.post("/v1/vision/detect", headers=HEADERS, files=upload())
    assert r.status_code == 413


@pytest.mark.parametrize("body", [{"prompt": ""}, {"prompt": "x", "max_new_tokens": 10_000},
                                  {"prompt": "x", "temperature": -1}])
def test_generate_validates_input(client, body):
    assert client.post("/v1/text/generate", headers=HEADERS, json=body).status_code == 422


def test_missing_tcn_weights_is_503(tmp_path):
    """Without a checkpoint the TCN service reports 503."""
    mp = pytest.MonkeyPatch()
    mp.setattr(catalog, "TCN_WEIGHTS_DIR", str(tmp_path))
    try:
        with TestClient(create_app(ModelCatalog.for_group("timeseries"), frozenset({hash_key(KEY)}))) as c:
            r = c.post("/v1/timeseries/tcn-sequence", headers=HEADERS, json={"series": [[0.1]]})
            assert r.status_code == 503 and "no trained weights" in r.json()["detail"]
            r = c.post("/v1/text/generate", headers=HEADERS, json={"prompt": "hi"})
            assert r.status_code == 404 and "'nlp' service" in r.json()["detail"]
    finally:
        mp.undo()
