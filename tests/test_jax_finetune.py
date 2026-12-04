"""JAX/Flax fine-tuning (experiments/): real pretrained weights, real images.

    pip install -r experiments/requirements.txt
    python -m experiments.fetch_beans          # once: data/beans (218 photos, 13 MB)
    pytest tests/test_jax_finetune.py -v

The first run downloads the pinned ResNet-18 weights (47 MB) into
$MODEL_DIR/jax (default ~/.cache/sentinel/models/jax). Training runs on CPU in
a few minutes.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax", reason="needs experiments/requirements.txt")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DATA = REPO / "data" / "beans"
CLASSES = ["angular_leaf_spot", "bean_rust", "healthy"]

if not (DATA / "train").is_dir() or not (DATA / "test").is_dir():
    pytest.skip("dataset missing: run `python -m experiments.fetch_beans`", allow_module_level=True)

from experiments import jax_train  # noqa: E402
from experiments.ab_testing import ABTestingService  # noqa: E402
from experiments.inference_cache import ModelInferenceCache  # noqa: E402
from experiments.validation_service import ValidationService  # noqa: E402


def _test_images() -> list[tuple[bytes, str]]:
    return [(f.read_bytes(), d.name) for d in sorted((DATA / "test").iterdir()) for f in sorted(d.iterdir())]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("ckpt")
    result = jax_train.run_finetuning(DATA / "train", target_object="beans", steps=30, checkpoint_dir=str(out))
    assert result["status"] == "success", result
    return result


@pytest.fixture(scope="module")
def weak(tmp_path_factory):
    """A deliberately under-trained model (1 epoch), for the A/B comparison."""
    out = tmp_path_factory.mktemp("weak")
    result = jax_train.run_finetuning(DATA / "train", target_object="beans_weak", steps=1,
                                      learning_rate=1e-4, checkpoint_dir=str(out))
    assert result["status"] == "success", result
    return result


@pytest.fixture(scope="module")
def engine(trained):
    eng = jax_train.FinetuneInference()
    assert eng.load_checkpoint(trained["best_checkpoint"])
    return eng


# --- Pretrained weights --------------------------------------------------------

def test_pretrained_weights_are_pinned_and_fully_mapped():
    folder = jax_train.fetch_pretrained()
    spec = jax_train.PRETRAINED["resnet18"]
    for name, sha in spec["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha

    tensors = jax_train._read_safetensors(folder / "model.safetensors")
    weights = jax_train.load_pretrained()
    leaves = jax.tree_util.tree_leaves(weights["backbone"])
    used = [k for k in tensors if not k.endswith("num_batches_tracked") and not k.startswith("classifier.")]
    assert len(leaves) == len(used)  # every backbone tensor, nothing left over
    assert sum(x.size for x in leaves) == sum(tensors[k].size for k in used)
    assert sum(x.size for x in jax.tree_util.tree_leaves(weights["backbone"]["params"])) == 11_176_512


# --- Fine-tuning and checkpoints ------------------------------------------------

def test_finetune_publishes_an_immutable_version_with_lineage(trained):
    ckpt = Path(trained["best_checkpoint"])
    meta = json.loads(Path(f"{ckpt}.meta.json").read_text())
    assert ckpt.parent.name == trained["version"] and ckpt.name == "model.ckpt"
    assert ckpt.stat().st_size < 10_000  # head only: 512x3 + 3 floats; the backbone is referenced
    assert meta["sha256"] == hashlib.sha256(ckpt.read_bytes()).hexdigest() == trained["checkpoint_sha256"]
    assert trained["version"].endswith(meta["sha256"][:8])
    assert meta["num_classes"] == 3 and list(meta["class_names"].values()) == CLASSES
    assert meta["backbone"] == {"stored_in_checkpoint": False, "name": "resnet18", "repo": "microsoft/resnet-18",
                                "revision": jax_train.PRETRAINED["resnet18"]["revision"],
                                "sha256": jax_train.PRETRAINED["resnet18"]["files"]["model.safetensors"]}
    assert len(meta["dataset"]["manifest_sha256"]) == 64 and meta["dataset"]["images"] == 90
    assert meta["hyperparameters"]["steps"] == 30 and meta["environment"]["packages"]["jax"]
    assert "commit" in meta["git"]
    assert trained["train_images"] + trained["val_images"] == 90
    assert trained["train_loss_history"][-1] < trained["train_loss_history"][0]

    registry = json.loads(Path(trained["registry"]).read_text())
    assert registry["aliases"]["latest"] == trained["version"]
    assert registry["versions"][trained["version"]]["sha256"] == meta["sha256"]
    assert not (ckpt.parents[1] / ".runs").exists() or not any((ckpt.parents[1] / ".runs").iterdir())


def test_registry_promote_resolve_and_rollback(trained, tmp_path):
    root = tmp_path / "models"
    first = jax_train.run_finetuning(DATA / "train", target_object="beans", steps=3, checkpoint_dir=str(root))
    second = jax_train.run_finetuning(DATA / "train", target_object="beans", steps=6, checkpoint_dir=str(root))
    assert first["version"] != second["version"]
    assert Path(first["best_checkpoint"]).is_file()  # older versions are never overwritten

    with pytest.raises(KeyError):
        jax_train.FinetuneInference.from_registry(root, "beans")  # nothing promoted yet
    jax_train.promote(root, "beans", first["version"])
    assert jax_train.FinetuneInference.from_registry(root, "beans").version == first["version"]
    jax_train.promote(root, "beans", second["version"])
    assert jax_train.resolve(root, "beans") == Path(second["best_checkpoint"])
    rollback = jax_train.promote(root, "beans", first["version"])
    assert rollback["previous"] == second["version"]
    assert jax_train.resolve(root, "beans", "latest") == Path(second["best_checkpoint"])
    with pytest.raises(KeyError):
        jax_train.promote(root, "beans", "no-such-version")


def test_altered_checkpoint_is_refused(trained, tmp_path):
    folder = tmp_path / "copy"
    shutil.copytree(Path(trained["best_checkpoint"]).parent, folder)
    data = bytearray((folder / "model.ckpt").read_bytes())
    data[-1] ^= 0xFF
    (folder / "model.ckpt").write_bytes(bytes(data))
    assert not jax_train.FinetuneInference().load_checkpoint(folder / "model.ckpt")


def test_engines_share_one_backbone_and_batch_matches_single(trained, weak, engine):
    other = jax_train.FinetuneInference()
    assert other.load_checkpoint(weak["best_checkpoint"])
    assert other.backbone is engine.backbone  # one copy per device, whatever the number of heads

    images = [data for data, _ in _test_images()[:10]] + [b"not an image"]
    batch = engine.predict_batch(images, return_top_k=1)
    assert batch[-1]["status"] == "error"
    for data, result in zip(images[:10], batch[:10]):
        single = engine.predict(data, return_top_k=1)["predictions"][0]
        assert result["predictions"][0]["class_index"] == single["class_index"]
        assert result["predictions"][0]["confidence"] == pytest.approx(single["confidence"], abs=1e-5)


def _subset(per_class: int):
    images, labels, names = jax_train.load_raw_dataset(DATA / "train")
    pick = [i for c in range(3) for i in np.flatnonzero(np.array(labels) == c)[:per_class]]
    return [images[i] for i in pick], [labels[i] for i in pick], names


def test_interrupted_run_resumes_to_the_same_weights(tmp_path, monkeypatch):
    images, labels, names = _subset(8)
    args = dict(image_bytes=images, labels=labels, class_names=names, target_object="resume",
                steps=6, save_every=2, batch_size=8)

    straight = jax_train.run_finetuning(checkpoint_dir=str(tmp_path / "a"), **args)

    def crash(*_a, **_k):
        raise RuntimeError("simulated pre-emption")
    with monkeypatch.context() as m:
        m.setattr(jax_train, "_publish_version", crash)
        with pytest.raises(RuntimeError):
            jax_train.run_finetuning(checkpoint_dir=str(tmp_path / "b"), **args)
    assert list((tmp_path / "b" / "resume" / ".runs").glob("*/state.msgpack"))

    resumed = jax_train.run_finetuning(checkpoint_dir=str(tmp_path / "b"), resume=True, **args)
    assert resumed["resumed_from_epoch"] == 5 and resumed["epochs_trained"] == 6
    a, b = jax_train.FinetuneInference(), jax_train.FinetuneInference()
    assert a.load_checkpoint(straight["best_checkpoint"]) and b.load_checkpoint(resumed["best_checkpoint"])
    np.testing.assert_allclose(np.asarray(a.head["kernel"]), np.asarray(b.head["kernel"]), atol=1e-6)


def test_data_parallel_training_on_two_devices(tmp_path):
    script = f"""
import json, sys
sys.path.insert(0, {str(REPO)!r})
import jax
from experiments import jax_train
r = jax_train.run_finetuning({str(DATA / 'train')!r}, target_object="dp", steps=3, batch_size=5,
                             checkpoint_dir={str(tmp_path)!r})
engine = jax_train.FinetuneInference()
print(json.dumps({{"devices": len(jax.devices()), "status": r["status"], "used": r["devices"],
                  "loaded": engine.load_checkpoint(r["best_checkpoint"])}}))
"""
    env = {**os.environ, "XLA_FLAGS": "--xla_force_host_platform_device_count=2"}
    out = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=900)
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report == {"devices": 2, "status": "success", "used": ["TFRT_CPU_0", "TFRT_CPU_1"], "loaded": True}


def test_backbone_finetuning_stores_and_serves_its_own_backbone(tmp_path, engine):
    images, labels, names = _subset(4)
    run = jax_train.run_finetuning(image_bytes=images, labels=labels, class_names=names, target_object="full",
                                   steps=1, batch_size=4, train_backbone=True, enable_validation=False,
                                   checkpoint_dir=str(tmp_path))
    assert run["status"] == "success"
    assert Path(run["best_checkpoint"]).stat().st_size > 40_000_000  # whole network
    full = jax_train.FinetuneInference()
    assert full.load_checkpoint(run["best_checkpoint"])
    assert full.meta["backbone"]["stored_in_checkpoint"] is True
    assert full.backbone is not engine.backbone
    assert full.predict(images[0])["status"] == "success"


def test_heldout_accuracy_is_well_above_chance(engine):
    images = _test_images()
    correct = sum(engine.predict(data, return_top_k=1)["predictions"][0]["class_name"] == label
                  for data, label in images)
    accuracy = correct / len(images)
    print(f"held-out accuracy {correct}/{len(images)} = {accuracy:.3f}")
    assert len(images) == 128
    assert accuracy >= 0.6  # chance is 0.33


def test_loaded_model_is_deterministic_and_reloads_identically(trained, engine):
    data, _ = _test_images()[0]
    first = engine.predict(data)
    assert first["status"] == "success" and first["predictions"] == engine.predict(data)["predictions"]
    assert abs(sum(p["confidence"] for p in engine.predict(data, return_top_k=3)["predictions"]) - 1) < 1e-4

    again = jax_train.FinetuneInference()
    assert again.load_checkpoint(trained["best_checkpoint"])
    batch = np.stack([jax_train.preprocess_image(d) for d, _ in _test_images()[:8]])
    np.testing.assert_allclose(again.predict_array(batch), engine.predict_array(batch), atol=1e-6)


def test_bad_inputs_are_errors_not_guesses(trained, engine, tmp_path):
    assert engine.predict(b"not an image")["status"] == "error"
    assert jax_train.FinetuneInference().predict(b"x")["status"] == "error"  # nothing loaded

    assert not jax_train.FinetuneInference().load_checkpoint(tmp_path / "missing.ckpt")
    corrupt = tmp_path / "corrupt.ckpt"
    corrupt.write_bytes(b"\x00" * 64)
    shutil.copy(f"{trained['best_checkpoint']}.meta.json", f"{corrupt}.meta.json")
    assert not jax_train.FinetuneInference().load_checkpoint(corrupt)

    assert jax_train.run_finetuning(tmp_path / "nope")["status"] == "error"
    assert jax_train.run_finetuning(image_bytes=[b"x", b"y"], labels=[0, 1])["status"] == "error"


# --- Model cache -----------------------------------------------------------------

def test_cache_counts_hits_and_misses_and_evicts(trained, weak):
    cache = ModelInferenceCache(max_cache_size=1)
    a, b = trained["best_checkpoint"], weak["best_checkpoint"]

    assert cache.get_model(a) is not None   # miss: loads
    assert cache.get_model(a) is not None   # hit
    assert cache.get_model(b) is not None   # miss: loads, evicts a
    status = cache.get_cache_status()
    assert (status["total_hits"], status["total_misses"], status["cache_size"]) == (1, 2, 1)
    loaded = {m["path"]: m["in_memory"] for m in status["cached_models"]}
    assert loaded == {a: False, b: True}
    assert status["total_memory_mb"] == pytest.approx(Path(b).stat().st_size / 2**20)
    assert cache.get_model("/nonexistent.ckpt") is None


# --- K-fold validation -----------------------------------------------------------

def test_kfold_uses_real_training_and_held_out_scoring():
    images, labels, _ = jax_train.load_raw_dataset(DATA / "train")
    pick = [i for c in range(3) for i in np.flatnonzero(np.array(labels) == c)[:10]]
    service = ValidationService()
    result = service.kfold_cross_validation([images[i] for i in pick], [labels[i] for i in pick],
                                            num_classes=3, num_folds=3, epochs=15)
    assert result["status"] == "success", result
    accs = [f["accuracy"] for f in result["fold_results"]]
    assert all(0.0 <= a <= 1.0 for a in accs) and sum(f["held_out_images"] for f in result["fold_results"]) == 30
    assert result["mean_accuracy"] > 0.4  # chance is 0.33

    # previously a NameError whenever a previous result was given
    decision = service.compare_validation_results(result, result)
    assert decision["status"] == "PASS"


# --- A/B testing -----------------------------------------------------------------

def test_ab_test_stores_real_results_and_promotes_correctly(trained, weak, tmp_path):
    service = ABTestingService(db_path=str(tmp_path / "ab.db"))
    test = service.create_test("beans-v2-vs-v1", model_a_id=11, model_b_id=22,
                               model_a_path=trained["best_checkpoint"], model_b_path=weak["best_checkpoint"])
    images = [(data, f"{label}.jpg") for data, label in _test_images()[::16]]  # 8 images
    run = service.run_batch(test["test_id"], images)
    assert run["status"] == "success"
    rows = sqlite3.connect(tmp_path / "ab.db").execute(
        "SELECT model_id, model_label, top_prediction, status FROM ab_results").fetchall()
    assert len(rows) == 16
    assert {(r[0], r[1]) for r in rows} == {(11, "A"), (22, "B")}
    assert all(r[3] == "success" and r[2] in CLASSES for r in rows)

    summary = service.get_results(test["test_id"])["summary"]
    assert summary["A"]["wins"] + summary["B"]["wins"] <= 8

    assert service.promote_winner(test["test_id"], 99)["status"] == "error"
    assert service.promote_winner(test["test_id"], 11)["status"] == "success"
    assert service.get_test_by_id(test["test_id"])["winner_model_id"] == 11


def test_ab_test_records_load_failures_without_counting_them(trained, tmp_path):
    service = ABTestingService(db_path=str(tmp_path / "ab.db"))
    test = service.create_test("broken-b", model_a_id=1, model_b_id=2,
                               model_a_path=trained["best_checkpoint"], model_b_path=str(tmp_path / "gone.ckpt"))
    data, label = _test_images()[0]
    run = service.run_batch(test["test_id"], [(data, "x.jpg")])
    assert run["results"][0]["model_b"]["status"] == "load_error"
    assert run["results"][0]["model_b"]["top_prediction"] is None
    results = service.get_results(test["test_id"])
    assert results["summary"]["B"]["total_requests"] == 0
    assert results["per_image"][0]["winner"] == "A"
