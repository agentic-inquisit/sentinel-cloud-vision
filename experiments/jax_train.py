"""Fine-tune a pretrained ResNet-18 (JAX/Flax) on your own images: train, version, serve.

    from experiments import jax_train as jt
    run = jt.run_finetuning("data/beans/train", target_object="beans", checkpoint_dir="models")
    jt.promote("models", "beans", run["version"])                  # alias "production" -> this version
    engine = jt.FinetuneInference.from_registry("models", "beans")  # resolves "production"
    engine.predict(open("leaf.jpg", "rb").read())

Pretrained weights
  Microsoft's ImageNet-1k ResNet-18 (microsoft/resnet-18 on the Hugging Face Hub),
  fetched over HTTPS at a pinned revision, checked against a SHA-256 and cached in
  $MODEL_DIR/jax (default ~/.cache/sentinel/models/jax). The PyTorch tensors are
  mapped into the Flax ResNet below; no torch or transformers install is needed.

Training (also at scale)
  * Data: dataset_dir/<class_name>/<images>, or image_bytes + labels. Files are
    read from disk per batch, so the dataset does not have to fit in memory.
  * Head only (default): the backbone runs once per image (and its mirror image);
    every epoch then trains only the new head and takes milliseconds.
    train_backbone=True also trains the backbone at a 10x lower learning rate.
    BatchNorm statistics keep their ImageNet values in both modes.
  * Data parallel: every batch is split across all local JAX devices (GPUs/TPU
    cores) and the weights are replicated; XLA inserts the gradient all-reduce.
    Batches are padded to one fixed shape (padding has weight 0), so each step
    function compiles once.
  * Resumable: the training state is saved every `save_every` epochs under
    <checkpoint_dir>/<target>/.runs/<run_key>/. resume=True continues the same
    run (same data, same settings) after a crash or a pre-empted VM.

After training: immutable versions and a registry
  <checkpoint_dir>/<target>/
      registry.json                       versions + aliases ("latest", "production", ...)
      <UTC time>-<sha8>/model.ckpt        msgpack weights (never overwritten)
      <UTC time>-<sha8>/model.ckpt.meta.json
  The metadata records the checkpoint's SHA-256, the pretrained source, the
  dataset manifest hash, git commit, hyper-parameters, metrics and library
  versions. A head-only run stores only the head (about 6 KB for 3 classes);
  the backbone is identified by its pinned revision. checkpoint_dir can be a
  bucket mounted with Cloud Storage FUSE; keep a single writer per target there,
  because the registry lock is a local file lock.

Serving
  load_checkpoint() checks the SHA-256 before loading. Engines whose checkpoints
  only hold a head share one copy of the backbone per device, and one compiled
  forward function per batch shape, so switching between fine-tuned models costs
  only the head. predict_batch() pads to fixed batch sizes (1, 8, 32) to avoid
  recompiling. Arrays live on JAX's default device: the GPU with a CUDA build of
  jaxlib (see experiments/requirements.txt), otherwise the CPU. On a shared GPU
  set XLA_PYTHON_CLIENT_PREALLOCATE=false, because JAX reserves 75% of GPU
  memory at start-up by default. JAX_COMPILATION_CACHE_DIR keeps compiled code
  across restarts.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import urllib.request
import uuid
from importlib import metadata
from pathlib import Path
from typing import Optional, Union

import cv2
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax import serialization
from jax.sharding import Mesh, NamedSharding, PartitionSpec

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FORMAT_VERSION = 2
CHECKPOINT_NAME = "model.ckpt"
SERVING_BATCH_SIZES = (1, 8, 32)
REPO = Path(__file__).resolve().parents[1]

PRETRAINED = {
    "resnet18": {
        "repo": "microsoft/resnet-18",
        "revision": "65a5785d9156231087c481e0c7dd33a5ff6f7e3e",
        "files": {
            "model.safetensors": "1cf00ee468998c23d084361b02cffadabacb5074105564c596b8079f77ecb126",
            "config.json": "11a01bcc873444bb433140e5f30f3687356641ed923266d738eef1c3438f6d22",
        },
    },
}
WIDTHS = (64, 128, 256, 512)
BLOCKS_PER_STAGE = 2
FEATURE_DIM = WIDTHS[-1]

Source = Union[bytes, Path]


# --- Model ---------------------------------------------------------------------

class ConvBN(nn.Module):
    features: int
    kernel: int
    stride: int = 1

    @nn.compact
    def __call__(self, x):
        pad = self.kernel // 2
        x = nn.Conv(self.features, (self.kernel, self.kernel), (self.stride, self.stride),
                    padding=[(pad, pad), (pad, pad)], use_bias=False, name="conv")(x)
        # Frozen statistics (see module docstring); eps matches PyTorch.
        return nn.BatchNorm(use_running_average=True, epsilon=1e-5, name="bn")(x)


class BasicBlock(nn.Module):
    features: int
    stride: int

    @nn.compact
    def __call__(self, x):
        y = nn.relu(ConvBN(self.features, 3, self.stride, name="conv1")(x))
        y = ConvBN(self.features, 3, 1, name="conv2")(y)
        if self.stride != 1 or x.shape[-1] != self.features:
            x = ConvBN(self.features, 1, self.stride, name="shortcut")(x)
        return nn.relu(x + y)


class ResNet18(nn.Module):
    """Backbone: NHWC float image -> 512-d pooled features."""

    @nn.compact
    def __call__(self, x):
        x = nn.relu(ConvBN(64, 7, 2, name="stem")(x))
        x = nn.max_pool(x, (3, 3), strides=(2, 2), padding=((1, 1), (1, 1)))
        for stage, width in enumerate(WIDTHS):
            for block in range(BLOCKS_PER_STAGE):
                stride = 2 if stage > 0 and block == 0 else 1
                x = BasicBlock(width, stride, name=f"stage{stage}_block{block}")(x)
        return jnp.mean(x, axis=(1, 2))


BACKBONE = ResNet18()


def init_head(num_classes: int, seed: int = 0) -> dict:
    """New classification head {kernel (512, C), bias (C,)} (LeCun-normal, zero bias)."""
    params = nn.Dense(num_classes).init(jax.random.PRNGKey(seed), jnp.zeros((1, FEATURE_DIM)))["params"]
    return {"kernel": params["kernel"], "bias": params["bias"]}


def apply_head(head: dict, features):
    return features @ head["kernel"] + head["bias"]


def logits_fn(backbone: dict, head: dict, images):
    return apply_head(head, BACKBONE.apply(backbone, images))


# One compiled function for every engine (recompiles only per batch shape / class count).
_serve_probs = jax.jit(lambda backbone, head, images: jax.nn.softmax(logits_fn(backbone, head, images)))


# --- Pretrained weights ----------------------------------------------------------

def _cache_dir() -> Path:
    base = os.environ.get("MODEL_DIR") or str(Path.home() / ".cache" / "sentinel" / "models")
    return Path(base) / "jax"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_pretrained(name: str = "resnet18", cache_dir: Optional[Path] = None) -> Path:
    """Download the pinned weight files once, verify them, return their directory."""
    spec = PRETRAINED[name]
    target = Path(cache_dir or _cache_dir()) / name
    target.mkdir(parents=True, exist_ok=True)
    for filename, expected in spec["files"].items():
        path = target / filename
        if path.is_file() and sha256_file(path) == expected:
            continue
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{filename}"
        fd, tmp = tempfile.mkstemp(dir=target, prefix=f".{filename}.")
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            actual = sha256_file(Path(tmp))
            if actual != expected:
                raise RuntimeError(f"{url}: sha256 {actual} does not match pinned {expected}")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return target


def _read_safetensors(path: Path) -> dict[str, np.ndarray]:
    dtypes = {"F32": np.float32, "F16": np.float16, "I64": np.int64}
    data = path.read_bytes()
    header_len = struct.unpack("<Q", data[:8])[0]
    header = json.loads(data[8:8 + header_len])
    body = memoryview(data)[8 + header_len:]
    tensors = {}
    for key, info in header.items():
        if key == "__metadata__":
            continue
        start, end = info["data_offsets"]
        arr = np.frombuffer(body[start:end], dtype=dtypes[info["dtype"]])
        tensors[key] = arr.reshape(info["shape"]).copy()
    return tensors


def _conv_bn(tensors: dict, prefix: str) -> tuple[dict, dict]:
    """PyTorch conv+BN tensors -> Flax ({conv, bn} params, {bn} batch_stats)."""
    kernel = tensors[f"{prefix}.convolution.weight"].transpose(2, 3, 1, 0)  # OIHW -> HWIO
    norm = f"{prefix}.normalization"
    params = {"conv": {"kernel": kernel},
              "bn": {"scale": tensors[f"{norm}.weight"], "bias": tensors[f"{norm}.bias"]}}
    stats = {"bn": {"mean": tensors[f"{norm}.running_mean"], "var": tensors[f"{norm}.running_var"]}}
    return params, stats


def backbone_template() -> dict:
    """Shapes only (jax.eval_shape): no weights are computed, so this is fast."""
    return jax.eval_shape(BACKBONE.init, jax.random.PRNGKey(0), jnp.zeros((1, INPUT_SIZE, INPUT_SIZE, 3)))


def head_template(num_classes: int) -> dict:
    return jax.eval_shape(lambda: init_head(num_classes))


def load_pretrained(name: str = "resnet18", imagenet_head: bool = False,
                    cache_dir: Optional[Path] = None) -> dict:
    """Pretrained variables {'backbone': {...}, 'head': {...} | None, 'labels': ...}."""
    folder = fetch_pretrained(name, cache_dir)
    tensors = _read_safetensors(folder / "model.safetensors")
    params, stats = {}, {}
    params["stem"], stats["stem"] = _conv_bn(tensors, "resnet.embedder.embedder")
    for stage in range(len(WIDTHS)):
        for block in range(BLOCKS_PER_STAGE):
            src = f"resnet.encoder.stages.{stage}.layers.{block}"
            p, s = {}, {}
            p["conv1"], s["conv1"] = _conv_bn(tensors, f"{src}.layer.0")
            p["conv2"], s["conv2"] = _conv_bn(tensors, f"{src}.layer.1")
            if f"{src}.shortcut.convolution.weight" in tensors:
                p["shortcut"], s["shortcut"] = _conv_bn(tensors, f"{src}.shortcut")
            params[f"stage{stage}_block{block}"], stats[f"stage{stage}_block{block}"] = p, s

    loaded = {"params": params, "batch_stats": stats}
    _check_tree(backbone_template(), loaded)
    result = {"backbone": loaded, "head": None, "labels": None}
    if imagenet_head:
        result["head"] = {"kernel": tensors["classifier.1.weight"].T, "bias": tensors["classifier.1.bias"]}
        id2label = json.loads((folder / "config.json").read_text())["id2label"]
        result["labels"] = {int(k): v for k, v in id2label.items()}
    return result


def _flat_shapes(tree) -> dict:
    return {"/".join(str(getattr(k, "key", k)) for k in path): tuple(leaf.shape)
            for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]}


def _check_tree(template, loaded) -> None:
    """Fail loudly if the mapped weights don't match the Flax model exactly."""
    want, got = _flat_shapes(template), _flat_shapes(loaded)
    if want != got:
        missing = sorted(set(want) - set(got))[:5]
        extra = sorted(set(got) - set(want))[:5]
        bad = sorted(k for k in set(want) & set(got) if want[k] != got[k])[:5]
        raise RuntimeError(f"weights do not fit the model: missing={missing} "
                           f"unexpected={extra} wrong_shape={bad}")


_SHARED_BACKBONES: dict = {}
_SHARED_LOCK = threading.Lock()


def shared_backbone(name: str = "resnet18", device=None) -> dict:
    """The pretrained backbone, loaded once per (model, device) and shared by every engine."""
    device = device or jax.devices()[0]
    key = (name, PRETRAINED[name]["revision"], str(device))
    with _SHARED_LOCK:
        if key not in _SHARED_BACKBONES:
            _SHARED_BACKBONES[key] = jax.device_put(load_pretrained(name)["backbone"], device)
        return _SHARED_BACKBONES[key]


# --- Data ------------------------------------------------------------------------

def preprocess_image(image_bytes: bytes, size: int = INPUT_SIZE) -> np.ndarray:
    """JPEG/PNG bytes -> normalized RGB float32 (size, size, 3), ImageNet-style:
    resize the short side to size/0.875, then centre-crop."""
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a decodable image")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    short = round(size / 0.875)
    scale = short / min(h, w)
    img = cv2.resize(img, (max(size, round(w * scale)), max(size, round(h * scale))),
                     interpolation=cv2.INTER_CUBIC)
    h, w = img.shape[:2]
    top, left = (h - size) // 2, (w - size) // 2
    img = img[top:top + size, left:left + size].astype(np.float32) / 255.0
    return (img - MEAN) / STD


def _read(source: Source) -> bytes:
    return source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()


def list_dataset(dataset_dir) -> tuple[list[Path], list[int], dict[int, str]]:
    """dataset_dir/<class_name>/<images> -> (file paths, labels, {index: class name})."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise ValueError(f"dataset directory not found: {dataset_dir}")
    class_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"need at least 2 class folders in {dataset_dir}, found {len(class_dirs)}")
    paths, labels = [], []
    for index, folder in enumerate(class_dirs):
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                paths.append(path)
                labels.append(index)
    if not paths:
        raise ValueError(f"no images under {dataset_dir}")
    return paths, labels, {i: d.name for i, d in enumerate(class_dirs)}


def load_raw_dataset(dataset_dir) -> tuple[list[bytes], list[int], dict[int, str]]:
    """Same as list_dataset() but with the file contents (for small datasets / K-fold)."""
    paths, labels, names = list_dataset(dataset_dir)
    return [p.read_bytes() for p in paths], labels, names


def _scan(sources: list, labels: list[int]) -> tuple[list, np.ndarray, str, int]:
    """One pass over the data: drop undecodable files, hash the rest.
    Returns (kept sources, labels, dataset manifest sha256, skipped count)."""
    kept, kept_labels, entries, skipped = [], [], [], 0
    for source, label in zip(sources, labels):
        data = _read(source)
        if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8) is None:
            skipped += 1
            continue
        kept.append(source)
        kept_labels.append(int(label))
        entries.append(f"{int(label)}:{hashlib.sha256(data).hexdigest()}")
    if not kept:
        raise ValueError("none of the images could be decoded")
    manifest = hashlib.sha256("\n".join(sorted(entries)).encode()).hexdigest()
    return kept, np.asarray(kept_labels, np.int32), manifest, skipped


def _decode_batch(sources: list, size: int) -> np.ndarray:
    return np.stack([preprocess_image(_read(s), size) for s in sources])


# --- Files, versions and the registry ----------------------------------------------

def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


@contextlib.contextmanager
def _locked(target_dir: Path):
    target_dir.mkdir(parents=True, exist_ok=True)
    with open(target_dir / "registry.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _registry_path(checkpoint_dir, target: str) -> Path:
    return Path(checkpoint_dir) / target / "registry.json"


def read_registry(checkpoint_dir, target: str) -> dict:
    path = _registry_path(checkpoint_dir, target)
    if not path.is_file():
        return {"target": target, "versions": {}, "aliases": {}}
    return json.loads(path.read_text())


def _write_registry(checkpoint_dir, target: str, registry: dict) -> None:
    _write_atomic(_registry_path(checkpoint_dir, target), json.dumps(registry, indent=2).encode())


def promote(checkpoint_dir, target: str, version: str, alias: str = "production") -> dict:
    """Point `alias` at `version`. Rolling back is promoting the previous version again."""
    with _locked(Path(checkpoint_dir) / target):
        registry = read_registry(checkpoint_dir, target)
        if version not in registry["versions"]:
            raise KeyError(f"unknown version {version!r} for {target!r}")
        previous = registry["aliases"].get(alias)
        registry["aliases"][alias] = version
        registry.setdefault("history", []).append({
            "alias": alias, "version": version, "previous": previous,
            "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        _write_registry(checkpoint_dir, target, registry)
    return {"alias": alias, "version": version, "previous": previous}


def resolve(checkpoint_dir, target: str, ref: str = "production") -> Path:
    """Alias or version -> path of its model.ckpt."""
    registry = read_registry(checkpoint_dir, target)
    version = registry["aliases"].get(ref, ref)
    if version not in registry["versions"]:
        raise KeyError(f"{target!r} has no alias or version {ref!r}")
    return Path(checkpoint_dir) / target / version / CHECKPOINT_NAME


def _publish_version(checkpoint_dir, target: str, payload: dict, meta: dict) -> tuple[str, Path]:
    """Write a new immutable version directory and register it as "latest"."""
    data = serialization.to_bytes(jax.device_get(payload))
    digest = hashlib.sha256(data).hexdigest()
    version = f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{digest[:8]}"
    target_dir = Path(checkpoint_dir) / target
    meta = {**meta, "version": version, "sha256": digest, "size_bytes": len(data)}

    staging = target_dir / f".staging-{uuid.uuid4().hex}"
    _write_atomic(staging / CHECKPOINT_NAME, data)
    _write_atomic(staging / f"{CHECKPOINT_NAME}.meta.json", json.dumps(meta, indent=2).encode())
    with _locked(target_dir):
        final = target_dir / version
        if final.exists():  # same second and same weights: identical content
            shutil.rmtree(staging)
        else:
            os.replace(staging, final)
        registry = read_registry(checkpoint_dir, target)
        registry["versions"][version] = {
            "created_at": meta["created_at"], "sha256": digest, "size_bytes": len(data),
            "metrics": meta["metrics"], "train_backbone": meta["train_backbone"],
            "dataset_sha256": meta["dataset"]["manifest_sha256"], "git_commit": meta["git"]["commit"]}
        registry["aliases"]["latest"] = version
        _write_registry(checkpoint_dir, target, registry)
    return version, final / CHECKPOINT_NAME


def _git_info() -> dict:
    def git(*args):
        out = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() if out.returncode == 0 else None
    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _environment() -> dict:
    versions = {}
    for package in ("jax", "jaxlib", "flax", "optax", "numpy", "opencv-python-headless"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "packages": versions,
            "devices": [str(d) for d in jax.devices()]}


# --- Fine-tuning -----------------------------------------------------------------

def run_finetuning(dataset_dir=None, target_object: str = "model", steps: int = 30,
                   batch_size: int = 16, num_classes: Optional[int] = None,
                   image_size: int = INPUT_SIZE, *, image_bytes: Optional[list] = None,
                   labels=None, class_names: Optional[dict] = None,
                   enable_validation: bool = True, validation_split: float = 0.2,
                   enable_early_stopping: bool = False, patience: int = 3,
                   learning_rate: Optional[float] = None, train_backbone: bool = False,
                   checkpoint_dir: str = "finetuned_models", seed: int = 0,
                   pretrained: str = "resnet18", save_every: int = 5, resume: bool = False,
                   **_ignored) -> dict:
    """Fine-tune the pretrained backbone on labelled images and publish a new version.

    Give either dataset_dir (one folder per class) or image_bytes + labels
    (integer labels; class_names optional). `steps` is the number of epochs.
    learning_rate defaults to 1e-2 for the head alone, 1e-3 with the backbone.
    Returns metrics, `version` and `best_checkpoint` (its model.ckpt); status is
    "error" with a message on bad input, and nothing is published then.
    """
    if learning_rate is None:
        learning_rate = 1e-3 if train_backbone else 1e-2
    if image_size != INPUT_SIZE:
        return {"status": "error", "message": f"image_size must be {INPUT_SIZE} for {pretrained}"}
    try:
        if image_bytes is not None:
            sources, raw_labels = list(image_bytes), [int(x) for x in labels]
            if len(sources) != len(raw_labels):
                raise ValueError("image_bytes and labels differ in length")
            names = dict(class_names or {})
        elif dataset_dir is not None:
            sources, raw_labels, names = list_dataset(dataset_dir)
        else:
            raise ValueError("pass dataset_dir or image_bytes + labels")
        sources, y, manifest, skipped = _scan(sources, raw_labels)
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}

    n_classes = num_classes or int(y.max()) + 1
    if y.max() >= n_classes:
        return {"status": "error", "message": f"label {int(y.max())} >= num_classes={n_classes}"}
    names = {i: names.get(i, f"class_{i}") for i in range(n_classes)}

    hparams = {"steps": steps, "batch_size": batch_size, "learning_rate": learning_rate,
               "train_backbone": train_backbone, "validation_split": validation_split if enable_validation else 0,
               "early_stopping_patience": patience if enable_early_stopping else None,
               "seed": seed, "num_classes": n_classes, "pretrained": pretrained}
    run_key = hashlib.sha256(json.dumps([manifest, hparams], sort_keys=True).encode()).hexdigest()[:16]
    run_dir = Path(checkpoint_dir) / target_object / ".runs" / run_key

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    n_val = int(round(len(y) * validation_split)) if enable_validation else 0
    n_val = min(n_val, len(y) - 1)
    val_idx, train_idx = order[:n_val], order[n_val:]

    # Devices: data-parallel over every local device, weights replicated.
    devices = jax.devices()
    mesh = Mesh(np.array(devices), ("data",))
    split, replicated = NamedSharding(mesh, PartitionSpec("data")), NamedSharding(mesh, PartitionSpec())
    step_size = math.ceil(batch_size / len(devices)) * len(devices)  # fixed shape for every step

    backbone = jax.device_put(load_pretrained(pretrained)["backbone"], replicated)
    head = jax.device_put(init_head(n_classes, seed), replicated)

    if train_backbone:
        tx = optax.multi_transform(
            {"backbone": optax.adam(learning_rate * 0.1), "head": optax.adam(learning_rate)},
            {"backbone": "backbone", "head": "head"})
        trainable = {"backbone": backbone["params"], "head": head}
    else:
        tx = optax.adam(learning_rate)
        trainable = head
    opt_state = tx.init(trainable)
    batch_stats = backbone["batch_stats"]

    def pad(arrays: list[np.ndarray], count: int) -> list[np.ndarray]:
        extra = step_size - count
        return [np.concatenate([a, np.zeros((extra, *a.shape[1:]), a.dtype)]) if extra else a for a in arrays]

    extract = jax.jit(BACKBONE.apply)
    features = mirrored = None
    if not train_backbone:  # the backbone never changes: run it once per image
        feats, mirror = [], []
        for start in range(0, len(sources), step_size):
            chunk = _decode_batch(sources[start:start + step_size], image_size)
            count = len(chunk)
            for out, imgs in ((feats, chunk), (mirror, chunk[:, :, ::-1, :])):
                (padded,) = pad([imgs], count)
                out.append(np.asarray(extract(backbone, jax.device_put(padded, split)))[:count])
        features, mirrored = np.concatenate(feats), np.concatenate(mirror)

    def loss_fn(p, x, labels_, weights):
        if train_backbone:
            logits = logits_fn({"params": p["backbone"], "batch_stats": batch_stats}, p["head"], x)
        else:  # x holds backbone features
            logits = apply_head(p, x)
        losses = optax.softmax_cross_entropy_with_integer_labels(logits, labels_)
        total = jnp.maximum(weights.sum(), 1.0)
        correct = jnp.sum((jnp.argmax(logits, -1) == labels_) * weights)
        return jnp.sum(losses * weights) / total, correct

    @jax.jit
    def train_step(p, state, x, labels_, weights):
        (loss, correct), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, x, labels_, weights)
        updates, state = tx.update(grads, state, p)
        return optax.apply_updates(p, updates), state, loss, correct

    eval_step = jax.jit(loss_fn)

    def batches(idx, shuffle: bool, augment: bool):
        idx = rng.permutation(idx) if shuffle else idx
        for start in range(0, len(idx), step_size):
            pick = idx[start:start + step_size]
            flip = rng.random(len(pick)) < 0.5 if augment else np.zeros(len(pick), bool)  # random mirroring
            if train_backbone:
                imgs = _decode_batch([sources[i] for i in pick], image_size)
                x = np.where(flip[:, None, None, None], imgs[:, :, ::-1, :], imgs)
            else:
                x = np.where(flip[:, None], mirrored[pick], features[pick])
            x, labels_, weights = pad([x, y[pick], np.ones(len(pick), np.float32)], len(pick))
            yield len(pick), *(jax.device_put(a, split) for a in (x, labels_, weights))

    def run_epoch(idx, train: bool):
        nonlocal trainable, opt_state
        loss_sum = correct_sum = seen = 0.0
        for count, x, labels_, weights in batches(idx, shuffle=train, augment=train):
            if train:
                trainable, opt_state, loss, correct = train_step(trainable, opt_state, x, labels_, weights)
            else:
                loss, correct = eval_step(trainable, x, labels_, weights)
            loss_sum += float(loss) * count
            correct_sum += float(correct)
            seen += count
        return loss_sum / seen, correct_sum / seen

    # Resumable state ---------------------------------------------------------------
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best = {"loss": float("inf"), "epoch": None, "params": jax.device_get(trainable)}
    first_epoch, bad_epochs, stopped_at, resumed_from = 1, 0, None, None
    state_file = run_dir / "state.msgpack"
    if resume and state_file.is_file():
        info = json.loads((run_dir / "state.json").read_text())
        restored = serialization.from_bytes(
            {"trainable": jax.device_get(trainable), "opt_state": jax.device_get(opt_state),
             "best": jax.device_get(trainable)}, state_file.read_bytes())
        trainable = jax.device_put(restored["trainable"], replicated)
        opt_state = jax.device_put(restored["opt_state"], replicated)
        best = {"loss": info["best_loss"], "epoch": info["best_epoch"], "params": restored["best"]}
        history, bad_epochs = info["history"], info["bad_epochs"]
        rng.bit_generator.state = info["rng_state"]
        first_epoch = resumed_from = info["epoch"] + 1

    def save_state(epoch: int) -> None:
        _write_atomic(state_file, serialization.to_bytes(
            {"trainable": jax.device_get(trainable), "opt_state": jax.device_get(opt_state),
             "best": best["params"]}))
        _write_atomic(run_dir / "state.json", json.dumps({
            "epoch": epoch, "best_loss": best["loss"], "best_epoch": best["epoch"], "history": history,
            "bad_epochs": bad_epochs, "rng_state": rng.bit_generator.state}).encode())

    started = time.time()
    for epoch in range(first_epoch, steps + 1):
        loss, acc = run_epoch(train_idx, train=True)
        history["train_loss"].append(loss)
        history["train_acc"].append(acc)
        if len(val_idx):
            score, val_acc = run_epoch(val_idx, train=False)
            history["val_loss"].append(score)
            history["val_acc"].append(val_acc)
        else:
            score = loss

        if score < best["loss"]:
            best = {"loss": score, "epoch": epoch, "params": jax.device_get(trainable)}
            bad_epochs = 0
        else:
            bad_epochs += 1
        if save_every and epoch % save_every == 0 and epoch < steps:
            save_state(epoch)
        if enable_early_stopping and bad_epochs >= patience:
            stopped_at = epoch
            break

    # Publish the best weights as a new immutable version ---------------------------
    if train_backbone:
        payload = {"head": best["params"]["head"],
                   "backbone": {"params": best["params"]["backbone"], "batch_stats": jax.device_get(batch_stats)}}
    else:
        payload = {"head": best["params"]}
    metrics = {
        "best_epoch": best["epoch"],
        "score_metric": "val_loss" if len(val_idx) else "train_loss",
        "best_score": best["loss"],
        "final_train_loss": history["train_loss"][-1],
        "final_train_accuracy": history["train_acc"][-1],
        "final_val_accuracy": history["val_acc"][-1] if history["val_acc"] else None,
    }
    meta = {
        "format_version": FORMAT_VERSION,
        "architecture": "resnet18",
        "target": target_object,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "num_classes": n_classes,
        "input_size": image_size,
        "class_names": {str(k): v for k, v in names.items()},
        "train_backbone": train_backbone,
        "backbone": {"stored_in_checkpoint": train_backbone, "name": pretrained,
                     "repo": PRETRAINED[pretrained]["repo"], "revision": PRETRAINED[pretrained]["revision"],
                     "sha256": PRETRAINED[pretrained]["files"]["model.safetensors"]},
        "dataset": {"manifest_sha256": manifest, "images": int(len(y)), "train": int(len(train_idx)),
                    "val": int(len(val_idx)), "skipped": skipped,
                    "source": str(dataset_dir) if dataset_dir is not None else "in-memory"},
        "hyperparameters": hparams,
        "metrics": metrics,
        "git": _git_info(),
        "environment": _environment(),
    }
    version, checkpoint = _publish_version(checkpoint_dir, target_object, payload, meta)
    shutil.rmtree(run_dir, ignore_errors=True)  # the run finished; its resume state is no longer needed

    return {
        "status": "success",
        "version": version,
        "best_checkpoint": str(checkpoint),
        "checkpoint_sha256": json.loads(Path(f"{checkpoint}.meta.json").read_text())["sha256"],
        "registry": str(_registry_path(checkpoint_dir, target_object)),
        "best_epoch": best["epoch"],
        "epochs_trained": len(history["train_loss"]),
        "resumed_from_epoch": resumed_from,
        "stopping_epoch": stopped_at,
        "final_train_loss": history["train_loss"][-1],
        "final_train_accuracy": history["train_acc"][-1],
        "train_loss_history": history["train_loss"],
        "train_acc_history": history["train_acc"],
        "validation_enabled": bool(len(val_idx)),
        "best_val_loss": best["loss"] if len(val_idx) else None,
        "final_val_accuracy": metrics["final_val_accuracy"],
        "val_loss_history": history["val_loss"],
        "val_acc_history": history["val_acc"],
        "num_classes": n_classes,
        "class_names": names,
        "total_images": int(len(y)),
        "train_images": int(len(train_idx)),
        "val_images": int(len(val_idx)),
        "skipped_files": skipped,
        "train_backbone": train_backbone,
        "devices": [str(d) for d in devices],
        "seconds": round(time.time() - started, 2),
    }


# --- Serving ---------------------------------------------------------------------

class FinetuneInference:
    """Loads a published checkpoint and classifies images."""

    def __init__(self, num_classes: int = 10, input_size: int = INPUT_SIZE):
        self.num_classes = num_classes  # replaced by the checkpoint's own value
        self.input_size = input_size
        self.backbone = None
        self.head = None
        self.class_names: dict[int, str] = {}
        self.checkpoint_path: Optional[str] = None
        self.meta: dict = {}

    @classmethod
    def from_registry(cls, checkpoint_dir, target: str, ref: str = "production") -> "FinetuneInference":
        """Load the version an alias (or a version id) points to."""
        engine = cls()
        path = resolve(checkpoint_dir, target, ref)
        if not engine.load_checkpoint(path):
            raise RuntimeError(f"could not load {path}")
        return engine

    @property
    def device(self) -> str:
        return str(jax.devices()[0])

    @property
    def version(self) -> Optional[str]:
        return self.meta.get("version")

    def load_checkpoint(self, checkpoint_path, class_mapping: Optional[dict] = None) -> bool:
        """Verify, load onto the default device and warm up. Returns False (and
        stays unloaded) if files are missing, altered, or don't match the model."""
        path = Path(checkpoint_path)
        meta_path = Path(f"{path}.meta.json")
        if not path.is_file() or not meta_path.is_file():
            return False
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("format_version") != FORMAT_VERSION or meta.get("architecture") != "resnet18":
                return False
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                print(f"refusing {path}: sha256 does not match its metadata")
                return False
            num_classes, input_size = int(meta["num_classes"]), int(meta["input_size"])
            stored_backbone = meta["backbone"]["stored_in_checkpoint"]
            template = {"head": head_template(num_classes)}
            if stored_backbone:
                template["backbone"] = backbone_template()
            state = serialization.from_bytes(template, data)
            _check_tree(template, state)
            name = meta["backbone"]["name"]
            if meta["backbone"]["revision"] != PRETRAINED[name]["revision"]:
                return False
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            print(f"cannot load {path}: {exc}")
            return False

        device = jax.devices()[0]
        self.backbone = jax.device_put(state["backbone"], device) if stored_backbone else shared_backbone(name, device)
        self.head = jax.device_put(state["head"], device)
        self.num_classes, self.input_size, self.meta = num_classes, input_size, meta
        self.class_names = class_mapping or {int(k): v for k, v in meta["class_names"].items()}
        self.checkpoint_path = str(path)
        self.predict_array(np.zeros((1, input_size, input_size, 3), np.float32))  # compile now, not on a request
        return True

    def predict_array(self, images: np.ndarray) -> np.ndarray:
        """Preprocessed (N, H, W, 3) batch -> (N, num_classes) probabilities."""
        if self.head is None:
            raise RuntimeError("no checkpoint loaded")
        return np.asarray(_serve_probs(self.backbone, self.head, jnp.asarray(images)))

    def _result(self, probs: np.ndarray, top_k: int) -> dict:
        top = np.argsort(-probs)[:top_k]
        return {
            "status": "success",
            "predictions": [{"class_index": int(i), "class_name": self.class_names.get(int(i), f"class_{i}"),
                             "confidence": float(probs[i]), "percentage": float(probs[i] * 100)} for i in top],
            "num_classes": self.num_classes,
            "image_size": self.input_size,
            "checkpoint": self.checkpoint_path,
            "version": self.version,
            "device": self.device,
        }

    def predict(self, image_bytes: bytes, return_top_k: int = 3) -> dict:
        if self.head is None:
            return {"status": "error", "message": "no checkpoint loaded; call load_checkpoint() first"}
        try:
            image = preprocess_image(image_bytes, self.input_size)
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}
        return self._result(self.predict_array(image[None])[0], return_top_k)

    def predict_batch(self, images: list[bytes], return_top_k: int = 3) -> list[dict]:
        """Many images at once, padded to a fixed batch size (1, 8 or 32) so the
        compiled function is reused. Undecodable images get an error entry."""
        if self.head is None:
            return [{"status": "error", "message": "no checkpoint loaded"} for _ in images]
        results: list[Optional[dict]] = [None] * len(images)
        arrays, positions = [], []
        for i, data in enumerate(images):
            try:
                arrays.append(preprocess_image(data, self.input_size))
                positions.append(i)
            except ValueError as exc:
                results[i] = {"status": "error", "message": str(exc)}
        largest = SERVING_BATCH_SIZES[-1]
        for start in range(0, len(arrays), largest):
            chunk = np.stack(arrays[start:start + largest])
            size = next(s for s in SERVING_BATCH_SIZES if s >= len(chunk))
            padded = np.concatenate([chunk, np.zeros((size - len(chunk), *chunk.shape[1:]), np.float32)])
            probs = self.predict_array(padded)[:len(chunk)]
            for pos, p in zip(positions[start:start + largest], probs):
                results[pos] = self._result(p, return_top_k)
        return results
