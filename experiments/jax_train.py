"""Fine-tune a pretrained ResNet-18 (JAX/Flax) on your own images.

    from experiments import jax_train
    result = jax_train.run_finetuning("data/my_objects", target_object="my_objects")
    engine = jax_train.FinetuneInference()
    engine.load_checkpoint(result["best_checkpoint"])
    engine.predict(open("photo.jpg", "rb").read())

Pretrained weights: Microsoft's ImageNet-1k ResNet-18 (microsoft/resnet-18 on the
Hugging Face Hub), fetched over HTTPS at a pinned revision, checked against a
SHA-256 and cached in $MODEL_DIR/jax (default ~/.cache/sentinel/models/jax).
The PyTorch tensors are mapped into the Flax ResNet below; no torch or
transformers install is needed.

Dataset layout: dataset_dir/<class_name>/<images>. One label per image.

Fine-tuning replaces the 1000-class ImageNet head with a new head for your
classes. By default only the head trains (fast, works with tens of images);
train_backbone=True also updates the backbone at a 10x lower learning rate.
BatchNorm statistics stay at their ImageNet values in both modes, which is the
stable choice for small batches.

Checkpoints: <checkpoint_dir>/<target>_best.ckpt (msgpack of all variables,
flax.serialization) plus <checkpoint>.meta.json (classes, input size, source
weights). FinetuneInference.load_checkpoint() rebuilds the model from those.
Arrays go to JAX's default device: the GPU when a CUDA build of jaxlib is
installed, otherwise the CPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax import serialization

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FORMAT_VERSION = 1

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
FEATURE_DIM = WIDTHS[-1]


def _head(num_classes: int) -> nn.Dense:
    return nn.Dense(num_classes, name="head")


def _logits(variables: dict, images, num_classes: int):
    feats = BACKBONE.apply(variables["backbone"], images)
    return _head(num_classes).apply({"params": variables["head"]}, feats)


# --- Pretrained weights ----------------------------------------------------------

def _cache_dir() -> Path:
    base = os.environ.get("MODEL_DIR") or str(Path.home() / ".cache" / "sentinel" / "models")
    return Path(base) / "jax"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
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
        if path.is_file() and _sha256(path) == expected:
            continue
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{filename}"
        fd, tmp = tempfile.mkstemp(dir=target, prefix=f".{filename}.")
        try:
            with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            actual = _sha256(Path(tmp))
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


def load_pretrained(name: str = "resnet18", imagenet_head: bool = False,
                    cache_dir: Optional[Path] = None) -> dict:
    """Pretrained variables {'backbone': {...}, 'head': {...} | None} (+ ImageNet labels)."""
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
    _check_tree(_template(None)["backbone"], loaded)
    result = {"backbone": loaded, "head": None, "labels": None}
    if imagenet_head:
        result["head"] = {"kernel": tensors["classifier.1.weight"].T, "bias": tensors["classifier.1.bias"]}
        id2label = json.loads((folder / "config.json").read_text())["id2label"]
        result["labels"] = {int(k): v for k, v in id2label.items()}
    return result


def _check_tree(template, loaded) -> None:
    """Fail loudly if the mapped weights don't match the Flax model exactly."""
    want = {"/".join(str(getattr(k, "key", k)) for k in path): leaf.shape
            for path, leaf in jax.tree_util.tree_flatten_with_path(template)[0]}
    got = {"/".join(str(getattr(k, "key", k)) for k in path): leaf.shape
           for path, leaf in jax.tree_util.tree_flatten_with_path(loaded)[0]}
    if want != got:
        missing = sorted(set(want) - set(got))[:5]
        extra = sorted(set(got) - set(want))[:5]
        bad = sorted(k for k in set(want) & set(got) if want[k] != got[k])[:5]
        raise RuntimeError(f"pretrained weights do not fit the model: missing={missing} "
                           f"unexpected={extra} wrong_shape={bad}")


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


def load_raw_dataset(dataset_dir) -> tuple[list[bytes], list[int], dict[int, str]]:
    """dataset_dir/<class_name>/<images> -> (image bytes, labels, {index: class name})."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise ValueError(f"dataset directory not found: {dataset_dir}")
    class_dirs = sorted(d for d in root.iterdir() if d.is_dir())
    if len(class_dirs) < 2:
        raise ValueError(f"need at least 2 class folders in {dataset_dir}, found {len(class_dirs)}")
    images, labels = [], []
    for index, folder in enumerate(class_dirs):
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                images.append(path.read_bytes())
                labels.append(index)
    if not images:
        raise ValueError(f"no images under {dataset_dir}")
    return images, labels, {i: d.name for i, d in enumerate(class_dirs)}


def _decode_all(images: list[bytes], labels: list[int], size: int):
    arrays, kept, skipped = [], [], 0
    for data, label in zip(images, labels):
        try:
            arrays.append(preprocess_image(data, size))
            kept.append(label)
        except ValueError:
            skipped += 1
    if not arrays:
        raise ValueError("none of the images could be decoded")
    return np.stack(arrays), np.asarray(kept, np.int32), skipped


# --- Checkpoints -----------------------------------------------------------------

def _write_atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


def save_checkpoint(path, variables: dict, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"backbone": variables["backbone"], "head": variables["head"]}
    _write_atomic(path, serialization.to_bytes(jax.device_get(state)))
    _write_atomic(Path(f"{path}.meta.json"), json.dumps(meta, indent=2).encode())


def _template(num_classes: Optional[int]) -> dict:
    """Shapes only (jax.eval_shape): no weights are computed, so this is fast."""
    key = jax.random.PRNGKey(0)
    backbone = jax.eval_shape(BACKBONE.init, key, jnp.zeros((1, INPUT_SIZE, INPUT_SIZE, 3)))
    head = None
    if num_classes:
        head = jax.eval_shape(_head(num_classes).init, key, jnp.zeros((1, FEATURE_DIM)))["params"]
    return {"backbone": backbone, "head": head}


# --- Fine-tuning -----------------------------------------------------------------

def run_finetuning(dataset_dir=None, target_object: str = "model", steps: int = 30,
                   batch_size: int = 16, num_classes: Optional[int] = None,
                   image_size: int = INPUT_SIZE, *, image_bytes: Optional[list] = None,
                   labels=None, class_names: Optional[dict] = None,
                   enable_validation: bool = True, validation_split: float = 0.2,
                   enable_early_stopping: bool = False, patience: int = 3,
                   learning_rate: Optional[float] = None, train_backbone: bool = False,
                   checkpoint_dir: str = "finetuned_models", seed: int = 0,
                   pretrained: str = "resnet18", **_ignored) -> dict:
    """Fine-tune the pretrained backbone on labelled images and save the best model.

    Give either dataset_dir (one folder per class) or image_bytes + labels
    (integer labels; class_names optional). `steps` is the number of epochs.
    learning_rate defaults to 1e-2 for the head alone, 1e-3 with the backbone.
    With the backbone frozen, features of every image (and its mirror image)
    are computed once, so each epoch only trains the head and takes milliseconds.
    Returns metrics and `best_checkpoint`; status is "error" with a message on
    bad input (nothing is saved in that case).
    """
    if learning_rate is None:
        learning_rate = 1e-3 if train_backbone else 1e-2
    if image_size != INPUT_SIZE:
        return {"status": "error", "message": f"image_size must be {INPUT_SIZE} for {pretrained}"}
    try:
        if image_bytes is not None:
            raw, raw_labels = list(image_bytes), [int(x) for x in labels]
            if len(raw) != len(raw_labels):
                raise ValueError("image_bytes and labels differ in length")
            names = dict(class_names or {})
        elif dataset_dir is not None:
            raw, raw_labels, names = load_raw_dataset(dataset_dir)
        else:
            raise ValueError("pass dataset_dir or image_bytes + labels")
        images, y, skipped = _decode_all(raw, raw_labels, image_size)
    except ValueError as exc:
        return {"status": "error", "message": str(exc)}

    n_classes = num_classes or int(y.max()) + 1
    if y.max() >= n_classes:
        return {"status": "error", "message": f"label {int(y.max())} >= num_classes={n_classes}"}
    names = {i: names.get(i, f"class_{i}") for i in range(n_classes)}

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    n_val = int(round(len(y) * validation_split)) if enable_validation else 0
    n_val = min(n_val, len(y) - 1)
    val_idx, train_idx = order[:n_val], order[n_val:]

    weights = load_pretrained(pretrained)
    head_params = _head(n_classes).init(jax.random.PRNGKey(seed), jnp.zeros((1, FEATURE_DIM)))["params"]
    device = jax.devices()[0]
    backbone_vars = jax.device_put(weights["backbone"], device)
    params = {"backbone": backbone_vars["params"], "head": head_params}
    batch_stats = backbone_vars["batch_stats"]

    if train_backbone:
        tx = optax.multi_transform(
            {"backbone": optax.adam(learning_rate * 0.1), "head": optax.adam(learning_rate)},
            {"backbone": "backbone", "head": "head"})
        trainable = params
    else:
        tx = optax.adam(learning_rate)
        trainable = params["head"]
    opt_state = tx.init(trainable)

    extract = jax.jit(lambda x: BACKBONE.apply({"params": params["backbone"], "batch_stats": batch_stats}, x))
    features = mirrored = None
    if not train_backbone:  # the backbone never changes: run it once per image
        def run(arr):
            return np.concatenate([np.asarray(extract(jnp.asarray(arr[i:i + batch_size])))
                                   for i in range(0, len(arr), batch_size)])
        features = run(images)
        mirrored = run(images[:, :, ::-1, :])

    def loss_fn(p, x, labels_):
        if train_backbone:
            variables = {"backbone": {"params": p["backbone"], "batch_stats": batch_stats}, "head": p["head"]}
            logits = _logits(variables, x, n_classes)
        else:  # x is already the backbone features
            logits = _head(n_classes).apply({"params": p}, x)
        loss = optax.softmax_cross_entropy_with_integer_labels(logits, labels_).mean()
        return loss, jnp.mean(jnp.argmax(logits, -1) == labels_)

    @jax.jit
    def train_step(p, state, x, labels_):
        (loss, acc), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, x, labels_)
        updates, state = tx.update(grads, state, p)
        return optax.apply_updates(p, updates), state, loss, acc

    eval_step = jax.jit(loss_fn)

    def batches(idx, shuffle: bool, augment: bool):
        idx = rng.permutation(idx) if shuffle else idx
        for start in range(0, len(idx), batch_size):
            pick = idx[start:start + batch_size]
            flip = rng.random(len(pick)) < 0.5 if augment else np.zeros(len(pick), bool)  # random mirroring
            if train_backbone:
                x = np.where(flip[:, None, None, None], images[pick][:, :, ::-1, :], images[pick])
            else:
                x = np.where(flip[:, None], mirrored[pick], features[pick])
            yield jnp.asarray(x), jnp.asarray(y[pick])

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best = {"loss": float("inf"), "epoch": None, "params": None}
    bad_epochs, stopped_at = 0, None
    started = time.time()
    for epoch in range(1, steps + 1):
        losses, accs, sizes = [], [], []
        for x, labels_ in batches(train_idx, shuffle=True, augment=True):
            trainable, opt_state, loss, acc = train_step(trainable, opt_state, x, labels_)
            losses.append(float(loss)); accs.append(float(acc)); sizes.append(len(labels_))
        history["train_loss"].append(float(np.average(losses, weights=sizes)))
        history["train_acc"].append(float(np.average(accs, weights=sizes)))

        if len(val_idx):
            losses, accs, sizes = [], [], []
            for x, labels_ in batches(val_idx, shuffle=False, augment=False):
                loss, acc = eval_step(trainable, x, labels_)
                losses.append(float(loss)); accs.append(float(acc)); sizes.append(len(labels_))
            score = float(np.average(losses, weights=sizes))
            history["val_loss"].append(score)
            history["val_acc"].append(float(np.average(accs, weights=sizes)))
        else:
            score = history["train_loss"][-1]

        if score < best["loss"]:
            best = {"loss": score, "epoch": epoch, "params": jax.device_get(trainable)}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if enable_early_stopping and bad_epochs >= patience:
                stopped_at = epoch
                break

    final = best["params"]
    variables = {
        "backbone": {"params": final["backbone"] if train_backbone else jax.device_get(params["backbone"]),
                     "batch_stats": jax.device_get(batch_stats)},
        "head": final["head"] if train_backbone else final,
    }
    checkpoint = Path(checkpoint_dir) / f"{target_object}_best.ckpt"
    meta = {
        "format_version": FORMAT_VERSION,
        "architecture": "resnet18",
        "pretrained": {"repo": PRETRAINED[pretrained]["repo"], "revision": PRETRAINED[pretrained]["revision"]},
        "num_classes": n_classes,
        "input_size": image_size,
        "class_names": {str(k): v for k, v in names.items()},
        "train_backbone": train_backbone,
        "best_epoch": best["epoch"],
        "best_score": best["loss"],
        "score_metric": "val_loss" if len(val_idx) else "train_loss",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    save_checkpoint(checkpoint, variables, meta)

    return {
        "status": "success",
        "best_checkpoint": str(checkpoint),
        "best_epoch": best["epoch"],
        "epochs_trained": len(history["train_loss"]),
        "stopping_epoch": stopped_at,
        "final_train_loss": history["train_loss"][-1],
        "final_train_accuracy": history["train_acc"][-1],
        "train_loss_history": history["train_loss"],
        "train_acc_history": history["train_acc"],
        "validation_enabled": bool(len(val_idx)),
        "best_val_loss": best["loss"] if len(val_idx) else None,
        "final_val_accuracy": history["val_acc"][-1] if history["val_acc"] else None,
        "val_loss_history": history["val_loss"],
        "val_acc_history": history["val_acc"],
        "num_classes": n_classes,
        "class_names": names,
        "total_images": int(len(y)),
        "train_images": int(len(train_idx)),
        "val_images": int(len(val_idx)),
        "skipped_files": skipped,
        "train_backbone": train_backbone,
        "device": str(device),
        "seconds": round(time.time() - started, 2),
    }


# --- Inference -------------------------------------------------------------------

class FinetuneInference:
    """Loads a checkpoint written by run_finetuning() and classifies images."""

    def __init__(self, num_classes: int = 10, input_size: int = INPUT_SIZE):
        self.num_classes = num_classes  # replaced by the checkpoint's own value
        self.input_size = input_size
        self.variables = None
        self.class_names: dict[int, str] = {}
        self.checkpoint_path: Optional[str] = None
        self.meta: dict = {}
        self._forward = None

    @property
    def device(self) -> str:
        return str(jax.devices()[0])

    def load_checkpoint(self, checkpoint_path, class_mapping: Optional[dict] = None) -> bool:
        """Read the weights onto the default device and compile the model.
        Returns False (and stays unloaded) if the files are missing or don't match."""
        path = Path(checkpoint_path)
        meta_path = Path(f"{path}.meta.json")
        if not path.is_file() or not meta_path.is_file():
            return False
        try:
            meta = json.loads(meta_path.read_text())
            if meta.get("format_version") != FORMAT_VERSION or meta.get("architecture") != "resnet18":
                return False
            num_classes, input_size = int(meta["num_classes"]), int(meta["input_size"])
            state = serialization.from_bytes(_template(num_classes), path.read_bytes())
        except (ValueError, KeyError, TypeError) as exc:
            print(f"cannot load {path}: {exc}")
            return False

        self.variables = jax.device_put(state, jax.devices()[0])
        self.num_classes, self.input_size, self.meta = num_classes, input_size, meta
        self.class_names = class_mapping or {int(k): v for k, v in meta["class_names"].items()}
        self.checkpoint_path = str(path)
        self._forward = jax.jit(lambda v, x: jax.nn.softmax(_logits(v, x, num_classes)))
        self._forward(self.variables, jnp.zeros((1, input_size, input_size, 3))).block_until_ready()
        return True

    def predict_array(self, images: np.ndarray) -> np.ndarray:
        """Preprocessed (N, H, W, 3) batch -> (N, num_classes) probabilities."""
        if self.variables is None:
            raise RuntimeError("no checkpoint loaded")
        return np.asarray(self._forward(self.variables, jnp.asarray(images)))

    def predict(self, image_bytes: bytes, return_top_k: int = 3) -> dict:
        if self.variables is None:
            return {"status": "error", "message": "no checkpoint loaded; call load_checkpoint() first"}
        try:
            image = preprocess_image(image_bytes, self.input_size)
        except ValueError as exc:
            return {"status": "error", "message": str(exc)}
        probs = self.predict_array(image[None])[0]
        top = np.argsort(-probs)[:return_top_k]
        return {
            "status": "success",
            "predictions": [{"class_index": int(i), "class_name": self.class_names.get(int(i), f"class_{i}"),
                             "confidence": float(probs[i]), "percentage": float(probs[i] * 100)} for i in top],
            "num_classes": self.num_classes,
            "image_size": self.input_size,
            "checkpoint": self.checkpoint_path,
            "device": self.device,
        }
