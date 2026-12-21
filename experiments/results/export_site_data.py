"""Export experiment results for the project site (site/data, site/img).

    python experiments/results/export_site_data.py detector   # needs torch, torchvision, matplotlib, pillow
    python experiments/results/export_site_data.py finetune   # needs experiments/requirements.txt

Both read data/beans; create it with `python -m experiments.fetch_beans`.
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
SITE = REPO / "site"
BEANS = REPO / "data" / "beans"
PHOTO = BEANS / "test" / "angular_leaf_spot" / "0.jpg"


def write_js(name: str, data: dict) -> None:
    """A plain script instead of JSON, so the page also works when opened from disk."""
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    body = json.dumps(data, separators=(",", ":"))
    (SITE / "data" / f"{name}.js").write_text(f"window.SENTINEL_{name.upper()}={body};\n")


def test_images() -> list[tuple[Path, str]]:
    return [(f, d.name) for d in sorted((BEANS / "test").iterdir()) for f in sorted(d.iterdir())]


def detector() -> None:
    import matplotlib
    import numpy as np
    import torch
    import torchvision.transforms.functional as TF
    from PIL import Image
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights, fasterrcnn_resnet50_fpn
    from torchvision.ops import boxes as box_ops

    from experiments.frcnn_stages import energy

    img_dir = SITE / "img"
    img_dir.mkdir(parents=True, exist_ok=True)
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
    cats = weights.meta["categories"]
    model = fasterrcnn_resnet50_fpn(weights=weights).eval()
    photo = Image.open(PHOTO).convert("RGB")
    img = TF.to_tensor(photo)
    photo.save(img_dir / "leaf.webp", quality=82)

    def heat(name: str, values: torch.Tensor) -> None:
        rgb = matplotlib.colormaps["magma"](values.numpy())[..., :3]
        Image.fromarray((rgb * 255).astype(np.uint8)).save(img_dir / f"{name}.webp", quality=80)

    with torch.inference_mode():
        images, _ = model.transform([img])
        size = images.image_sizes[0]
        c = model.backbone.body(images.tensors)
        p = model.backbone.fpn(c)
        for name, f in zip(("c2", "c3", "c4", "c5"), c.values()):
            heat(name, energy(f[0]))
        for name, f in zip(("p2", "p3", "p4", "p5", "p6"), p.values()):
            heat(name, energy(f[0]))
        objectness, _ = model.rpn.head(list(p.values()))
        for i, o in enumerate(objectness):
            heat(f"o{i + 2}", torch.sigmoid(o[0]).max(dim=0).values)

        proposals, _ = model.rpn(images, p)
        roi = model.roi_heads
        logits, deltas = roi.box_predictor(roi.box_head(roi.box_roi_pool(p, proposals, images.image_sizes)))
        probs = logits.softmax(-1)
        refined = box_ops.clip_boxes_to_image(roi.box_coder.decode(deltas, proposals), size)
        cand = (probs[:, 1:] > roi.score_thresh).nonzero()
        scale = photo.width / size[1]
        candidates = sorted(
            ([cats[k + 1], round(probs[i, k + 1].item(), 4), [round(v * scale, 2) for v in refined[i, k + 1].tolist()]]
             for i, k in cand.tolist()), key=lambda r: -r[1])
        final = model([img])[0]

    write_js("detector", {
        "size": photo.width, "candidates": candidates,
        "proposals": [[round(v * scale, 1) for v in b] for b in proposals[0][:200].tolist()],
        "reference": [[cats[k], round(s, 4)] for k, s in zip(final["labels"].tolist(), final["scores"].tolist())]})

    files = test_images()
    sheet = Image.new("RGB", (16 * 96, -(-len(files) // 16) * 96))
    for i, (f, _) in enumerate(files):
        sheet.paste(Image.open(f).convert("RGB").resize((96, 96), Image.LANCZOS), (i % 16 * 96, i // 16 * 96))
    sheet.save(img_dir / "test-set.webp", quality=72)
    print(f"{len(candidates)} candidates, {len(final['boxes'])} final boxes, {len(files)} tiles")


def finetune() -> None:
    from experiments import jax_train

    with tempfile.TemporaryDirectory() as out:
        run = jax_train.run_finetuning(BEANS / "train", target_object="beans", steps=30, checkpoint_dir=out)
        assert run["status"] == "success", run
        engine = jax_train.FinetuneInference()
        assert engine.load_checkpoint(run["best_checkpoint"])
        rows = []
        for f, label in test_images():
            top = engine.predict(f.read_bytes(), return_top_k=1)["predictions"][0]
            rows.append([label, top["class_name"], round(float(top["confidence"]), 3)])
    correct = sum(a == b for a, b, _ in rows)
    write_js("finetune", {
        **{k: [round(float(v), 4) for v in run[f"{k}_history"]] for k in ("train_loss", "val_loss", "train_acc", "val_acc")},
        "best_epoch": run["best_epoch"], "test": rows})
    print(f"best epoch {run['best_epoch']}, held-out {correct}/{len(rows)} = {correct / len(rows):.3f}")


if __name__ == "__main__":
    {"detector": detector, "finetune": finetune}[sys.argv[1]]()
