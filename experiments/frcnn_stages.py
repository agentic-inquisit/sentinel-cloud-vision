#!/usr/bin/env python3
"""
frcnn_stages.py - run torchvision's Faster R-CNN (ResNet-50 + FPN) one stage at a
time and save a picture of what the image looks like at every stage.

Stages (same order as the "Inside three object-detector pipelines" page):
  1 Input        normalise -> resize (short side 800) -> pad to /32
  2 Backbone     ResNet-50 stem, C2, C3, C4, C5
  3 Neck         FPN: lateral 1x1 + top-down + 3x3 smoothing -> P2..P5, P6
  4 Proposals    anchors, RPN objectness, pre-NMS top-k, RPN NMS, RoI Align
  5 Head         fc6 / fc7, class probabilities, class-specific box refinement
  6 Post-proc    score threshold, per-class NMS, top-100, rescale to original

Usage
  pip install torch torchvision matplotlib pillow
  python frcnn_stages.py street.jpg                    # writes ./frcnn_stages_out/
  python frcnn_stages.py street.jpg --out viz --display-thresh 0.6 --topk-rois 16
  python frcnn_stages.py street.jpg --random-weights    # offline smoke test, no download

Open <out>/index.html to see every figure in order with the tensor shapes.
"""
import argparse
import json
import math
import os
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection import (FasterRCNN_ResNet50_FPN_Weights,
                                          fasterrcnn_resnet50_fpn)
from torchvision.models.detection.rpn import concat_box_prediction_layers
from torchvision.ops import boxes as box_ops

LEVELS = ["P2", "P3", "P4", "P5", "P6"]
LEVEL_COL = {"P2": "#1b9e77", "P3": "#d95f02", "P4": "#7570b3", "P5": "#e7298a", "P6": "#66a61e"}
SHAPES = OrderedDict()   # name -> (shape, note) for the console table and index.html
FIGS = []                # (filename, stage, caption)


# ----------------------------------------------------------------------------- helpers
def log(name, t, note=""):
    shape = "×".join(str(s) for s in t.shape) if torch.is_tensor(t) else str(t)
    SHAPES[name] = (shape, note)


def save(fig, out, fname, stage, caption):
    fig.tight_layout()
    fig.savefig(os.path.join(out, fname), dpi=110)
    plt.close(fig)
    FIGS.append((fname, stage, caption))
    print(f"  saved {fname}")


def hwc(t):
    """CHW float tensor -> HWC numpy in [0, 1]."""
    return t.detach().permute(1, 2, 0).clamp(0, 1).cpu().numpy()


def denorm(t, tr):
    mean = torch.tensor(tr.image_mean, device=t.device)[:, None, None]
    std = torch.tensor(tr.image_std, device=t.device)[:, None, None]
    return t * std + mean


def energy(f):
    """(C, H, W) feature map -> (H, W) L2 norm across channels, scaled to [0, 1]."""
    e = f.detach().float().norm(dim=0)
    lo, hi = torch.quantile(e.flatten(), 0.01), torch.quantile(e.flatten(), 0.99)
    return ((e - lo) / (hi - lo + 1e-8)).clamp(0, 1)


def overlay(ax, img_np, m, hw, pad_hw, cmap="magma", alpha=0.55):
    """Upsample a stride-s map to the padded tensor size, crop to the real image, overlay."""
    h, w = hw
    up = F.interpolate(m[None, None].float(), size=pad_hw, mode="bilinear", align_corners=False)[0, 0]
    ax.imshow(img_np[:h, :w])
    ax.imshow(up[:h, :w].cpu().numpy(), cmap=cmap, alpha=alpha, vmin=0, vmax=1)
    ax.axis("off")


def draw_box(ax, b, color, lw=1.2, ls="-", alpha=1.0, label=None):
    x0, y0, x1, y1 = [float(v) for v in b]
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=lw, ls=ls, alpha=alpha))
    if label:
        ax.text(x0, y0 - 2, label, color="white", fontsize=7,
                bbox=dict(fc=color, ec="none", pad=1, alpha=0.85))


def crop(img_np, b, grow=0.15):
    H, W = img_np.shape[:2]
    x0, y0, x1, y1 = [float(v) for v in b]
    gw, gh = (x1 - x0) * grow, (y1 - y0) * grow
    X0, Y0 = int(max(0, x0 - gw)), int(max(0, y0 - gh))
    X1, Y1 = int(min(W, x1 + gw)), int(min(H, y1 + gh))
    if X1 - X0 < 2 or Y1 - Y0 < 2:
        return None, (0, 0)
    return img_np[Y0:Y1, X0:X1], (X0, Y0)


def class_color(i):
    return plt.cm.tab20(int(i) % 20)


# ----------------------------------------------------------------------------- stages
def stage_input(model, img, out):
    print("[1] Input")
    tr = model.transform
    normed = tr.normalize(img)
    resized, _ = tr.resize(normed, None)
    images, _ = tr([img])
    h, w = images.image_sizes[0]
    pad = images.tensors[0]
    log("input image", img, "RGB float in [0, 1]")
    log("normalised", normed, "(x − ImageNet mean) / std")
    log("resized", resized, f"short side → {tr.min_size[-1]}, long side ≤ {tr.max_size}")
    log("padded batch", images.tensors, f"padded to /{tr.size_divisible}; real area {h}×{w}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    ax[0].imshow(hwc(img)); ax[0].set_title(f"Original {img.shape[2]}×{img.shape[1]}")
    im = ax[1].imshow(normed[0].cpu().numpy(), cmap="coolwarm")
    ax[1].set_title("Normalised, R channel (mean 0.485, std 0.229)")
    fig.colorbar(im, ax=ax[1], fraction=0.035)
    ax[2].imshow(hwc(denorm(pad, tr)))
    ph, pw = pad.shape[1:]
    if pw > w:
        ax[2].add_patch(Rectangle((w, 0), pw - w, ph, fc="none", ec="red", hatch="///", lw=0))
    if ph > h:
        ax[2].add_patch(Rectangle((0, h), pw, ph - h, fc="none", ec="red", hatch="///", lw=0))
    ax[2].set_title(f"Resized {w}×{h}, padded to {pw}×{ph} (hatched = padding)")
    for a in ax:
        a.axis("off")
    save(fig, out, "01_input.png", "1 Input", "Normalise with ImageNet statistics, resize so the short side is 800 px, zero-pad to a multiple of 32.")
    return images


def stage_backbone(model, images, out):
    print("[2] Backbone (ResNet-50)")
    body = model.backbone.body
    x = images.tensors
    stem = body.maxpool(body.relu(body.bn1(body.conv1(x))))
    c = body(x)                                   # OrderedDict '0'..'3' = C2..C5
    names = ["C2", "C3", "C4", "C5"]
    log("stem (conv7×7/2 + maxpool)", stem, "stride 4")
    for n, f in zip(names, c.values()):
        log(n, f, f"stride {x.shape[-1] // f.shape[-1]}")

    img_np = hwc(denorm(x[0], model.transform))
    hw, pad_hw = images.image_sizes[0], x.shape[-2:]
    maps = [("stem", stem)] + list(zip(names, c.values()))
    fig, ax = plt.subplots(2, 5, figsize=(20, 7))
    for i, (n, f) in enumerate(maps):
        e = energy(f[0])
        ax[0, i].imshow(e.cpu().numpy(), cmap="magma"); ax[0, i].axis("off")
        ax[0, i].set_title(f"{n}  {f.shape[1]}×{f.shape[2]}×{f.shape[3]}")
        overlay(ax[1, i], img_np, e, hw, pad_hw)
    fig.suptitle("ResNet-50: channel-wise L2 energy of each stage (top) and on the image (bottom)")
    save(fig, out, "02_backbone.png", "2 Backbone", "Resolution halves and channels widen at every stage; early maps respond to edges and texture, C5 to whole objects.")

    fig, ax = plt.subplots(4, 8, figsize=(20, 10))
    for r, (n, f) in enumerate(zip(names, c.values())):
        f0 = f[0]
        top = f0.mean(dim=(1, 2)).topk(8).indices
        for j, ch in enumerate(top.tolist()):
            m = f0[ch]
            m = (m - m.min()) / (m.max() - m.min() + 1e-8)
            ax[r, j].imshow(m.cpu().numpy(), cmap="viridis"); ax[r, j].axis("off")
            ax[r, j].set_title(f"{n} ch {ch}", fontsize=8)
    fig.suptitle("Eight most active channels per stage")
    save(fig, out, "02b_backbone_channels.png", "2 Backbone", "Individual channels: what single filters respond to at each depth.")
    return c


def stage_fpn(model, c, images, out):
    print("[3] Neck (FPN)")
    p = model.backbone.fpn(c)                     # '0'..'3' = P2..P5, 'pool' = P6
    for n, f in zip(LEVELS, p.values()):
        log(n, f, "256 channels after lateral + top-down + 3×3")
    x = images.tensors
    img_np = hwc(denorm(x[0], model.transform))
    hw, pad_hw = images.image_sizes[0], x.shape[-2:]
    fig, ax = plt.subplots(3, 5, figsize=(20, 10))
    for i, (n, f) in enumerate(zip(["C2", "C3", "C4", "C5"], c.values())):
        ax[0, i].imshow(energy(f[0]).cpu().numpy(), cmap="magma"); ax[0, i].set_title(f"{n} (backbone)")
    ax[0, 4].text(0.5, 0.5, "P6 = max-pool(P5)\nused only by the RPN", ha="center", va="center")
    for i, (n, f) in enumerate(zip(LEVELS, p.values())):
        e = energy(f[0])
        ax[1, i].imshow(e.cpu().numpy(), cmap="magma"); ax[1, i].set_title(f"{n}  {f.shape[2]}×{f.shape[3]}×256")
        overlay(ax[2, i], img_np, e, hw, pad_hw)
    for a in ax.flat:
        a.axis("off")
    fig.suptitle("FPN pushes C5 semantics down: compare C2 (texture) with P2 (object-aware)")
    save(fig, out, "03_fpn.png", "3 Neck", "Top: backbone maps. Middle: FPN outputs, all 256-ch. Bottom: FPN energy on the image.")
    return p


def stage_rpn(model, p, images, out):
    print("[4a] RPN")
    rpn = model.rpn
    feats = list(p.values())
    obj_l, reg_l = rpn.head(feats)                       # per level: (1, A, H, W), (1, 4A, H, W)
    anchors = rpn.anchor_generator(images, feats)[0]      # (N, 4), location-major then anchor
    shapes_l = [o[0].shape for o in obj_l]
    n_per = [s[0] * s[1] * s[2] for s in shapes_l]
    obj, deltas = concat_box_prediction_layers(obj_l, reg_l)
    props = rpn.box_coder.decode(deltas.detach(), [anchors]).view(1, -1, 4)
    boxes, scores = rpn.filter_proposals(props, obj, images.image_sizes, n_per)
    proposals, prop_scores = boxes[0], scores[0]
    log("anchors", anchors, " + ".join(f"{n}" for n in n_per) + " per level")
    for n, o, r in zip(LEVELS, obj_l, reg_l):
        log(f"RPN objectness {n}", o, "3 anchors per location")
        log(f"RPN deltas {n}", r, "4 deltas × 3 anchors")
    log("proposals after RPN NMS", proposals, f"NMS IoU {rpn.nms_thresh}, keep {rpn.post_nms_top_n()}")

    # pre-NMS top-k per level (what filter_proposals does before NMS)
    pre_n = rpn.pre_nms_top_n()
    flat = obj.detach().view(-1)
    idx, off = [], 0
    for n in n_per:
        k = min(pre_n, n)
        idx.append(flat[off:off + n].topk(k).indices + off)
        off += n
    idx = torch.cat(idx)
    pre_boxes = box_ops.clip_boxes_to_image(props[0][idx], images.image_sizes[0])
    pre_scores = torch.sigmoid(flat[idx])
    log("pre-NMS candidates", pre_boxes, f"top {pre_n} per level")

    x = images.tensors
    img_np = hwc(denorm(x[0], model.transform))
    hw, pad_hw = images.image_sizes[0], x.shape[-2:]

    # anchors at the image centre, one colour per level
    fig, ax = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax[0].imshow(img_np[:hw[0], :hw[1]])
    off = 0
    for n, s in zip(LEVELS, shapes_l):
        A, H, W = s
        a = anchors[off:off + A * H * W].view(H, W, A, 4)
        hc = min(H - 1, int(H * hw[0] / pad_hw[0] / 2))
        wc = min(W - 1, int(W * hw[1] / pad_hw[1] / 2))
        for k in range(A):
            draw_box(ax[0], a[hc, wc, k], LEVEL_COL[n], lw=1.6)
        off += A * H * W
    ax[0].set_title("The 3 anchors (ratios 0.5, 1, 2) at the centre location of each level")
    ax[0].axis("off")
    ax[1].barh(LEVELS[::-1], n_per[::-1], color=[LEVEL_COL[n] for n in LEVELS[::-1]])
    for i, v in enumerate(n_per[::-1]):
        ax[1].text(v, i, f" {v:,}", va="center")
    ax[1].set_title(f"Anchors per level, total {sum(n_per):,}")
    ax[1].spines[["top", "right"]].set_visible(False)
    save(fig, out, "04a_anchors.png", "4 Proposals", "Anchor sizes 32 → 512 px from P2 → P6; every location gets 3 aspect ratios.")

    # objectness maps
    fig, ax = plt.subplots(2, 5, figsize=(20, 7))
    for i, (n, o) in enumerate(zip(LEVELS, obj_l)):
        m = torch.sigmoid(o[0]).max(dim=0).values
        ax[0, i].imshow(m.cpu().numpy(), cmap="inferno", vmin=0, vmax=1); ax[0, i].axis("off")
        ax[0, i].set_title(f"{n} objectness (max of 3 anchors)")
        overlay(ax[1, i], img_np, m, hw, pad_hw, cmap="inferno")
    save(fig, out, "04b_rpn_objectness.png", "4 Proposals", "RPN objectness: P2 lights up small things, P5/P6 large ones.")

    # pre-NMS vs post-NMS
    fig, ax = plt.subplots(1, 2, figsize=(18, 7))
    for a in ax:
        a.imshow(img_np[:hw[0], :hw[1]]); a.axis("off")
    order = pre_scores.argsort(descending=True)[:400]
    for i in order.tolist():
        draw_box(ax[0], pre_boxes[i], "yellow", lw=0.5, alpha=0.5)
    ax[0].set_title(f"Before RPN NMS: {len(pre_boxes):,} candidates (top 400 drawn)")
    cmap = plt.cm.viridis
    for i in range(min(60, len(proposals)) - 1, -1, -1):
        draw_box(ax[1], proposals[i], cmap(float(prop_scores[i])), lw=1.4)
    ax[1].set_title(f"After NMS {rpn.nms_thresh}: {len(proposals):,} proposals (top 60 drawn, colour = score)")
    save(fig, out, "04c_rpn_proposals.png", "4 Proposals", "First NMS pass: class-agnostic, IoU 0.7, cuts the candidates to the proposal budget.")
    return proposals, prop_scores


def stage_roi_align(model, p, proposals, images, out, topk):
    print("[4b] RoI Align")
    roi = model.roi_heads
    pooled = roi.box_roi_pool(p, [proposals], images.image_sizes)     # (N, 256, 7, 7)
    log("RoI Align output", pooled, "7×7 bins, bilinear, sampling ratio 2")
    wh = (proposals[:, 2:] - proposals[:, :2]).clamp(min=1)
    lvl = torch.floor(4 + torch.log2(torch.sqrt(wh[:, 0] * wh[:, 1]) / 224) + 1e-6).clamp(2, 5).long()
    counts = [(lvl == k).sum().item() for k in range(2, 6)]

    x = images.tensors
    img_np = hwc(denorm(x[0], model.transform))
    hw = images.image_sizes[0]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [1.6, 1]})
    ax[0].imshow(img_np[:hw[0], :hw[1]]); ax[0].axis("off")
    for i in range(min(200, len(proposals)) - 1, -1, -1):
        draw_box(ax[0], proposals[i], LEVEL_COL[f"P{int(lvl[i])}"], lw=0.9, alpha=0.8)
    ax[0].set_title("Top 200 proposals coloured by the FPN level RoI Align reads from")
    ax[1].bar(LEVELS[:4], counts, color=[LEVEL_COL[n] for n in LEVELS[:4]])
    for i, v in enumerate(counts):
        ax[1].text(i, v, f"{v}", ha="center", va="bottom")
    ax[1].set_title("k = ⌊4 + log2(√(wh)/224)⌋, clamped to P2–P5")
    ax[1].spines[["top", "right"]].set_visible(False)
    save(fig, out, "04d_roi_levels.png", "4 Proposals", "Small proposals read fine maps, large ones coarse maps.")

    n = min(topk, len(proposals))
    cols = 4
    rows = max(1, math.ceil(n / cols))
    fig, ax = plt.subplots(rows, cols * 2, figsize=(cols * 4.4, rows * 2.4))
    ax = np.atleast_2d(ax)
    for i in range(rows * cols):
        a_img, a_map = ax[i // cols, (i % cols) * 2], ax[i // cols, (i % cols) * 2 + 1]
        a_img.axis("off"); a_map.axis("off")
        if i >= n:
            continue
        c, _ = crop(img_np, proposals[i], grow=0)
        if c is not None:
            a_img.imshow(c)
        a_img.set_title(f"RoI {i}  → P{int(lvl[i])}", fontsize=8)
        a_map.imshow(energy(pooled[i]).cpu().numpy(), cmap="magma", vmin=0, vmax=1)
        a_map.set_title("256×7×7 energy", fontsize=8)
    save(fig, out, "04e_roi_align.png", "4 Proposals", "Each proposal becomes a fixed 256×7×7 tensor, whatever its size.")
    return pooled


def stage_head(model, pooled, proposals, images, out, cats, topk):
    print("[5] Box head")
    roi = model.roi_heads
    bh = roi.box_head
    flat = pooled.flatten(1)
    fc6 = F.relu(bh.fc6(flat))
    fc7 = F.relu(bh.fc7(fc6))
    logits, breg = roi.box_predictor(fc7)
    probs = F.softmax(logits, -1)
    log("flatten", flat, "256·7·7 = 12,544")
    log("fc6", fc6, "ReLU")
    log("fc7", fc7, "ReLU")
    log("class logits", logits, f"{logits.shape[1]} incl. background")
    log("box deltas", breg, "class-specific (4 per class)")

    refined = roi.box_coder.decode(breg, [proposals])                 # (N, C, 4)
    refined = box_ops.clip_boxes_to_image(refined, images.image_sizes[0])
    fg = probs[:, 1:]
    best_p, best_c = fg.max(dim=1)
    best_c = best_c + 1
    order = best_p.argsort(descending=True)[:topk]

    x = images.tensors
    img_np = hwc(denorm(x[0], model.transform))
    cols = 4
    rows = max(1, math.ceil(len(order) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.4))
    ax = np.atleast_2d(ax)
    for a in ax.flat:
        a.axis("off")
    for j, i in enumerate(order.tolist()):
        a = ax[j // cols, j % cols]
        cimg, (X0, Y0) = crop(img_np, torch.stack([torch.minimum(proposals[i, :2], refined[i, best_c[i], :2]),
                                                   torch.maximum(proposals[i, 2:], refined[i, best_c[i], 2:])]).flatten())
        if cimg is None:
            continue
        a.imshow(cimg)
        sh = torch.tensor([X0, Y0, X0, Y0], device=proposals.device, dtype=proposals.dtype)
        draw_box(a, proposals[i] - sh, "white", lw=1.4, ls="--")
        draw_box(a, refined[i, best_c[i]] - sh, "lime", lw=1.8)
        top3 = probs[i].topk(3)
        txt = ", ".join(f"{cats[c]} {v:.2f}" for v, c in zip(top3.values.tolist(), top3.indices.tolist()))
        a.set_title(txt, fontsize=8)
    fig.suptitle("Box head: dashed = RPN proposal, green = refined box for the top class; title = top-3 softmax")
    save(fig, out, "05a_head_rois.png", "5 Head", "fc6 → fc7 → 91-way softmax and class-specific box deltas, for the most confident RoIs.")

    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    ax[0].hist(probs[:, 0].cpu().numpy(), bins=40, color="#555")
    ax[0].set_title("Background probability over all RoIs")
    ax[1].hist(best_p.cpu().numpy(), bins=40, color="#2a9d8f")
    ax[1].set_title("Best foreground probability over all RoIs")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    save(fig, out, "05b_head_scores.png", "5 Head", "Most RoIs are background; only a few are confidently an object.")
    return logits, breg


def stage_post(model, logits, breg, proposals, images, img, out, cats, thresh):
    print("[6] Post-processing")
    roi = model.roi_heads
    boxes, scores, labels = roi.postprocess_detections(logits, breg, [proposals], images.image_sizes)
    dets = model.transform.postprocess([{"boxes": boxes[0], "scores": scores[0], "labels": labels[0]}],
                                       images.image_sizes, [tuple(img.shape[-2:])])[0]

    probs = F.softmax(logits, -1)
    refined = box_ops.clip_boxes_to_image(roi.box_coder.decode(breg, [proposals]), images.image_sizes[0])
    cand = (probs[:, 1:] > roi.score_thresh).nonzero()
    cand_boxes = refined[cand[:, 0], cand[:, 1] + 1]
    cand_labels = cand[:, 1] + 1
    log("candidates (score > %.2f)" % roi.score_thresh, cand_boxes, "class-specific boxes")
    log("after per-class NMS + top-k", boxes[0], f"IoU {roi.nms_thresh}, keep ≤ {roi.detections_per_img}")
    log("final (original scale)", dets["boxes"], f"displayed if score ≥ {thresh}")

    x = images.tensors
    img_np = hwc(denorm(x[0], model.transform))
    hw = images.image_sizes[0]
    fig, ax = plt.subplots(1, 3, figsize=(24, 7))
    ax[0].imshow(img_np[:hw[0], :hw[1]])
    for b, l in zip(cand_boxes[:2000], cand_labels[:2000]):
        draw_box(ax[0], b, class_color(l), lw=0.6, alpha=0.6)
    ax[0].set_title(f"Before NMS: {len(cand_boxes):,} (box, class) candidates above {roi.score_thresh}")
    ax[1].imshow(img_np[:hw[0], :hw[1]])
    for b, l in zip(boxes[0], labels[0]):
        draw_box(ax[1], b, class_color(l), lw=1.2)
    ax[1].set_title(f"After per-class NMS (IoU {roi.nms_thresh}) + top {roi.detections_per_img}: {len(boxes[0])}")
    ax[2].imshow(hwc(img))
    keep = dets["scores"] >= thresh
    for b, l, s in zip(dets["boxes"][keep], dets["labels"][keep], dets["scores"][keep]):
        draw_box(ax[2], b, class_color(l), lw=2, label=f"{cats[int(l)]} {float(s):.2f}")
    ax[2].set_title(f"Final, original {img.shape[2]}×{img.shape[1]}: {int(keep.sum())} with score ≥ {thresh}")
    for a in ax:
        a.axis("off")
    save(fig, out, "06_postprocess.png", "6 Post-processing", "Second NMS pass, per class, then rescale back to the original image.")
    return dets


# ----------------------------------------------------------------------------- report
def write_index(out, image_path, check):
    rows = "".join(f"<tr><td>{n}</td><td>{s}</td><td>{note}</td></tr>" for n, (s, note) in SHAPES.items())
    figs = "".join(f'<figure><figcaption><b>{st}</b> · {cap}</figcaption><img src="{f}"></figure>' for f, st, cap in FIGS)
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Faster R-CNN stages</title>
<style>body{{font:15px/1.5 system-ui,sans-serif;max-width:1400px;margin:24px auto;padding:0 16px}}
img{{max-width:100%;border:1px solid #ddd}}figure{{margin:28px 0}}table{{border-collapse:collapse}}
td{{padding:4px 12px;border-bottom:1px solid #eee;font-variant-numeric:tabular-nums}}</style></head><body>
<h1>Faster R-CNN, stage by stage</h1><p>{os.path.basename(image_path)} · {check}</p>
<h2>Tensor shapes</h2><table>{rows}</table>{figs}</body></html>"""
    with open(os.path.join(out, "index.html"), "w") as f:
        f.write(html)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--out", default="frcnn_stages_out")
    ap.add_argument("--display-thresh", type=float, default=0.5, help="score needed to label a final box")
    ap.add_argument("--topk-rois", type=int, default=12, help="RoIs shown in the RoI Align / head grids")
    ap.add_argument("--min-size", type=int, default=800)
    ap.add_argument("--max-size", type=int, default=1333)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--random-weights", action="store_true", help="no download; shapes are right, pictures are noise")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.random_weights:
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=91,
                                        min_size=args.min_size, max_size=args.max_size)
        cats = [f"class{i}" for i in range(91)]
    else:
        w = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        model = fasterrcnn_resnet50_fpn(weights=w, min_size=args.min_size, max_size=args.max_size)
        cats = w.meta["categories"]
    model.eval().to(args.device)

    img = TF.to_tensor(Image.open(args.image).convert("RGB")).to(args.device)
    print(f"Image {img.shape[2]}×{img.shape[1]} on {args.device}")

    with torch.inference_mode():
        images = stage_input(model, img, args.out)
        c = stage_backbone(model, images, args.out)
        p = stage_fpn(model, c, images, args.out)
        proposals, _ = stage_rpn(model, p, images, args.out)
        pooled = stage_roi_align(model, p, proposals, images, args.out, args.topk_rois)
        logits, breg = stage_head(model, pooled, proposals, images, args.out, cats, args.topk_rois)
        dets = stage_post(model, logits, breg, proposals, images, img, args.out, cats, args.display_thresh)

        # sanity check: the staged run must match the model's own forward pass
        ref = model([img])[0]
        if len(ref["boxes"]) == len(dets["boxes"]) and len(ref["boxes"]):
            diff = (ref["boxes"] - dets["boxes"]).abs().max().item()
            check = f"matches model([img]): {len(ref['boxes'])} boxes, max coordinate difference {diff:.2e}"
        else:
            check = f"box count staged {len(dets['boxes'])} vs model {len(ref['boxes'])}"
    print("\n" + check)

    print("\nTensor shapes")
    for n, (s, note) in SHAPES.items():
        print(f"  {n:<32} {s:<22} {note}")
    with open(os.path.join(args.out, "shapes.json"), "w") as f:
        json.dump({n: {"shape": s, "note": note} for n, (s, note) in SHAPES.items()}, f, indent=1, ensure_ascii=False)
    write_index(args.out, args.image, check)
    print(f"\nOpen {os.path.join(args.out, 'index.html')}")


if __name__ == "__main__":
    main()
