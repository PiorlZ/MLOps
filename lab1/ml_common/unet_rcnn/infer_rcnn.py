"""Инференс unet_rcnn_v2: median_x, Spatial Z, U-Net + Faster R-CNN-голова.

Зона = бокс детектора; контур — маска декодера U-Net внутри бокса.
Класс «стационарная» (полоса через всю запись) помечается zone["stationary"],
полярность берётся по знаку отклонения в боксе. Веса: state_dict UNetRCNN.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml_common.unet_rcnn.features import make_inputs
from ml_common.unet_rcnn.rcnn_head import CLASS_NAMES, UNetRCNN, batched_nms

MODEL = "unet_rcnn_v2"
DET_THR = 0.7  # порог уверенности зоны: F1 против псевдорамок на обучающих записях 1,2,3,5,6 (не на 4)
CROSS_NMS = 0.6  # подавление дублей между классами
MASK_P = 0.4


@dataclass
class LoadedDet:
    net: UNetRCNN
    sha256: str
    model_key: str


_CACHE: dict[tuple, LoadedDet] = {}


def reset_net_cache() -> None:
    _CACHE.clear()


def _threads() -> int:
    try:
        return max(1, int(os.environ.get("OMP_NUM_THREADS", "").strip()))
    except ValueError:
        return 1


def load_detector(weights_path: Path) -> LoadedDet:
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    if key in _CACHE:
        return _CACHE[key]
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(blob, dict) and isinstance(blob.get("state_dict"), dict):
        blob = blob["state_dict"]
    net = UNetRCNN()
    try:
        net.load_state_dict(blob)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError("unet_rcnn_v2 weights do not match UNetRCNN") from exc
    net.eval()
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = LoadedDet(net, sha, f"{MODEL}@{sha[:12]}")
    _CACHE.clear()
    _CACHE[key] = loaded
    return loaded


@torch.no_grad()
def predict_full(net: UNetRCNN, X: np.ndarray):
    """X [4,H,W] → (prob [3,H,W], boxes [N,4] (x1,y1,x2,y2 в ячейках), scores [N], labels [N])."""
    m = net.multiple
    _, H, W = X.shape
    ph, pw = (-H) % m, (-W) % m
    dev = next(net.parameters()).device
    t = F.pad(torch.from_numpy(np.ascontiguousarray(X))[None].to(dev), (0, pw, 0, ph), mode="replicate")
    was = net.training
    net.eval()
    seg, _, dets = net(t)
    net.train(was)
    prob = seg.softmax(1)[0, :, :H, :W].float().cpu().numpy()
    d = dets[0]
    b = d["boxes"].float().cpu()
    b[:, 0::2] = b[:, 0::2].clamp(0, W)
    b[:, 1::2] = b[:, 1::2].clamp(0, H)
    return prob, b.numpy(), d["scores"].float().cpu().numpy(), d["labels"].cpu().numpy()


def weights_threshold(weights_path: Path) -> float:
    """Порог из manifest.json рядом с весами (det_thr, напр. средний по фолдам CV); иначе DET_THR."""
    try:
        value = float(json.loads((Path(weights_path).parent / "manifest.json").read_text(encoding="utf-8"))["det_thr"])
    except (OSError, ValueError, KeyError, TypeError):
        return DET_THR
    return value if 0.05 <= value <= 0.99 else DET_THR


def select(boxes, scores, labels, thr=None):
    ok = scores >= (DET_THR if thr is None else thr)
    boxes, scores, labels = boxes[ok], scores[ok], labels[ok]
    if len(boxes):
        keep = batched_nms(torch.from_numpy(boxes), torch.from_numpy(scores), torch.zeros(len(boxes), dtype=torch.long), CROSS_NMS).numpy()
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    return boxes, scores, labels


def detections_to_zones(boxes, scores, labels, prob, x, times, *, clean, background, z, valid):
    from fiber.grid import sample_widths

    from ml_common.unet_rcnn.regions import _one_zone

    dx = float(np.median(np.diff(x))) if x.size > 1 else 1.0
    dt = sample_widths(times, max_gap=300.0)
    dev = np.asarray(clean, np.float64) - np.asarray(background, np.float64)
    live = np.asarray(valid, bool)
    H, W = live.shape
    zones, mask = [], np.zeros((H, W), np.uint8)
    for (x1, y1, x2, y2), sc, lab in zip(boxes, scores, labels):
        c0, c1 = int(np.floor(x1)), int(np.ceil(x2))
        r0, r1 = int(np.floor(y1)), int(np.ceil(y2))
        c0, r0 = max(c0, 0), max(r0, 0)
        c1, r1 = min(max(c1, c0 + 1), W), min(max(r1, r0 + 1), H)
        sl = (slice(r0, r1), slice(c0, c1))
        name = CLASS_NAMES[int(lab)]
        if name == "stationary":
            d = dev[sl][live[sl]]
            polarity = "cold" if d.size and np.nanmedian(d) < 0 else "hot"
        else:
            polarity = name
        ci = 1 if polarity == "hot" else 2
        comp = (prob[ci][sl] >= MASK_P) & live[sl]
        if comp.sum() < 24:
            comp = live[sl].copy()
        if not comp.any():
            continue
        zone = _one_zone(comp, sl, polarity, prob[ci], x, times, dev, np.asarray(z), dx, dt)
        if zone is None:
            continue
        zone["score"] = round(float(sc), 6)
        zone["det_class"] = name
        zone["box_cells"] = [r0, c0, r1, c1]
        if name == "stationary":
            zone["stationary"] = {"stationary": True, "reason": "rcnn class", "score": round(float(sc), 4)}
        mask[sl][comp] = ci
        zones.append(zone)
    zones.sort(key=lambda item: item["score"], reverse=True)
    return zones, mask


def analyze_field_rcnn(raw, x_m, time_s, weights_path, *, valid=None, time_iso=None) -> dict:
    """Поле → зоны в формате fiber_nn (как analyze_field_unet). status: experimental."""
    from fiber.anomaly.detect import detection_status, spatial_availability, spatial_z
    from fiber.anomaly.evidence import attach_dual_view
    from fiber.classify.rules import classify_zones
    from fiber.denoise.dsp import median_x
    from fiber.grid import validate_axis
    from fiber.pipeline import PipelineConfig
    from fiber.quality import quality_mask

    loaded = load_detector(Path(weights_path))
    torch.set_num_threads(_threads())
    config = PipelineConfig()
    x = validate_axis(x_m, "x_m")
    times = validate_axis(time_s, "time_s")
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape != (len(times), len(x)) or len(x) < 2:
        raise ValueError("raw must have shape [len(time_s), len(x_m)], at least two coordinates")
    physical_valid = quality_mask(raw)["valid"]
    if valid is not None:
        if np.shape(valid) != raw.shape:
            raise ValueError("valid shape must agree with raw")
        physical_valid &= np.asarray(valid, dtype=bool)
    if time_iso is not None and len(time_iso) != len(times):
        raise ValueError("time_iso must agree with time_s")
    clean = median_x(raw, physical_valid)
    z, background, scale = spatial_z(
        clean, physical_valid, x,
        inner_m=config.inner_m, outer_m=config.outer_m, bin_m=config.bin_m, floor_c=config.floor_c,
    )
    available = spatial_availability(clean, physical_valid, background)
    features = make_inputs(clean, z, background, available)
    with torch.inference_mode():
        prob, boxes, scores, labels = predict_full(loaded.net, features)
    thr = weights_threshold(Path(weights_path))
    boxes, scores, labels = select(boxes, scores, labels, thr)
    zones, region_mask = detections_to_zones(
        boxes, scores, labels, prob, x, times, clean=clean, background=background, z=z, valid=available,
    )
    measured = x[physical_valid.any(axis=0)]
    if len(measured) > 1 and zones:
        names = classify_zones(zones, float(measured[-1] - measured[0]))
    else:
        names = ["Unknown"] * len(zones)
    for zone, label in zip(zones, names, strict=True):
        zone["shape_hypothesis"] = label
        zone["class"] = label
        zone["label_source"] = MODEL
        zone["expert_confirmed"] = False
    attach_dual_view(zones, clean, physical_valid, x, times, z, available, thresh=config.threshold_z)
    manifest = {
        **config.manifest(),
        "clean": "median_x3",
        "detector": "unet_faster_rcnn",
        "method": MODEL,
        "model_key": loaded.model_key,
        "weights_sha256": loaded.sha256,
        "status": "experimental",
        "det_score_thr": thr,
    }
    return {
        **detection_status(len(zones), physical_valid, available),
        "zones": zones,
        "region_mask": region_mask,
        "manifest": manifest,
        "clean": clean,
        "z": z,
        "background": background,
        "scale": scale,
        "score_available": available,
    }
