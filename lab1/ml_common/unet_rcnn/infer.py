"""Инференс unet_rcnn: median_x, Spatial Z, U-Net, регионы.

Веса: файл state_dict. Сеть кэшируется по пути, mtime и размеру.
Потоки torch берутся из OMP_NUM_THREADS (минимум 1).
"""
from __future__ import annotations

import hashlib
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ml_common.unet_rcnn.features import make_inputs
from ml_common.unet_rcnn.model import UNet
from ml_common.unet_rcnn.regions import segment_regions
from ml_common.unet_rcnn.train import predict_prob

MODEL = "unet_rcnn"


@dataclass
class LoadedNet:
    net: UNet
    sha256: str
    model_key: str


_CACHE: dict[tuple, LoadedNet] = {}


def reset_net_cache() -> None:
    _CACHE.clear()


def _threads() -> int:
    raw = os.environ.get("OMP_NUM_THREADS", "").strip()
    try:
        count = int(raw)
    except ValueError:
        count = 1
    return max(1, count)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_network(weights_path: Path) -> LoadedNet:
    path = Path(weights_path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    torch.set_num_threads(_threads())
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, pickle.UnpicklingError) as exc:
        raise RuntimeError("unet_rcnn weights are not readable") from exc
    if isinstance(blob, dict) and "state_dict" in blob and isinstance(blob["state_dict"], dict):
        blob = blob["state_dict"]
    if not isinstance(blob, dict):
        raise RuntimeError("unet_rcnn weights are not a state_dict")
    if any(str(name).startswith("module.") for name in blob):
        blob = {str(name).removeprefix("module."): value for name, value in blob.items()}
    net = UNet()
    try:
        net.load_state_dict(blob)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError("unet_rcnn weights do not match UNet") from exc
    net.eval()
    sha = _digest(path)
    loaded = LoadedNet(net=net, sha256=sha, model_key=f"{MODEL}@{sha[:12]}")
    _CACHE.clear()
    _CACHE[key] = loaded
    return loaded


def _probability(net: UNet, features: np.ndarray) -> np.ndarray:
    torch.set_num_threads(_threads())
    with torch.inference_mode():
        prob = predict_prob(net, np.ascontiguousarray(features, dtype=np.float32))
    return np.asarray(prob, dtype=np.float32)


def analyze_field_unet(raw, x_m, time_s, weights_path, *, valid=None, time_iso=None) -> dict:
    """Поле → зоны в формате fiber_nn. status манифеста: experimental."""
    from fiber.anomaly.detect import detection_status, spatial_availability, spatial_z
    from fiber.anomaly.evidence import attach_dual_view
    from fiber.classify.rules import classify_zones
    from fiber.denoise.dsp import median_x
    from fiber.grid import validate_axis
    from fiber.pipeline import PipelineConfig
    from fiber.quality import quality_mask

    loaded = load_network(Path(weights_path))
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
    iso = [str(float(t)) for t in times] if time_iso is None else list(time_iso)
    if len(iso) != len(times):
        raise ValueError("time_iso must agree with time_s")
    clean = median_x(raw, physical_valid)
    z, background, scale = spatial_z(
        clean, physical_valid, x,
        inner_m=config.inner_m, outer_m=config.outer_m, bin_m=config.bin_m, floor_c=config.floor_c,
    )
    available = spatial_availability(clean, physical_valid, background)
    features = make_inputs(clean, z, background, available)
    prob = _probability(loaded.net, features)
    zones, region_mask = segment_regions(
        prob, x, times, clean=clean, background=background, z=z, valid=available,
    )
    measured = x[physical_valid.any(axis=0)]
    if len(measured) > 1 and zones:
        labels = classify_zones(zones, float(measured[-1] - measured[0]))
    else:
        labels = ["Unknown"] * len(zones)
    for zone, label in zip(zones, labels, strict=True):
        zone["shape_hypothesis"] = label
        zone["class"] = label
        zone["label_source"] = "unet_rcnn"
        zone["expert_confirmed"] = False
    attach_dual_view(
        zones, clean, physical_valid, x, times, z, available, thresh=config.threshold_z,
    )
    manifest = config.manifest()
    manifest = {
        **manifest,
        "clean": "median_x3",
        "detector": "unet_regions",
        "method": MODEL,
        "model_key": loaded.model_key,
        "weights_sha256": loaded.sha256,
        "status": "experimental",
        "region_seed_p": 0.6,
        "region_grow_p": 0.4,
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
