"""fiber_nn (beta): conv1d Noise2Self денойзер вместо median_x, дальше spatial_z fiber.

Веса: $DTS_MODELS_DIR/fiber_nn/{manifest.json, conv1d_n2self.pt}. Без весов или при
несовпадении sha256 модель недоступна (503), остальные модели не затрагиваются.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ml_common.service.weights import models_dir, sha256_file

MODEL = "fiber_nn"
WEIGHTS_FILE = "conv1d_n2self.pt"
PUBLISHED_SHA256 = "acae9c2f12506ec04858c50a506b7af1ff9710c1ee56a3aaaf91edebae86a152"
MODEL_KEY = f"{MODEL}@{PUBLISHED_SHA256[:12]}"
RELEASE_TAG = f"weights-{MODEL}-{PUBLISHED_SHA256[:12]}"
ZONE_THRESHOLD_Z = 3.5
PIXEL_THRESHOLD_FAR_1E3 = 12.401826
SCORE_TEXT = "fiber_nn conv1d Noise2Self + Spatial Z |Z|>=3.5 (beta)"

_CACHE: tuple | None = None


@dataclass(frozen=True)
class FiberNNStatus:
    available: bool
    model_key: str
    weights_path: Path | None
    reason: str


def model_root() -> Path:
    return models_dir() / MODEL


def reset_cache() -> None:
    global _CACHE
    _CACHE = None


def _stamp(root: Path) -> tuple:
    out = []
    for name in ("manifest.json", WEIGHTS_FILE):
        path = root / name
        if path.is_file():
            st = path.stat()
            out.append((name, st.st_mtime_ns, st.st_size))
        else:
            out.append((name, None))
    return tuple(out)


def _probe(root: Path) -> FiberNNStatus:
    bad = lambda reason: FiberNNStatus(False, f"{MODEL}@unavailable", None, reason)  # noqa: E731
    manifest_path = root / "manifest.json"
    if not root.is_dir():
        return bad("missing")
    if not manifest_path.is_file():
        return bad("manifest-missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return bad("unreadable")
    artifacts = manifest.get("artifacts_sha256") if isinstance(manifest, dict) else None
    if not isinstance(artifacts, dict) or artifacts.get(WEIGHTS_FILE) != PUBLISHED_SHA256:
        return bad("identity")
    weights = root / WEIGHTS_FILE
    if not weights.is_file():
        return bad("incomplete")
    try:
        if sha256_file(weights) != PUBLISHED_SHA256:
            return bad("mismatch")
    except OSError:
        return bad("unreadable")
    return FiberNNStatus(True, MODEL_KEY, weights, "ok")


def probe_fiber_nn() -> FiberNNStatus:
    global _CACHE
    root = model_root()
    stamp = _stamp(root)
    if _CACHE is not None and _CACHE[0] == str(root) and _CACHE[1] == stamp:
        return _CACHE[2]
    status = _probe(root)
    _CACHE = (str(root), stamp, status)
    return status


def nn_clean(raw: np.ndarray, valid: np.ndarray, weights: Path) -> np.ndarray:
    """Очистка conv1d_n2self; ячейки без ответа сети остаются сырыми."""
    from fiber.denoise import apply_method

    clean = apply_method("conv1d_n2self", raw, valid, weights=weights, device="cpu")
    return np.where(np.isfinite(clean), clean, raw).astype(np.float32)


def analyze_field_nn(raw, x_m, time_s, weights: Path, *, valid=None, time_iso=None) -> dict:
    """Копия fiber.pipeline.analyze_field, только median_x заменён на nn_clean."""
    from fiber.anomaly import extract_zones, spatial_z
    from fiber.anomaly.detect import detection_status, spatial_availability
    from fiber.anomaly.evidence import attach_dual_view
    from fiber.classify.rules import classify_zones
    from fiber.grid import validate_axis
    from fiber.pipeline import PipelineConfig
    from fiber.quality import quality_mask

    config = PipelineConfig()
    x = validate_axis(x_m, "x_m")
    times = validate_axis(time_s, "time_s")
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape != (len(times), len(x)) or len(x) < 2:
        raise ValueError("raw must have shape [len(time_s), len(x_m)], at least two coordinates")
    physical_valid = quality_mask(raw)["valid"]
    if valid is not None:
        physical_valid &= np.asarray(valid, dtype=bool)
    iso = [str(float(t)) for t in times] if time_iso is None else list(time_iso)
    clean = nn_clean(raw, physical_valid, weights)
    z, background, scale = spatial_z(clean, physical_valid, x, inner_m=config.inner_m,
        outer_m=config.outer_m, bin_m=config.bin_m, floor_c=config.floor_c)
    available = spatial_availability(clean, physical_valid, background)
    zones = extract_zones(z, available, x, iso, times, thresh=config.threshold_z,
        min_width_m=config.min_width_m, min_profiles=config.min_profiles,
        min_cells=config.min_cells, contrast_c=clean - background, max_gap_s=config.max_gap_s)
    measured = x[physical_valid.any(axis=0)]
    labels = classify_zones(zones, float(measured[-1] - measured[0])) if len(measured) > 1 else ["Unknown"] * len(zones)
    for zone, label in zip(zones, labels, strict=True):
        zone["shape_hypothesis"] = label
        zone["label_source"] = "shape_rules"
        zone["expert_confirmed"] = False
    attach_dual_view(zones, clean, physical_valid, x, times, z, available, thresh=config.threshold_z)
    manifest = config.manifest()
    manifest = {**manifest, "clean": "conv1d_n2self", "method": MODEL, "model_key": MODEL_KEY,
                "weights_sha256": PUBLISHED_SHA256, "status": "beta"}
    return {
        **detection_status(len(zones), physical_valid, available), "zones": zones,
        "manifest": manifest, "clean": clean, "z": z,
        "background": background, "scale": scale, "score_available": available,
    }
