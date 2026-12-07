"""unet_rcnn_v2 (экспериментальная): U-Net + Faster R-CNN-голова (рамки и классы учит сеть).

Веса: $DTS_UNET_RCNN_V2_DIR/{manifest.json, unet_rcnn_v2.pt}, если переменная задана
и не пустая. Иначе $DTS_MODELS_DIR/unet_rcnn_v2/. Общий каталог весов на сервере
только для чтения, поэтому файл может лежать на отдельном монтировании.
sha256 берётся из manifest.json artifacts_sha256["unet_rcnn.pt"] и сверяется
с файлом. Без весов или при несовпадении модель недоступна (503), остальные
модели не затрагиваются.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from ml_common.service.weights import models_dir, sha256_file

MODEL = "unet_rcnn_v2"
WEIGHTS_FILE = "unet_rcnn_v2.pt"
ENABLE_ENV = "DTS_ENABLE_UNET_RCNN_V2"
SCORE_TEXT = "unet_rcnn_v2 detection confidence (box head softmax) >= det threshold (experimental)"


def enabled() -> bool:
    """Модель видна и запускается, только если сервису явно включили флаг (стенд)."""
    return os.environ.get(ENABLE_ENV, "").strip() == "1"


def det_threshold() -> float:
    from ml_common.unet_rcnn.infer_rcnn import weights_threshold

    return float(weights_threshold(model_root() / WEIGHTS_FILE))

_CACHE: tuple | None = None


@dataclass(frozen=True)
class UNetRCNNV2Status:
    available: bool
    model_key: str
    weights_path: Path | None
    weights_sha256: str
    reason: str


def model_root() -> Path:
    override = os.environ.get("DTS_UNET_RCNN_V2_DIR", "").strip()
    if override:
        return Path(override)
    return models_dir() / MODEL


def reset_cache() -> None:
    global _CACHE
    _CACHE = None


def _stamp(root: Path) -> tuple:
    out = []
    for name in ("manifest.json", WEIGHTS_FILE):
        path = root / name
        if path.is_file():
            stat = path.stat()
            out.append((name, stat.st_mtime_ns, stat.st_size))
        else:
            out.append((name, None))
    return tuple(out)


def _sha_ok(value: object) -> str | None:
    if not isinstance(value, str) or len(value) != 64:
        return None
    if any(char not in "0123456789abcdef" for char in value.lower()):
        return None
    return value.lower()


def _probe(root: Path) -> UNetRCNNV2Status:
    def bad(reason: str) -> UNetRCNNV2Status:
        return UNetRCNNV2Status(False, f"{MODEL}@unavailable", None, "", reason)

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
    published = _sha_ok(artifacts.get(WEIGHTS_FILE)) if isinstance(artifacts, dict) else None
    if published is None:
        return bad("identity")
    weights = root / WEIGHTS_FILE
    if not weights.is_file():
        return bad("incomplete")
    try:
        digest = sha256_file(weights)
    except OSError:
        return bad("unreadable")
    if digest != published:
        return bad("mismatch")
    return UNetRCNNV2Status(True, f"{MODEL}@{published[:12]}", weights, published, "ok")


def probe_unet_rcnn_v2() -> UNetRCNNV2Status:
    global _CACHE
    root = model_root()
    stamp = _stamp(root)
    if _CACHE is not None and _CACHE[0] == str(root) and _CACHE[1] == stamp:
        return _CACHE[2]
    status = _probe(root)
    _CACHE = (str(root), stamp, status)
    return status
