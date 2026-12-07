"""unet_rcnn (экспериментальная): U-Net и регионы по маске.

Веса: $DTS_UNET_RCNN_DIR/{manifest.json, unet_rcnn.pt}, если переменная задана
и не пустая. Иначе $DTS_MODELS_DIR/unet_rcnn/. Общий каталог весов на сервере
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

MODEL = "unet_rcnn"
WEIGHTS_FILE = "unet_rcnn.pt"
SEED_P = 0.6
SCORE_TEXT = "unet_rcnn class probability, seed p>=0.6 grow p>=0.4 (experimental)"

_CACHE: tuple | None = None


@dataclass(frozen=True)
class UNetRCNNStatus:
    available: bool
    model_key: str
    weights_path: Path | None
    weights_sha256: str
    reason: str


def model_root() -> Path:
    override = os.environ.get("DTS_UNET_RCNN_DIR", "").strip()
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


def _probe(root: Path) -> UNetRCNNStatus:
    def bad(reason: str) -> UNetRCNNStatus:
        return UNetRCNNStatus(False, f"{MODEL}@unavailable", None, "", reason)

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
    return UNetRCNNStatus(True, f"{MODEL}@{published[:12]}", weights, published, "ok")


def probe_unet_rcnn() -> UNetRCNNStatus:
    global _CACHE
    root = model_root()
    stamp = _stamp(root)
    if _CACHE is not None and _CACHE[0] == str(root) and _CACHE[1] == stamp:
        return _CACHE[2]
    status = _probe(root)
    _CACHE = (str(root), stamp, status)
    return status
