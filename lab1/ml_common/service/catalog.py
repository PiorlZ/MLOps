"""Чтение каталога CAT. Сервис каталог не собирает, только отдаёт и помечает available."""
from __future__ import annotations

import functools
import json
import os
import re
from pathlib import Path

from fastapi import HTTPException

from ml_common.events import code_sha
from ml_common.service.weights import PUBLISHED_THRESHOLD, WeightsStatus

_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")
SCORE_TEXT = {
    "ens_gen2": "ens_gen2 probability>=0.858",
    "fiber": "fiber Spatial Z |Z|>=3.5",
    "larpathon": "larpathon percentile 99.2, autoencoder off (beta)",
}


def catalog_root() -> Path:
    override = os.environ.get("DTS_CATALOG_DIR", "").strip()
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[1] / "catalog"


WITHDRAWN_STATUS = "withdrawn"
ENS_GEN2_WITHDRAWN = (
    "Модель ens_gen2 выведена из работы 2026-10-24: она обучена и откалибрована только "
    "на синтетических данных. Выберите другую модель."
)
# Сообщение содержит «unet_rcnn_v2»: так test_ens_out ловит ValueError.
CATALOG_REJECTED_DETAIL = "Каталог отклонён: unet_rcnn_v2 не может быть моделью по умолчанию."
CATALOG_UNREADABLE_DETAIL = "Каталог не читается: файл catalog.json повреждён."
CATALOG_NO_MODELS_DETAIL = "Каталог не читается: в файле нет списка моделей."


class CatalogRejected(ValueError):
    """Каталог отвергнут: unet_rcnn_v2 нельзя сделать моделью по умолчанию."""


class CatalogUnreadable(ValueError):
    """Файл каталога есть, но JSON битый или в нём нет списка models."""


def builtin_catalog() -> dict:
    """Запасной каталог, если CAT ещё не положил catalog.json. ens_gen2 выведена (2026-10-24)."""
    return {
        "schema": "dts-model-catalog/1",
        "default_model": "fiber",
        "models": [
            {
                "key": "ens_gen2",
                "title": "Ensemble GEN2",
                "kind": "runnable",
                "runnable": False,
                "default": False,
                "status": WITHDRAWN_STATUS,
                "withdrawn_reason": ENS_GEN2_WITHDRAWN,
                "training_origin": "synthetic",
                "short_description": "Выведена из работы: обучена на синтетике, реальные трассы в обучение не входили.",
                "score": {
                    "name": "ens_blend_probability",
                    "unit": "probability",
                    "threshold": PUBLISHED_THRESHOLD,
                    "meaning": SCORE_TEXT["ens_gen2"],
                },
                "metrics_source": "",
                "card": "cards/ens_gen2.json",
                "real_train": False,
                "inference": "ml_common.adapters.dts_gen2",
            },
            {
                "key": "fiber",
                "title": "Spatial Z",
                "kind": "runnable",
                "runnable": True,
                "default": True,
                "status": "baseline",
                "short_description": "Опорный DSP: медиана по кабелю и пространственный Z. Весов нет.",
                "score": {
                    "name": "Spatial Z",
                    "unit": "|Z|",
                    "threshold": 3.5,
                    "meaning": SCORE_TEXT["fiber"],
                },
                "metrics_source": "",
                "card": "cards/fiber.json",
                "real_train": False,
                "inference": "fiber.pipeline.analyze_field",
            },
            {
                "key": "larpathon",
                "title": "Larpathon",
                "kind": "runnable",
                "runnable": True,
                "default": False,
                "status": "beta",
                "short_description": "Статистический ансамбль. Автоэнкодер в HTTP выключен.",
                "score": {
                    "name": "ensemble confidence",
                    "unit": "percentile",
                    "threshold": 99.2,
                    "meaning": SCORE_TEXT["larpathon"],
                },
                "metrics_source": "",
                "card": "cards/larpathon.json",
                "real_train": False,
                "inference": "ml_common.adapters.larpathon",
            },
        ],
    }


def load_catalog() -> tuple[dict, str]:
    path = catalog_root() / "catalog.json"
    if not path.is_file():
        return builtin_catalog(), "builtin"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CatalogUnreadable(CATALOG_UNREADABLE_DETAIL) from exc
    if not isinstance(data, dict) or not isinstance(data.get("models"), list):
        raise CatalogUnreadable(CATALOG_NO_MODELS_DETAIL)
    if data.get("default_model") == "unet_rcnn_v2" or data.get("selector_default") == "unet_rcnn_v2":
        raise CatalogRejected(CATALOG_REJECTED_DETAIL)
    return data, "file"


def open_catalog() -> tuple[dict | None, str, str | None]:
    """Единственное место, где отказ каталога не становится 500.

    Возвращает (data, source, error). error — русская причина, data тогда None.
    CatalogRejected — v2 в дефолте. CatalogUnreadable — битый JSON или нет списка models.
    """
    try:
        data, source = load_catalog()
    except (CatalogRejected, CatalogUnreadable) as exc:
        return None, "error", str(exc)
    return data, source, None


def require_catalog() -> tuple[dict, str]:
    """Каталог для /models, /detect и карточки. Отказ — 503, не тихий v2."""
    data, source, error = open_catalog()
    if error or data is None:
        raise HTTPException(503, error or CATALOG_REJECTED_DETAIL)
    return data, source


def _enrich(entry: dict, weights: WeightsStatus) -> dict:
    row = dict(entry)
    key = str(row.get("key") or row.get("name") or "")
    row["key"] = key
    row["name"] = key
    runnable = bool(row.get("runnable"))
    if key == "ens_gen2":
        row["available"] = runnable and weights.available
        row["weights_verified"] = bool(weights.verified and row["available"])
        row["model_key"] = weights.model_key if weights.available else "ens_gen2@unavailable"
        row["score_text"] = SCORE_TEXT["ens_gen2"]
        if weights.available:
            row["weights_sha256"] = weights.weights_sha256
            row["threshold"] = weights.threshold
        else:
            row["unavailable_reason"] = weights.reason
    elif key == "fiber":
        row["available"] = runnable
        row["weights_verified"] = False
        row["model_key"] = f"fiber@{code_sha()[:12]}"
        row["score_text"] = SCORE_TEXT["fiber"]
    elif key == "larpathon":
        row["available"] = runnable
        row["weights_verified"] = False
        row["model_key"] = f"larpathon@{code_sha()[:12]}"
        row["score_text"] = SCORE_TEXT["larpathon"]
    elif key == "fiber_nn":
        from ml_common.service.fiber_nn import SCORE_TEXT as NN_TEXT, probe_fiber_nn

        nn = probe_fiber_nn()
        row["available"] = runnable and nn.available
        row["weights_verified"] = bool(row["available"])
        row["model_key"] = nn.model_key
        row["score_text"] = NN_TEXT
        if not nn.available:
            row["unavailable_reason"] = nn.reason
    elif key == "unet_rcnn":
        from ml_common.service.unet_rcnn import SCORE_TEXT as UNET_TEXT, probe_unet_rcnn

        unet = probe_unet_rcnn()
        row["available"] = runnable and unet.available
        row["weights_verified"] = bool(row["available"])
        row["model_key"] = unet.model_key
        row["score_text"] = UNET_TEXT
        if unet.available:
            row["weights_sha256"] = unet.weights_sha256
        else:
            row["unavailable_reason"] = unet.reason
    elif key == "unet_rcnn_v2":
        from ml_common.service.unet_rcnn_v2 import SCORE_TEXT as V2_TEXT, probe_unet_rcnn_v2

        v2 = probe_unet_rcnn_v2()
        row["available"] = runnable and v2.available
        row["weights_verified"] = bool(row["available"])
        row["model_key"] = v2.model_key
        row["score_text"] = V2_TEXT
        if v2.available:
            row["weights_sha256"] = v2.weights_sha256
            # Порог карточки = порог, который применяет инференс (det_thr из manifest.json).
            try:
                from ml_common.service.unet_rcnn_v2 import det_threshold

                score = dict(row.get("score") or {})
                score["threshold"] = round(det_threshold(), 4)
                row["score"] = score
            except (ImportError, OSError, ValueError):
                pass
        else:
            row["unavailable_reason"] = v2.reason
    else:
        row["available"] = False
        row["weights_verified"] = False
        row.setdefault("model_key", key)
    return row


def models_document(weights: WeightsStatus) -> dict:
    data, source = require_catalog()
    body = dict(data)
    from ml_common.service.unet_rcnn_v2 import MODEL as V2, enabled as v2_enabled

    body["models"] = [
        _enrich(item, weights)
        for item in data["models"]
        if isinstance(item, dict) and (item.get("key") != V2 or v2_enabled())
    ]
    body["default_model"] = str(data.get("default_model") or "fiber")
    body["detect_without_model"] = "fiber"
    body["catalog_source"] = source
    loaded = next((row for row in body["models"] if row.get("key") == body["default_model"]), None)
    body["default_model_loaded"] = (loaded or {}).get("model_key")
    expected = data.get("default_model_key")
    if isinstance(expected, str) and expected:
        # Каталог фиксирует версию весов модели по умолчанию (unet_rcnn@463c700b549a);
        # если смонтированы другие веса, это видно здесь и в /health, а не молча.
        body["default_model_matches"] = body["default_model_loaded"] == expected
    return body


@functools.lru_cache(maxsize=16)
def _withdrawn_catalog(_path: str, _mtime_ns: int) -> tuple[dict, ...]:
    # _path и _mtime_ns — ключ кэша: тесты подменяют DTS_CATALOG_DIR и переписывают файл.
    try:
        data, _source = load_catalog()
    except (HTTPException, CatalogUnreadable, CatalogRejected):
        data = builtin_catalog()
    return tuple(item for item in data["models"] if isinstance(item, dict))


def withdrawn_reason(key: str) -> str | None:
    """Текст 422 для модели, выведенной из работы или не запускаемой по каталогу; иначе None."""
    path = catalog_root() / "catalog.json"
    try:
        mtime_ns = path.stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    for item in _withdrawn_catalog(str(path), mtime_ns):
        if not isinstance(item, dict) or item.get("key") != key:
            continue
        if item.get("status") == WITHDRAWN_STATUS:
            reason = item.get("withdrawn_reason")
            return reason if isinstance(reason, str) and reason else f"Модель {key} выведена из работы."
        if item.get("runnable") is False:
            return f"Модель {key} не запускается: в каталоге она только для справки."
        return None
    return None


def health_summary() -> dict:
    """Модели по умолчанию и происхождение обучения запускаемых моделей для /health — из каталога, без хардкода."""
    try:
        data, source, rejected = open_catalog()
    except HTTPException:
        return {"default_model": None, "catalog_source": "error"}
    if rejected or data is None:
        # null, не fiber: файл есть, но он незаконный. fiber — только если файла нет (builtin).
        return {
            "default_model": None,
            "catalog_source": "error",
            "catalog_error": rejected or CATALOG_REJECTED_DETAIL,
        }
    from ml_common.service.unet_rcnn_v2 import MODEL as V2, enabled as v2_enabled

    default = str(data.get("default_model") or "fiber")
    origins: dict[str, str] = {}
    withdrawn: list[str] = []
    for item in data["models"]:
        if not isinstance(item, dict) or not isinstance(item.get("key"), str):
            continue
        key = item["key"]
        if item.get("status") == WITHDRAWN_STATUS:
            withdrawn.append(key)
        # Только запускаемые модели. Выведенные остаются в withdrawn_models.
        # v2 без DTS_ENABLE_UNET_RCNN_V2 сюда не входит.
        if (
            item.get("status") == WITHDRAWN_STATUS
            or item.get("runnable") is not True
            or item.get("kind") != "runnable"
            or (key == V2 and not v2_enabled())
        ):
            continue
        origin = item.get("training_origin")
        if not isinstance(origin, str) or not origin:
            origin = "untrained" if key in {"fiber", "larpathon"} else "unknown"
        origins[key] = origin
    out = {
        "default_model": default,
        "default_model_key": data.get("default_model_key"),
        "detect_without_model": "fiber",
        "model_training_origin": origins,
        "withdrawn_models": withdrawn,
        "catalog_source": source,
    }
    if default == "unet_rcnn":
        from ml_common.service.unet_rcnn import probe_unet_rcnn

        out["default_model_loaded"] = probe_unet_rcnn().model_key
    return out


def _entry(key: str) -> dict:
    if not _KEY.fullmatch(key):
        raise HTTPException(404, "model not found")
    from ml_common.service.unet_rcnn_v2 import MODEL as V2, enabled as v2_enabled

    # Без флага карточка и ассет ведут себя как для несуществующей модели.
    if key == V2 and not v2_enabled():
        raise HTTPException(404, "model not found")
    data, _source = require_catalog()
    for item in data["models"]:
        if isinstance(item, dict) and item.get("key") == key:
            return item
    raise HTTPException(404, "model not found")


def safe_under(root: Path, relative: str) -> Path:
    """Файл строго внутри root. Симлинк наружу и `..` не отдаём."""
    if not relative or relative.startswith(("/", "\\")) or "\\" in relative:
        raise HTTPException(404, "not found")
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(404, "not found")
    if any(part.startswith(".") or not _FILE.fullmatch(part) for part in rel.parts):
        raise HTTPException(404, "not found")
    base = root.resolve()
    path = (base / rel).resolve()
    if path != base and base not in path.parents:
        raise HTTPException(404, "not found")
    if not path.is_file():
        raise HTTPException(404, "not found")
    return path


def card_document(key: str) -> dict:
    entry = _entry(key)
    rel = entry.get("card")
    if not isinstance(rel, str):
        raise HTTPException(404, "card not found")
    path = safe_under(catalog_root(), rel)
    if path.suffix.lower() != ".json":
        raise HTTPException(404, "card not found")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise HTTPException(500, "card is unreadable") from exc
    if not isinstance(data, dict):
        raise HTTPException(500, "card is unreadable")
    return data


def asset_path(key: str, filename: str) -> Path:
    _entry(key)
    return safe_under(catalog_root() / "assets", filename)
