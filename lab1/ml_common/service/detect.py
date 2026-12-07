"""POST /detect/field: без model — fiber, как ml-compat; с model — адаптер и events_v1."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from fastapi import HTTPException

from fiber.quality import SENTINEL_MAX, quality_mask
from ml_common.service.identity import implementation_sha
from ml_common.service.weights import WeightsStatus, probe_ens_gen2

DENSE = {"clean", "z", "background", "scale", "score_available"}
RUNNABLE = {"fiber", "larpathon", "fiber_nn", "unet_rcnn"}  # ens_gen2 выведена: 422 из каталога
ALIASES = {"dts_gen2": "ens_gen2"}
FIBER_SCORE = "fiber Spatial Z |Z|>=3.5"
ENS_SCORE = "ens_gen2 probability>=0.858"  # недостижимо: ens_gen2 выведена (T-ENS-OUT), оставлено для простого revert
LAR_SCORE = "larpathon percentile 99.2, autoencoder off (beta)"


def over_budget(raw: list, distances: list[float], time_s: list[float]) -> bool:
    cells = sum(len(row) for row in raw)
    span = float(max(distances) - min(distances))
    halo = len(time_s) * (span / 2.0 + 1.0)
    return cells > 1_000_000 or span > 200_000 or halo > 4_000_000


def resolve_model(name: str | None) -> str:
    from ml_common.service.catalog import require_catalog, withdrawn_reason
    from ml_common.service.unet_rcnn_v2 import MODEL as V2, enabled as v2_enabled

    # Отвергнутый каталог — 503 на весь /detect/field, в том числе без ?model=.
    require_catalog()
    if name is None or not str(name).strip():
        return "fiber"
    key = ALIASES.get(str(name).strip(), str(name).strip())
    if key == V2 and v2_enabled():
        return key

    reason = withdrawn_reason(key)
    if reason:
        # ens_gen2 (синтетика) выведена 2026-10-24: понятная 422 вместо запуска.
        raise HTTPException(422, reason)
    if key not in RUNNABLE:
        raise HTTPException(422, "unknown model; expected fiber, larpathon, fiber_nn, or unet_rcnn")
    return key


def _matrix(raw: list) -> np.ndarray:
    width = len(raw[0]) if raw else 0
    if not raw or any(len(row) != width for row in raw):
        raise ValueError("raw must have shape [len(time_s), len(distances)], at least two coordinates")
    return np.asarray(raw, dtype=np.float32)


def _axes(distances: list[float], time_s: list[float]) -> None:
    from fiber.grid import validate_axis

    validate_axis(distances, "distances")
    validate_axis(time_s, "time_s")


def fiber_detect(raw: list, distances: list[float], time_s: list[float]) -> dict:
    from fiber.pipeline import analyze_field

    try:
        result = analyze_field(raw, distances, time_s)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from None
    return {key: value for key, value in result.items() if key not in DENSE}


def fiber_nn_detect(raw: list, distances: list[float], time_s: list[float]) -> dict:
    from ml_common.service.fiber_nn import MODEL, SCORE_TEXT, ZONE_THRESHOLD_Z, analyze_field_nn, probe_fiber_nn

    status = probe_fiber_nn()
    if not status.available or status.weights_path is None:
        raise HTTPException(503, "fiber_nn weights are not available")
    try:
        result = analyze_field_nn(raw, distances, time_s, status.weights_path)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)[:300]) from None
    except (ImportError, ModuleNotFoundError, FileNotFoundError, RuntimeError):
        raise HTTPException(503, "fiber_nn weights are not available") from None
    out = {key: value for key, value in result.items() if key not in DENSE}
    out.update(
        model=MODEL,
        model_key=status.model_key,
        training_origin="real",
        implementation_sha=implementation_sha(),
        score_description=SCORE_TEXT,
        threshold=ZONE_THRESHOLD_Z,
    )
    return out


def unet_rcnn_detect(raw: list, distances: list[float], time_s: list[float]) -> dict:
    from ml_common.service.unet_rcnn import MODEL, SCORE_TEXT, SEED_P, probe_unet_rcnn
    from ml_common.unet_rcnn.infer import analyze_field_unet

    status = probe_unet_rcnn()
    if not status.available or status.weights_path is None:
        raise HTTPException(503, "unet_rcnn weights are not available")
    try:
        result = analyze_field_unet(raw, distances, time_s, status.weights_path)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)[:300]) from None
    except (ImportError, ModuleNotFoundError, FileNotFoundError, RuntimeError):
        raise HTTPException(503, "unet_rcnn weights are not available") from None
    out = {key: value for key, value in result.items() if key not in DENSE and key != "region_mask"}
    out.update(
        model=MODEL,
        model_key=status.model_key,
        training_origin="real",
        implementation_sha=implementation_sha(),
        score_description=SCORE_TEXT,
        threshold=SEED_P,
    )
    return out


def unet_rcnn_v2_detect(raw: list, distances: list[float], time_s: list[float]) -> dict:
    from ml_common.service.unet_rcnn_v2 import MODEL, SCORE_TEXT, det_threshold, probe_unet_rcnn_v2
    from ml_common.unet_rcnn.infer_rcnn import analyze_field_rcnn

    status = probe_unet_rcnn_v2()
    if not status.available or status.weights_path is None:
        raise HTTPException(503, "unet_rcnn_v2 weights are not available")
    try:
        result = analyze_field_rcnn(raw, distances, time_s, status.weights_path)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)[:300]) from None
    except (ImportError, ModuleNotFoundError, FileNotFoundError, RuntimeError):
        raise HTTPException(503, "unet_rcnn_v2 weights are not available") from None
    out = {key: value for key, value in result.items() if key not in DENSE and key != "region_mask"}
    out.update(
        model=MODEL,
        model_key=status.model_key,
        training_origin="real",
        implementation_sha=implementation_sha(),
        score_description=SCORE_TEXT,
        threshold=det_threshold(),
    )
    return out


def _polarity(zone: dict) -> str:
    raw = str(zone.get("polarity") or "").lower()
    if raw in {"hot", "cold"}:
        return raw
    label = str(zone.get("class") or "").lower()
    if "cool" in label or "cold" in label:
        return "cold"
    return "hot"


def _finite(value: object, name: str) -> float:
    number = float(value)  # type: ignore[arg-type]
    if not np.isfinite(number):
        raise ValueError(f"{name} is not finite")
    return number


def http_zone(zone: dict, *, label_source: str) -> dict:
    start_m = _finite(zone["start_m"], "start_m")
    end_m = _finite(zone["end_m"], "end_m")
    if end_m < start_m:
        start_m, end_m = end_m, start_m
    t0 = _finite(zone["t_start_s"], "t_start_s")
    t1 = _finite(zone["t_end_s"], "t_end_s")
    if t1 < t0:
        t0, t1 = t1, t0
    width = abs(_finite(zone["width_m"], "width_m")) if zone.get("width_m") is not None else abs(end_m - start_m)
    contrast_raw = zone.get("peak_dT_C")
    if contrast_raw is None:
        contrast_raw = zone.get("median_contrast_c", 0.0)
    contrast = _finite(contrast_raw, "contrast")
    label = str(zone.get("class") or zone.get("shape_hypothesis") or "unknown")
    return {
        "polarity": _polarity(zone),
        "start_m": start_m,
        "end_m": end_m,
        "width_m": width,
        "t_start": str(t0),
        "t_end": str(t1),
        "t_start_s": t0,
        "t_end_s": t1,
        "duration_s": t1 - t0,
        "peak_z": None,
        "median_contrast_c": contrast,
        "peak_contrast_c": contrast,
        "score": _finite(zone.get("score") or 0.0, "score"),
        "shape_hypothesis": label,
        "label_source": label_source,
        "expert_confirmed": False,
        "n_cells": int(zone.get("n_px") or zone.get("n_cells") or 1),
    }


def _envelope(
    *,
    method: str,
    model_key: str,
    origin: str,
    score_text: str,
    threshold: float,
    zones: list[dict],
    n_valid: int,
    events: dict,
) -> dict:
    if n_valid <= 0:
        anomaly, assessment, coverage = "Unknown", "unavailable", None
    elif zones:
        anomaly, assessment, coverage = "Anomaly", "complete", 1.0
    else:
        anomaly, assessment, coverage = "Normal", "complete", 1.0
    return {
        "anomaly_status": anomaly,
        "assessment": assessment,
        "n_valid": int(n_valid),
        "n_score_available": int(n_valid),
        "score_coverage": coverage,
        "n_score_unavailable": 0,
        "zones": zones,
        "model": method,
        "model_key": model_key,
        "training_origin": origin,
        "implementation_sha": implementation_sha(),
        "score_description": score_text,
        "threshold": float(threshold),
        "manifest": {
            "method": method,
            "model_key": model_key,
            "training_origin": origin,
            "score": score_text,
            "threshold": float(threshold),
            "real_train": False,
        },
        "events_v1": events,
    }


def _field(raw: np.ndarray, distances: list[float], time_s: list[float]) -> dict:
    return {
        "raw": raw,
        "x_m": np.asarray(distances, dtype=np.float64),
        "time_s": np.asarray(time_s, dtype=np.float64),
        "dts_id": "api",
        "channel_id": "1",
    }


def _empty_events(method: str, model_key: str, distances, time_s, threshold: float, score_kind: str, threshold_kind: str) -> dict:
    from ml_common.events import build_events

    field = _field(np.zeros((len(time_s), len(distances)), dtype=np.float32), distances, time_s)
    return build_events(
        method=method,
        model_key=model_key,
        field=field,
        zones=[],
        threshold=float(threshold),
        seconds=0.0,
        score_kind=score_kind,
        threshold_kind=threshold_kind,
        device="cpu",
    )


@contextmanager
def _weights_root(root: Path):
    previous = os.environ.get("DTS_WEIGHTS_ROOT")
    os.environ["DTS_WEIGHTS_ROOT"] = str(root)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("DTS_WEIGHTS_ROOT", None)
        else:
            os.environ["DTS_WEIGHTS_ROOT"] = previous


def _require_ens(weights: WeightsStatus) -> WeightsStatus:
    if not weights.available or weights.root is None:
        raise HTTPException(503, "ens_gen2 weights are not available")
    return weights


def _prepare(raw: list, distances: list[float], time_s: list[float], method: str) -> tuple[np.ndarray, int]:
    try:
        _axes(distances, time_s)
        if len(time_s) < 2:
            raise ValueError(f"{method} needs at least two samples on each axis")
        matrix = _matrix(raw)
        if matrix.shape != (len(time_s), len(distances)):
            raise ValueError("raw must have shape [len(time_s), len(distances)]")
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)[:300]) from None
    valid = quality_mask(matrix)["valid"]
    return matrix, int(valid.sum())


def _ens_detect(raw: list, distances: list[float], time_s: list[float]) -> dict:
    # недостижимо: ens_gen2 выведена (T-ENS-OUT), оставлено для простого revert
    matrix, n_valid = _prepare(raw, distances, time_s, "ens_gen2")
    weights = _require_ens(probe_ens_gen2())
    if n_valid == 0:
        events = _empty_events(
            "ens_gen2",
            weights.model_key,
            distances,
            time_s,
            weights.threshold,
            "ens_blend_probability",
            "far_1e-3",
        )
        return _envelope(
            method="ens_gen2",
            model_key=weights.model_key,
            origin="synthetic",
            score_text=ENS_SCORE,
            threshold=weights.threshold,
            zones=[],
            n_valid=0,
            events=events,
        )
    try:
        from ml_common.adapters.dts_gen2 import FieldGen2Analyzer

        with _weights_root(weights.root):
            document, raw_zones = FieldGen2Analyzer().predict_detailed(_field(matrix, distances, time_s))
    except HTTPException:
        raise
    except FileNotFoundError:
        raise HTTPException(503, "ens_gen2 weights are not available") from None
    except (ImportError, ModuleNotFoundError):
        raise HTTPException(503, "ens_gen2 weights are not available") from None
    except (TypeError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)[:300]) from None
    if document.get("model_key") != weights.model_key:
        raise HTTPException(503, "ens_gen2 weights are not available")
    zones = [http_zone(zone, label_source="ens_gen2") for zone in raw_zones]
    zones.sort(key=lambda item: abs(float(item["score"])), reverse=True)
    return _envelope(
        method="ens_gen2",
        model_key=str(document["model_key"]),
        origin="synthetic",
        score_text=ENS_SCORE,
        threshold=float(document["threshold"]),
        zones=zones,
        n_valid=n_valid,
        events=document,
    )


def _larpathon_detect(raw: list, distances: list[float], time_s: list[float]) -> dict:
    from ml_common.events import code_sha

    model_key = f"larpathon@{code_sha()[:12]}"
    matrix, n_valid = _prepare(raw, distances, time_s, "larpathon")
    if n_valid == 0:
        events = _empty_events(
            "larpathon",
            model_key,
            distances,
            time_s,
            99.2,
            "ensemble_confidence",
            "score_percentile",
        )
        return _envelope(
            method="larpathon",
            model_key=model_key,
            origin="untrained",
            score_text=LAR_SCORE,
            threshold=99.2,
            zones=[],
            n_valid=0,
            events=events,
        )
    try:
        from ml_common.adapters.larpathon import LarpathonAnalyzer

        document, geometry = LarpathonAnalyzer(use_ae=False).predict_detailed(_field(matrix, distances, time_s))
    except (ImportError, ModuleNotFoundError):
        raise HTTPException(503, "larpathon is not available") from None
    except (TypeError, ValueError, KeyError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)[:300]) from None
    zones = [http_zone(zone, label_source="larpathon") for zone in geometry]
    return _envelope(
        method="larpathon",
        model_key=str(document["model_key"]),
        origin="untrained",
        score_text=LAR_SCORE,
        threshold=float(document["threshold"]),
        zones=zones,
        n_valid=n_valid,
        events=document,
    )


def detect_field(raw: list, distances: list[float], time_s: list[float], model: str | None) -> dict:
    if over_budget(raw, distances, time_s):
        raise HTTPException(413, "Reduce native/halo window")
    chosen = resolve_model(model)
    if chosen == "fiber":
        return fiber_detect(raw, distances, time_s)
    if chosen == "fiber_nn":
        return fiber_nn_detect(raw, distances, time_s)
    if chosen == "unet_rcnn":
        return unet_rcnn_detect(raw, distances, time_s)
    if chosen == "unet_rcnn_v2":
        return unet_rcnn_v2_detect(raw, distances, time_s)
    # недостижимо: ens_gen2 выведена (T-ENS-OUT), оставлено для простого revert
    if chosen == "ens_gen2":
        return _ens_detect(raw, distances, time_s)
    return _larpathon_detect(raw, distances, time_s)


def sentinel_max() -> float:
    return float(SENTINEL_MAX)
