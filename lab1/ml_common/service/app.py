"""Drop-in замена web ml-compat. Порт 8082. Без query model детект остаётся fiber."""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from fiber.denoise import apply_method, residual
from fiber.grid import validate_axis
from fiber.quality import quality_mask
from ml_common.service.catalog import asset_path, card_document, health_summary, models_document
from ml_common.service.detect import detect_field, sentinel_max
from ml_common.service.identity import implementation_sha, listen_port
from ml_common.service.weights import probe_ens_gen2

METHODS = ("identity", "median_x3", "median_x5")


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    method: Literal["identity", "median_x3", "median_x5"] = "median_x3"
    raw: list[float] = Field(min_length=1, max_length=20000)
    distances: list[float] = Field(min_length=1, max_length=20000)


class FieldInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    raw: list[list[float | None]] = Field(min_length=1, max_length=10000)
    distances: list[float] = Field(min_length=2, max_length=20000)
    time_s: list[float] = Field(min_length=1, max_length=10000)


def _jsonable(value):
    """Тело 422 не должно снова содержать NaN: json.dumps его отвергает."""
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def create_app() -> FastAPI:
    app = FastAPI(title="haklolarp-ml", version="0.1.0")

    @app.exception_handler(RequestValidationError)
    async def reject_invalid(_request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": _jsonable(exc.errors())})

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "service": "haklolarp-ml",
            "implementation_sha": implementation_sha(),
            "build_sha": implementation_sha(),
            "device": "cpu",
            "training_origin": "untrained",
            "denoise_methods": list(METHODS),
            "sentinel_max": sentinel_max(),
            "port": listen_port(),
            # default_model, model_training_origin и выведенные модели берутся из каталога
            # (ml_common/catalog/catalog.json), а не хардкодом (T-ENS-OUT).
            **health_summary(),
        }

    @app.get("/methods")
    def methods() -> dict:
        sha = implementation_sha()
        return {
            name: {
                "family": "standard",
                "implementation_sha": sha,
                "training_origin": "untrained",
            }
            for name in METHODS
        }

    @app.get("/models")
    def models() -> dict:
        return models_document(probe_ens_gen2())

    @app.get("/models/{key}/card")
    def model_card(key: str) -> dict:
        return card_document(key)

    @app.get("/models/{key}/assets/{filename}")
    def model_asset(key: str, filename: str) -> FileResponse:
        path = asset_path(key, filename)
        return FileResponse(path)

    @app.post("/denoise/profile")
    def denoise(body: Profile) -> dict:
        if len(body.raw) != len(body.distances):
            raise HTTPException(422, "Native axis and profile differ")
        try:
            validate_axis(body.distances, "distances")
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        raw = np.asarray(body.raw, dtype=np.float32)[None, :]
        valid = quality_mask(raw)["valid"]
        clean = apply_method(body.method, raw, valid)
        noise = residual(raw, clean, valid)
        return {
            "method": body.method,
            "implementation_sha": implementation_sha(),
            "training_origin": "untrained",
            "n_valid": int(valid.sum()),
            "denoised": [float(value) if np.isfinite(value) else None for value in clean[0]],
            "residual": [float(value) if np.isfinite(value) else None for value in noise[0]],
        }

    @app.post("/detect/field")
    def detect(body: FieldInput, model: str | None = None) -> dict:
        return detect_field(body.raw, body.distances, body.time_s, model)

    return app


app = create_app()
