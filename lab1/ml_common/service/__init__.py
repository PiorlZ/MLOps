"""HTTP-сервис и прежняя точка predict_field.

`uvicorn ml_common.service.app:app` поднимает приложение. Импорт `predict_field`
не тянет FastAPI: так устроен CLI.
"""
from __future__ import annotations

from ml_common.adapters import get_analyzer


def predict_field(model: str, field: dict, **kwargs) -> dict:
    """События dts-events/1. fiber.api вызывает это только при явном model=."""
    return get_analyzer(model, **kwargs).predict(field)


def __getattr__(name: str):
    if name in {"app", "create_app"}:
        from ml_common.service.app import app, create_app

        return {"app": app, "create_app": create_app}[name]
    raise AttributeError(name)


__all__ = ["app", "create_app", "predict_field"]
