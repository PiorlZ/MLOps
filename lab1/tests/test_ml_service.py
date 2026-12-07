"""Контракт сервиса: model=, /models, карточка, лимиты, сверка манифеста."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from _local_assets import missing_model_asset

from ml_common.service.app import app
from ml_common.service.weights import reset_weights_cache

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient


def _release_dir() -> Path | None:
    candidates = [
        Path("/workspace/plan_work/pipeline/weights/ens_gen2@d0e60b4c5277"),
        Path("/workspace/plan_work/pipeline/fake_opt/ens_gen2@d0e60b4c5277"),
        Path("/opt/haklolarp-models/ens_gen2@d0e60b4c5277"),
    ]
    for path in candidates:
        if (path / "manifest.json").is_file():
            return path
    return None


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("DTS_MODELS_DIR", str(tmp_path / "no-weights"))
    monkeypatch.setenv("DTS_CATALOG_DIR", str(tmp_path / "catalog"))
    (tmp_path / "catalog").mkdir()
    reset_weights_cache()
    with TestClient(app) as test_client:
        yield test_client
    reset_weights_cache()


def _hot_body():
    hot = np.full((12, 100), 22.0)
    hot[:, 45:51] = 28.0
    return {
        "raw": hot.tolist(),
        "distances": list(range(100)),
        "time_s": (np.arange(12) * 60).tolist(),
    }


def test_default_matches_fiber_api_and_named_fiber(client):
    from fiber.api import app as fiber_app

    body = _hot_body()
    with TestClient(fiber_app) as fiber_client:
        previous = fiber_client.post("/detect/field", json=body)
    current = client.post("/detect/field", json=body)
    named = client.post("/detect/field", params={"model": "fiber"}, json=body)
    assert previous.status_code == 200 and current.status_code == 200
    assert current.json() == previous.json()
    assert named.json() == current.json()
    assert current.json()["anomaly_status"] == "Anomaly"
    assert current.json()["zones"][0]["shape_hypothesis"] == "Local_Heating"
    assert "events_v1" not in current.json()


def test_models_builtin_lists_runnable_and_marks_ens_unavailable(client):
    payload = client.get("/models").json()
    # Запасной каталог тоже не предлагает ens_gen2 (выведена 2026-10-24, обучена на синтетике).
    assert payload["default_model"] == "fiber"
    assert payload["detect_without_model"] == "fiber"
    assert payload["catalog_source"] == "builtin"
    by_key = {item["key"]: item for item in payload["models"]}
    assert set(by_key) == {"ens_gen2", "fiber", "larpathon"}
    assert by_key["fiber"]["runnable"] is True and by_key["fiber"]["available"] is True
    assert by_key["fiber"]["score_text"] == "fiber Spatial Z |Z|>=3.5"
    assert by_key["ens_gen2"]["runnable"] is False
    assert by_key["ens_gen2"]["status"] == "withdrawn"
    assert by_key["ens_gen2"]["available"] is False
    assert by_key["ens_gen2"]["score_text"] == "ens_gen2 probability>=0.858"
    assert by_key["larpathon"]["status"] == "beta"
    assert by_key["ens_gen2"]["default"] is False
    assert by_key["fiber"]["default"] is True


def test_withdrawn_ens_gen2_is_422_and_fiber_still_runs(client):
    for name in ("ens_gen2", "dts_gen2"):
        missing = client.post(
            "/detect/field",
            params={"model": name},
            json={"raw": [[1.0, 1.0], [1.0, 1.0]], "distances": [0, 1], "time_s": [0, 60]},
        )
        assert missing.status_code == 422, name
        assert "выведена из работы" in missing.json()["detail"]
    fiber = client.post(
        "/detect/field",
        json={"raw": [[None, None], [None, None]], "distances": [0, 1], "time_s": [0, 60]},
    )
    assert fiber.status_code == 200
    assert fiber.json()["anomaly_status"] == "Unknown"


def test_catalog_card_asset_and_escape(client, monkeypatch, tmp_path):
    root = tmp_path / "cat"
    (root / "cards").mkdir(parents=True)
    (root / "assets").mkdir()
    (root / "cards" / "fiber.json").write_text(
        json.dumps({"description": "опора", "images": [{"file": "assets/dot.txt", "caption": "схема"}]}),
        encoding="utf-8",
    )
    (root / "cards" / "old.json").write_text(json.dumps({"description": "архив"}), encoding="utf-8")
    (root / "assets" / "dot.txt").write_text("png-bytes", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    (root / "assets" / "leak.txt").symlink_to(outside)
    (root / "catalog.json").write_text(
        json.dumps({
            "schema": "dts-model-catalog/1",
            "default_model": "ens_gen2",
            "models": [
                {
                    "key": "fiber",
                    "title": "Spatial Z",
                    "kind": "runnable",
                    "runnable": True,
                    "default": False,
                    "status": "baseline",
                    "short_description": "z",
                    "score": {"name": "Spatial Z", "unit": "|Z|", "threshold": 3.5, "meaning": "fiber"},
                    "metrics_source": "docs/x.md",
                    "card": "cards/fiber.json",
                },
                {
                    "key": "ens_gen2",
                    "title": "GEN2",
                    "kind": "runnable",
                    "runnable": True,
                    "default": True,
                    "status": "release",
                    "short_description": "выпуск",
                    "score": {"name": "probability", "unit": "probability", "threshold": 0.858, "meaning": "p"},
                    "metrics_source": "docs/y.md",
                    "card": "cards/ens_gen2.json",
                },
                {
                    "key": "old_winner",
                    "title": "старый",
                    "kind": "research",
                    "runnable": False,
                    "default": False,
                    "status": "research",
                    "short_description": "не запускается",
                    "score": {"name": "IoU", "unit": "iou", "threshold": 0.1, "meaning": "архив"},
                    "metrics_source": "docs/z.md",
                    "card": "cards/old.json",
                },
            ],
        }),
        encoding="utf-8",
    )
    monkeypatch.setenv("DTS_CATALOG_DIR", str(root))
    listed = client.get("/models").json()
    assert listed["catalog_source"] == "file"
    assert listed["default_model"] == "ens_gen2"
    keys = {item["key"]: item for item in listed["models"]}
    assert keys["old_winner"]["runnable"] is False
    assert keys["old_winner"]["available"] is False
    assert keys["fiber"]["score_text"] == "fiber Spatial Z |Z|>=3.5"
    card = client.get("/models/fiber/card")
    assert card.status_code == 200
    assert card.json()["description"] == "опора"
    asset = client.get("/models/fiber/assets/dot.txt")
    assert asset.status_code == 200
    assert asset.text == "png-bytes"
    assert client.get("/models/fiber/assets/leak.txt").status_code == 404
    assert client.get("/models/fiber/assets/..%2Fsecret.txt").status_code == 404
    assert client.get("/models/missing/card").status_code == 404
    refused = client.post(
        "/detect/field",
        params={"model": "old_winner"},
        json={"raw": [[1.0, 1.0]], "distances": [0, 1], "time_s": [0]},
    )
    assert refused.status_code == 422


def test_strict_body_and_limits(client):
    ok = {"raw": [[1.0, 2.0]], "distances": [0, 1], "time_s": [0]}
    assert client.post("/detect/field", json={**ok, "extra": 1}).status_code == 422
    assert client.post("/detect/field", json={**ok, "model": "fiber"}).status_code == 422
    nan = client.post(
        "/detect/field",
        content=b'{"raw": [[NaN, 1.0]], "distances": [0, 1], "time_s": [0]}',
        headers={"content-type": "application/json"},
    )
    assert nan.status_code == 422
    infinite = client.post(
        "/denoise/profile",
        content=b'{"raw": [Infinity, 1], "distances": [0, 1]}',
        headers={"content-type": "application/json"},
    )
    assert infinite.status_code == 422
    assert client.post(
        "/detect/field",
        json={"raw": [[22.0, 22.0]], "distances": [0, 200_001], "time_s": [0]},
    ).status_code == 413
    times = list(range(200))
    assert client.post(
        "/detect/field",
        json={
            "raw": [[1.0, 2.0] for _ in times],
            "distances": [0.0, 100_000.0],
            "time_s": [float(item) for item in times],
        },
    ).status_code == 413
    assert client.post(
        "/detect/field",
        json={"raw": [[22.0] * 3], "distances": [0, 0, 2], "time_s": [0]},
    ).status_code == 422
    assert client.post("/detect/field", params={"model": "no-such"}, json=ok).status_code == 422


def test_cell_budget_413(client):
    rows = 1000
    cols = 1001
    body = {
        "raw": [[0.0] * cols for _ in range(rows)],
        "distances": [float(index) for index in range(cols)],
        "time_s": [float(index) for index in range(rows)],
    }
    assert sum(len(row) for row in body["raw"]) == 1_001_000
    response = client.post("/detect/field", json=body)
    assert response.status_code == 413


def test_manifest_roundtrip_and_mismatch(client, monkeypatch, tmp_path):
    from scripts.gen_weights_manifest import main as gen_main

    root = tmp_path / "bundle"
    (root / "models_release").mkdir(parents=True)
    (root / "weights.bin").write_bytes(b"not-a-secret")
    assert gen_main(["--dir", str(root), "--out", str(root / "manifest.json")]) == 0
    monkeypatch.setenv("DTS_MODELS_DIR", str(root))
    reset_weights_cache()
    status = client.get("/models").json()
    ens = next(item for item in status["models"] if item["key"] == "ens_gen2")
    assert ens["available"] is False
    assert ens["unavailable_reason"] == "incomplete"

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts_sha256"]["weights.bin"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    reset_weights_cache()
    again = client.get("/models").json()
    ens = next(item for item in again["models"] if item["key"] == "ens_gen2")
    assert ens["available"] is False
    assert ens["unavailable_reason"] in {"incomplete", "mismatch", "identity"}


def test_release_manifest_is_available_when_mounted(client, monkeypatch):
    release = _release_dir()
    if release is None:
        missing_model_asset("нет релиза ens_gen2@d0e60b4c5277 с manifest.json (не в git; в CI — /opt/haklolarp-models), T-CI10")
    monkeypatch.setenv("DTS_MODELS_DIR", str(release))
    reset_weights_cache()
    payload = client.get("/models").json()
    ens = next(item for item in payload["models"] if item["key"] == "ens_gen2")
    # Веса на месте, но модель выведена: не запускается, версия весов остаётся для истории.
    assert ens["available"] is False
    assert ens["model_key"].startswith("ens_gen2@")
    assert ens["weights_sha256"]
    assert ens["runnable"] is False


def test_ens_gen2_is_422_even_with_weights_mounted(client, monkeypatch):
    release = _release_dir()
    if release is None:
        missing_model_asset("нет релиза ens_gen2@d0e60b4c5277 с manifest.json (не в git; в CI — /opt/haklolarp-models), T-CI10")
    monkeypatch.setenv("DTS_MODELS_DIR", str(release))
    reset_weights_cache()
    response = client.post(
        "/detect/field",
        params={"model": "ens_gen2"},
        json={"raw": [[22.0] * 8 for _ in range(4)], "distances": [i * 0.25 for i in range(8)], "time_s": [i * 120.0 for i in range(4)]},
    )
    assert response.status_code == 422
    assert "синтетич" in response.json()["detail"]


def test_larpathon_small_field_returns_events(client):
    raw = [[22.0] * 40 for _ in range(16)]
    for row in raw[4:12]:
        for col in range(8, 20):
            row[col] = 45.0
    response = client.post(
        "/detect/field",
        params={"model": "larpathon"},
        json={
            "raw": raw,
            "distances": [index * 0.25 for index in range(40)],
            "time_s": [index * 60.0 for index in range(16)],
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["events_v1"]["schema"] == "dts-events/1"
    assert body["events_v1"]["method"] == "larpathon"
    assert body["model"] == "larpathon"
    assert "clean" not in body and "z" not in body
    for zone in body["zones"]:
        for key in ("start_m", "end_m", "t_start_s", "t_end_s", "width_m", "polarity", "peak_z", "shape_hypothesis"):
            assert key in zone


def test_larpathon_empty_field_is_unknown(client):
    response = client.post(
        "/detect/field",
        params={"model": "larpathon"},
        json={"raw": [[None, None], [None, None]], "distances": [0, 1], "time_s": [0, 60]},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["anomaly_status"] == "Unknown"
    assert body["events_v1"]["schema"] == "dts-events/1"
    assert body["events_v1"]["method"] == "larpathon"
    assert "clean" not in body and "z" not in body


def test_methods_are_the_three_standard_names(client):
    methods = client.get("/methods").json()
    assert set(methods) == {"identity", "median_x3", "median_x5"}
    assert methods["median_x5"]["family"] == "standard"
    assert methods["identity"]["training_origin"] == "untrained"
