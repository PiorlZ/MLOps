"""Локальные артефакты, которых нет в git и в CI-поллере (T-CI10).

Записи МГТС (`artifacts/records/1..6`) и research-веса (`models/weights/*`)
в репозиторий не коммитятся (.gitignore, RULES §2). Тесты, которым они нужны,
помечены `skipif`: где артефакты есть — тест работает как обычно,
где их нет (CI на Xeon, чистый клон) — тест пропускается с причиной.
Проверки закоммиченных docs/evidence/* вынесены в отдельные тесты и идут всегда.
Подробности: docs/testing/known-failures.md.
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "artifacts" / "records"
WEIGHTS = ROOT / "models" / "weights"

RECORDS_PRESENT = all(
    (RECORDS / name / file).is_file() for name in "123456" for file in ("time_s.npy", "time_iso.npy")
)
RESIDUAL_WEIGHTS_PRESENT = (WEIGHTS / "research_residual_cnn.pt").is_file()
CONTEXT_WEIGHTS_PRESENT = (WEIGHTS / "research_context_cnn.pt").is_file()


def _inventory_weights_present() -> bool:
    """Все веса, перечисленные в закоммиченном инвентаре, лежат локально."""
    stored = json.loads((ROOT / "docs" / "evidence" / "model_inventory.json").read_text(encoding="utf-8"))
    paths = [row["weight_path"] for row in stored["rows"] if row["weight_path"]]
    return bool(paths) and all((ROOT / path).is_file() for path in paths)


INVENTORY_WEIGHTS_PRESENT = _inventory_weights_present()

needs_records = pytest.mark.skipif(
    not RECORDS_PRESENT,
    reason="нет локальных записей МГТС artifacts/records/1..6 (не в git), T-CI10",
)
needs_residual_weights = pytest.mark.skipif(
    not RESIDUAL_WEIGHTS_PRESENT,
    reason="нет research-веса models/weights/research_residual_cnn.pt (не в git), T-CI10",
)
needs_records_and_context_weights = pytest.mark.skipif(
    not (RECORDS_PRESENT and CONTEXT_WEIGHTS_PRESENT),
    reason="нет записей МГТС artifacts/records или веса models/weights/research_context_cnn.pt (не в git), T-CI10",
)
needs_inventory_weights = pytest.mark.skipif(
    not INVENTORY_WEIGHTS_PRESENT,
    reason="нет полного набора research-весов из docs/evidence/model_inventory.json (не в git), T-CI10",
)


def require_model_assets() -> bool:
    """В CI отсутствие модельных артефактов — падение, а не skip.

    Включается `DTS_REQUIRE_MODEL_ASSETS=1` или автоматически в worktree
    поллера Xeon (`/opt/ci/run/wt-<sha>`, см. ops/ci/run/run.sh).
    """
    if os.environ.get("DTS_REQUIRE_MODEL_ASSETS") == "1":
        return True
    return ROOT.as_posix().startswith("/opt/ci/run/")


def missing_model_asset(reason: str) -> None:
    """Локально — skip; в CI (require_model_assets) — fail."""
    if require_model_assets():
        pytest.fail(f"{reason} (DTS_REQUIRE_MODEL_ASSETS / CI-поллер: артефакт обязан быть)")
    pytest.skip(reason)


def same_as_download(committed: Path, download: Path) -> None:
    """Сверка с исходной выгрузкой автора — только на его машине.

    Путь вида C:\\Users\\...\\Downloads есть лишь у автора; в CI и на других
    машинах закоммиченная копия закреплена sha256 (lf_sha256) в самих тестах.
    """
    if download.is_file():
        assert committed.read_bytes() == download.read_bytes()


def lf_sha256(path: Path) -> str:
    """sha256 от байтов с LF: .gitattributes держит docs/evidence/* в LF."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
