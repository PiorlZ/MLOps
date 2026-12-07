# Лабораторная работа №1. Разработка ML-сервиса на FastAPI

Материалы извлечены «как есть» из продакшен-решения DTS-мониторинга и соответствуют теме [ЛР №1](https://github.com/turnipseason/MLOps_2026WS/blob/main/Labs/lab_1.md): REST API на FastAPI, Pydantic-валидация, отделение сервиса от весов моделей, `pytest`-тестирование и автоматические проверки качества кода.

---

## 1. Какие файлы перенесены и почему они подходят

| Файл / папка | Роль в проекте | Соответствие требованиям ЛР №1 |
|---|---|---|
| `ml_common/service/app.py`, `catalog.py`, `detect.py`, `weights.py`, `identity.py`, `fiber_nn.py`, `unet_rcnn.py`, `unet_rcnn_v2.py` | Основной HTTP-сервис (`haklolarp-ml`, порт `8082`) | Разделение FastAPI-роутов, схем, инференса и каталога моделей |
| `fiber/api.py`, `fiber/pipeline.py`, `fiber/denoise/`, `fiber/anomaly/`, `fiber/classify/`, `fiber/quality.py`, `fiber/grid.py` | Исторический FastAPI-интерфейс и DSP/аналитический конвейер | Модульная архитектура ML-пакета без хранения весов в коде |
| `solutions/larpathon/mgts_anomaly.py`, `ml_common/catalog/`, `ml_common/schema/` | Инференс-адаптер и JSON-схемы контракта `dts-events/1` | Контрактная типизация и валидация данных |
| `tests/test_ml_service.py`, `test_ml_common.py`, `test_pipeline.py`, `test_quality.py`, `tests/_local_assets.py`, `tests/data/mini.csv` | Набор автотестов на `pytest` + `fastapi.testclient.TestClient` | Проверка эндпоинтов, лимитов (413/422), каталога и инференса |
| `requirements-api.txt`, `requirements-dev.txt`, `pyproject.toml` | Разделение runtime- и dev-зависимостей | Изоляция API-зависимостей (`fastapi`, `uvicorn`, `pydantic`) от тестовых (`pytest`, `httpx`) |
| `ci_workflows/test-ml-pr.yml`, `ci_workflows/pr-gate.yml` | GitHub Actions workflow-проверки на PR *(в оригинале лежат в `.github/workflows/`)* | Автоматизация прогона тестов и линтинга перед слиянием |

---

## 2. Что и как реализовано в проекте

1. **FastAPI и Pydantic-схемы (`ml_common/service/app.py` и `fiber/api.py`):**
   - Определены строгие схемы `Profile` и `FieldInput` (`ConfigDict(extra="forbid", allow_inf_nan=False)`, ограничения `min_length` / `max_length`), а также кастомный обработчик `RequestValidationError` с защитой от `NaN`/`Infinity` в JSON-ответе `422`.
   - Реализованы эндпоинты:
     - `GET /health` — статус сервиса, `implementation_sha`, список методов шумоподавления, сводка каталога моделей (`health_summary()`);
     - `GET /methods` — список методов предобработки (`identity`, `median_x3`, `median_x5`);
     - `GET /models` и `GET /models/{key}/card` — каталог доступных моделей, статус готовности и карточки;
     - `POST /denoise/profile` — шумоподавление 1D-профиля;
     - `POST /detect/field?model=...` — детекция аномалий по 2D-полю температур с бюджетными лимитами (`413` при превышении 1 000 000 ячеек) и явной блокировкой выведенных моделей (`422` для `ens_gen2`).
2. **Веса не хранятся в Git:**
   - Каталог и веса монтируются извне (`DTS_MODELS_DIR`), при отсутствии весов сервис остаётся работоспособным на аналитическом конвейере `fiber`, а модели без весов помечаются `available: false` в `/models` (или отдают `503`).
3. **Тестирование (`tests/`):**
   - `test_ml_service.py` проверяет соответствие `/detect/field` старому `fiber.api`, статус `/health`, `/models`, отказ `422` для выведенных моделей, защиту от path traversal / symlink escape в карточках и роундтрип SHA-256 манифеста.

---

## 3. Проверка тестов в текущей папке

Локальный запуск на Windows (`Python 3.13`, `PYTHONPATH=. py -3.13 -m pytest tests -ra`):
- **26 passed**, **2 skipped** (`_local_assets.py`: нет релизного бандла `ens_gen2@d0e60b4c5277` в репозитории — штатно скипается без `/opt/haklolarp-models`), **1 failed** (`test_catalog_card_asset_and_escape` падает на Windows `WinError 1314` при создании `symlink_to` без прав администратора / Developer Mode; в Linux-окружении CI проходит).

```bash
cd lab1
pip install -r requirements-dev.txt
PYTHONPATH=. pytest tests -ra
```

Запуск сервиса локально:

```bash
cd lab1
PYTHONPATH=. uvicorn ml_common.service.app:app --host 127.0.0.1 --port 8082
```

---

## 4. Отличия от формального ТЗ ЛР №1

| Требование `lab_1.md` | Как сделано в проекте (факт) | Почему так сделано |
|---|---|---|
| Локальные `pre-commit` хуки (`.pre-commit-config.yaml` с `black`, `flake8`, `isort`, `mypy`) | Локального `.pre-commit-config.yaml` нет; автоматические проверки вынесены в GitHub Actions (`pr-gate.yml`, `test-ml-pr.yml`) и конфиги `.yamllint` / `.markdownlint.yaml` | В командном проекте контроль перенесли на серверный CI-гейт PR. |
| Эндпоинты `/health`, `/predict`, `/predict_batch`, `/model_info` | Есть `/health`, `/methods`, `/models`, `/models/{key}/card`, `/denoise/profile`, `/detect/field` | Имена эндпоинтов отражают предметную область DTS (1D-профиль и 2D-поле), а метаданные моделей отдаёт `/models` и `/models/{key}/card`. |
| Методика TDD (тесты пишутся строго до кода) | Интеграционные и контрактные тесты (`test_ml_service.py`) развивались параллельно с рефакторингом сервиса (`T-CI10`, `T-ENS-OUT`) | На старте проекта API прототипировался быстро, а жёсткий контракт тестами оформили при выделении `ml_common.service`. |
