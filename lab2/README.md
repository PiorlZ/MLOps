# Лабораторная работа №2. Контейнеризация ML-сервиса

Материалы перенесены «как есть» из продакшен-инфраструктуры DTS-проекта и соответствуют теме [ЛР №2](https://github.com/turnipseason/MLOps_2026WS/blob/main/Labs/lab_2.md): упаковка FastAPI ML-сервиса в Docker, настройка `docker-compose`, разделение слоёв, безопасность (`non-root` и отсутствие секретов в образе) и тесты контейнеризации.

---

## 1. Какие файлы перенесены и почему они подходят

| Файл | Назначение в проекте | Соответствие требованиям ЛР №2 |
|---|---|---|
| `Dockerfile.ml` | Ранний облегчённый Dockerfile для `fiber.api:app` (`python:3.14-slim`, без PyTorch) | Базовый «неусиленный» образ (точка сравнения «до») |
| `Dockerfile.ml-runner` | Продакшен-образ CPU-сервиса `ml_common.service.app:app` (`python:3.12-slim`) | Установка зависимостей до копирования кода, пин версий, внешние веса, `USER mlrunner`, `HEALTHCHECK` |
| `compose.ml.yaml` | Основной Compose-файл стенда (поднимает `api` на `8082` и `ml-runner` на `8083`) | Порты, лимиты CPU/RAM (`cpuset`, `mem_limit`), `volumes` `:ro`, переменные окружения |
| `compose.ml-runner.yaml` | Автономный Compose-файл для `ml-runner` (порт `8082`) | Запуск сервиса и проброс каталога моделей одной командой |
| `.dockerignore` | Исключение тяжёлых и лишних директорий из контекста сборки | Убирает `.git`, `.venv`, `artifacts`, `models/weights`, `*.csv`, `MGTS_data`, `haklolarp.zip` |
| `requirements-api.txt`, `requirements-ml-runner.txt`, `constraints-ml-runner.txt` | Зависимости API/раннера и зафиксированные `pip freeze`-ограничения | Воспроизводимая установка без лишнего GPU-стека (`torch` с CPU-индекса) |
| `ops/ml-runner-entrypoint.sh` | Точка входа контейнера с жёсткой проверкой `id -u` | Гарантирует отказ запуска, если контейнер случайно запущен от `root` |
| `ops/deploy-ml.sh`, `scripts/fetch_weights.sh`, `scripts/weights_transfer.py` | Скрипты выкатки и доставки весов на хост до запуска контейнера | Реализует требование «веса и токены не попадают в образ и Dockerfile» |
| `tests/test_ml_runner_ops.py`, `tests/test_runner_image_context.py` | Автотесты Compose, Dockerfile, `.dockerignore` и чистоты контекста | Автоматическая проверка безопасности (`USER mlrunner`), env и контекста сборки |

---

## 2. Что и как реализовано в проекте

1. **Оптимизация слоёв и зависимостей (`Dockerfile.ml-runner`):**
   - Сначала копируются только файлы зависимостей (`requirements-ml-runner.txt`, `requirements-api.txt`, `constraints-ml-runner.txt`), затем выполняется `pip install --no-cache-dir`, а `torch` ставится отдельно с CPU-индекса (`https://download.pytorch.org/whl/cpu`), чтобы не тянуть гигабайты CUDA-библиотек.
   - Код (`ml_common`, `fiber`, `field_ensemble/dts`, `solutions/larpathon/mgts_anomaly.py`) копируется **после** установки пакетов — изменения в Python-коде не инвалидируют кэш тяжёлого слоя `pip install`.
   - Файл `.dockerignore` отсекает датасеты (`*.csv`, `MGTS_data`), кэши, артефакты и веса (`models/weights`).
2. **Внешние веса и отсутствие секретов в образе:**
   - Веса моделей **не запекаются в Docker-образ** и не хранятся в Git: скрипт `ops/deploy-ml.sh` скачивает их на хост через `scripts/fetch_weights.sh` (токен GitHub читается только на хосте), после чего Compose монтирует хостовый каталог в контейнер в режиме **только чтение** (`:/opt/haklolarp-models:ro`).
3. **Безопасность (`non-root`):**
   - В `Dockerfile.ml-runner` создаётся системный пользователь `mlrunner` (UID/GID `10001`, `--shell /usr/sbin/nologin`) и задаётся `USER mlrunner`.
   - Дополнительно `ops/ml-runner-entrypoint.sh` на старте проверяет `if [ "$(id -u)" -eq 0 ]; then exit 1; fi`.
4. **Воспроизводимость и мониторинг:**
   - В образ передаётся `ARG GIT_SHA` и сохраняется в `/app/IMPLEMENTATION_SHA`, а `HEALTHCHECK` каждые 30 секунд опрашивает `http://127.0.0.1:8082/health`.

---

## 3. Отличия от формального ТЗ ЛР №2

| Требование `lab_2.md` | Как сделано в проекте (факт) | Почему так сделано |
|---|---|---|
| **Multi-stage build** (отдельная стадия `builder` и `runtime`) | `Dockerfile.ml-runner` одностадийный поверх `python:3.12-slim` (облегчённый образ достигнут за счёт `slim`, `--no-cache-dir`, CPU-wheel PyTorch и выноса весов во внешний volume) | В сервисе не требовалась компиляция C/C++-зависимостей при сборке образа (использовались готовые wheels), поэтому отказ от multi-stage упростил CI. |
| **Замер и сравнение размера образа «до и после»** | В репозитории зафиксированы два разных файла (`Dockerfile.ml` без Torch и `Dockerfile.ml-runner` с CPU-Torch), но таблица `docker images` до/после оптимизации не сохранялась | В самом проекте оптимизация контекста проверялась автотестами (`test_runner_image_context.py`). |
| **Запуск тестов внутри контейнера (`docker run ... pytest`)** | Контейнерный раннер собирает только runtime-код без `tests/` и `requirements-dev.txt`, а тесты (`test_ml_runner_ops.py`, `test_runner_image_context.py`) запускаются в CI и имитируют Docker-контекст | Сделано намеренно, чтобы не раздувать продовый образ тестовыми пакетами. |
| **Непривилегированный пользователь в `Dockerfile.ml`** | `USER mlrunner` реализован в `Dockerfile.ml-runner` и `entrypoint`, а ранний `Dockerfile.ml` запускается от `root` | `Dockerfile.ml` остался как облегчённый базовый вариант до харденинга. |
