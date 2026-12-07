# MLOps 2026WS

Репозиторий с лабораторными работами по курсу MLOps (МИСИС, 2026WS).

## Структура

- [`lab1/`](lab1/README.md) — **ЛР №1: FastAPI-сервис, Pydantic-схемы, автотесты и CI-проверки** (реальные модули `fiber/`, `ml_common/service/`, `tests/` и workflows из DTS-проекта + анализ особенностей реализации).
- [`lab2/`](lab2/README.md) — **ЛР №2: Контейнеризация ML-сервиса** (реальные `Dockerfile.ml`, `Dockerfile.ml-runner`, `compose.ml*.yaml`, `.dockerignore`, `ops/`-скрипты с non-root и без секретов в образе, тесты контекста из DTS-проекта).
- [`lab3/`](lab3/README.md) — **ЛР №3: Управление конфигурациями, версионирование и трекинг экспериментов** (реальная файлово-манифестная система трекинга, реестра релизов и гейтов приёмки из `field_ensemble/` и `models/weights/` DTS-проекта + сравнение с Hydra/DVC/MLflow).
- [`lab4/`](lab4/README.md) — **ЛР №4: Дообучение LoRA-адаптера** (выполненный ноутбук `lab4_lora_detox.ipynb` на `Qwen/Qwen2.5-1.5B-Instruct` + `s-nlp/ru_paradetox`, 5 запусков в MLflow, графики, отложенный тест и сохранённый адаптер через Git LFS).
