# Лабораторная работа №4. Дообучение LoRA-адаптера

## Задача и данные

- **Задача:** переписывание токсичных русскоязычных комментариев в нейтральный и вежливый стиль с сохранением смысла (*Russian Text Detoxification*).
- **Датасет:** [`s-nlp/ru_paradetox`](https://huggingface.co/datasets/s-nlp/ru_paradetox)
- **Подготовленные сплиты** (дедупликация по `ru_toxic_comment`, `seed = 42`, строго без пересечений между выборками):
  - `data/train.jsonl` — **800** примеров (`sha256: 5cae7b69e4281f6505e9b8a4815c4f077859ebb3a41b35941cc7e889c6fd77d4`)
  - `data/val.jsonl` — **150** примеров (`sha256: edecd4ebdc1df2cb17046afdaafdf7acb3f8f8c47ba80e543101da20d3cd8887`)
  - `data/test.jsonl` — **150** примеров (`sha256: 5c857ff7a25d463c8808920cd02562936289d85a4234c329a0fef64e9c7d5db8`)

## Базовая модель и стек

- **Модель:** `Qwen/Qwen2.5-1.5B-Instruct` (`bfloat16`, commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`)
- **Инструменты:** `peft==0.22.0`, `trl==1.19.0` (`SFTTrainer`), `transformers==5.8.0`, `mlflow==3.18.0`, `sacrebleu==2.6.0`, `sentence-transformers==5.4.1`
- **Оборудование:** NVIDIA GeForce RTX 4080 SUPER (16 GB)

## Результаты экспериментов (Validation, 150 примеров)

| Run | `r` | `alpha` | `lr` | `target_modules` | Trainable % | Train Loss | Val Loss | Time (s) | Peak VRAM (MB) | STA | `Sim_src` | `chrF++` | `ROUGE-L` | `J-score` | Refusal Rate |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_no_lora` | 0 | 0 | — | `none` | 0.00% | — | — | — | — | 0.8867 | 0.5426 | 21.74 | 0.1755 | 0.4517 | 0.2800 |
| `run1_r8_lr2e-4_all` | 8 | 16 | `2e-4` | `all-linear` | 0.59% | 0.9106 | 0.9639 | 84.82 | 5986.9 | 0.7733 | 0.8061 | 55.61 | 0.5951 | 0.6129 | 0.0067 |
| `run2_r16_lr2e-4_all` | 16 | 32 | `2e-4` | `all-linear` | 1.18% | 0.8547 | **0.9491** | 84.28 | 6127.1 | 0.8267 | 0.7941 | 55.22 | 0.5925 | 0.6473 | 0.0067 |
| **`run3_r32_lr2e-4_all`** | **32** | **64** | **`2e-4`** | **`all-linear`** | **2.34%** | **0.7958** | 0.9516 | 85.27 | 6444.9 | **0.8667** | 0.7908 | **55.95** | 0.5878 | **0.6789** | 0.0133 |
| `run4_r16_lr5e-5_all` | 16 | 32 | `5e-5` | `all-linear` | 1.18% | 1.0070 | 1.0080 | 84.21 | 6127.1 | 0.5800 | 0.8257 | 54.44 | 0.5867 | 0.4575 | 0.0200 |
| `run5_r16_lr2e-4_qv` | 16 | 32 | `2e-4` | `q_proj,v_proj` | 0.14% | 1.0230 | 1.0150 | 63.15 | 5878.2 | 0.5800 | 0.8400 | 55.39 | 0.6027 | 0.4661 | 0.0333 |

## Финальная оценка (Test, 150 примеров)

| Модель | STA | `P(non-toxic)` | `Sim_src` | `Sim_ref` | `chrF++` | `ROUGE-L` | `J-score` | Refusal Rate | Len Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Исходная (`Qwen2.5-1.5B-Instruct`) | 0.8800 | 0.8724 | 0.5612 | 0.5429 | 22.37 | 0.1715 | 0.4723 | 0.2800 | 2.4578 |
| LoRA (`run3_r32_lr2e-4_all`) | **0.9067** | **0.9002** | **0.7820** | **0.7881** | **56.51** | **0.5971** | **0.7013** | **0.0133** | **1.1254** |

## Структура файлов и воспроизведение

- `lab4_lora_detox.ipynb` — основной выполненный ноутбук с EDA, бейзлайном, 5 запусками LoRA, MLflow-логированием, графиками, финальным тестом и внезадачной проверкой.
- `prepare_data.py` — скрипт генерации фиксированных сплитов `data/{train,val,test}.jsonl`.
- `data/` — сохранённые сплиты и `dataset_meta.json` с SHA-256 хешами.
- `artifacts/best_lora_adapter/` — веса лучшего адаптера (`adapter_model.safetensors`, `adapter_config.json` и конфигурация токенизатора).
- `artifacts/plots/` — графики `eda_dataset.png`, `loss_curves.png`, `val_metrics_comparison.png`, `compute_cost_comparison.png`.
- `artifacts/runs_summary.csv`, `artifacts/runs_summary.json`, `artifacts/test_predictions_comparison.csv`, `artifacts/ood_sanity_checks.csv`, `artifacts/reproducibility.json` — все таблицы и паспорт воспроизводимости.
- `requirements.txt` — зафиксированные версии библиотек.

### Запуск воспроизведения

```bash
pip install -r requirements.txt
python prepare_data.py
jupyter nbconvert --to notebook --execute --inplace lab4_lora_detox.ipynb
# Просмотр MLflow UI:
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
