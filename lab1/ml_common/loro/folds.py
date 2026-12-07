# ruff: noqa: E701, E702
"""Оценка по одной отложенной записи (LORO) на реальных записях МГТС и пометка «внутри обучения» / OOS.

Две формы оценки:
1. Готовые веса (`ModelSpec`): запись помечается in_sample (внутри обучения), если она в train_records
   модели (даже если обучение брало только первые 80 % строк — хвост той же записи не независим).
   Пустой train_records — все записи OOS (так у компаратора).
2. Настоящий LORO (`run_loro`): train_fn получает `TrainView` только с записями, кроме отложенной,
   и без отметок аналитиков (они — только оценка). Модель, вернувшая train_records с отложенной
   записью, — `LeakageError`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping

RECORDS = (1, 2, 3, 4, 5, 6)


class LeakageError(RuntimeError):
    """Отложенная запись или отметки eval попали в обучение/подбор порога."""


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str                       # unet | rcnn | service (инференс как в сервисе)
    weights: Path
    train_records: tuple[int, ...]
    note: str = ""
    family: str = ""
    loro_fold: int | None = None     # для весов фолда: какая запись отложена
    role: str = "candidate"          # candidate | comparator (компаратор не кандидат)
    in_criteria: bool = True         # False — не входит в критерии приёмки
    service_model: str = ""          # имя модели сервиса, для kind=service (ens_gen2)
    models_dir: str = ""             # DTS_MODELS_DIR для kind=service
    oos_note: str = ""               # пометка к выборке OOS (у компаратора — про фоны синтетики)

    def sample(self, record: int) -> str:
        return "in_sample" if int(record) in self.train_records else "out_of_sample"


@dataclass(frozen=True)
class TrainView:
    """То, что видит train_fn на фолде: только обучающие записи. Отметок аналитиков здесь нет."""
    fold: int
    records: Mapping[int, object]
    seed: int = 0
    extra: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self):
        if self.fold in self.records:
            raise LeakageError(f"отложенная запись {self.fold} в TrainView")


def folds(records: Iterable[int] = RECORDS) -> list[tuple[int, tuple[int, ...]]]:
    recs = tuple(sorted(int(r) for r in records))
    return [(k, tuple(r for r in recs if r != k)) for k in recs]


def run_loro(data: Mapping[int, object], train_fn: Callable[[TrainView], ModelSpec],
             eval_fn: Callable[[ModelSpec, int], dict], *, seed: int = 0,
             only: Iterable[int] | None = None) -> list[dict]:
    """Для каждой записи k: spec = train_fn(TrainView без k) → eval_fn(spec, k).

    eval_fn сам добавляет отметки аналитиков/эталон отложенной записи; train_fn их не видит.
    """
    wanted = set(only) if only is not None else None
    out = []
    for k, train in folds(data.keys()):
        if wanted is not None and k not in wanted:
            continue
        view = TrainView(fold=k, records={n: data[n] for n in train}, seed=seed)
        spec = train_fn(view)
        if k in spec.train_records or spec.loro_fold not in (None, k):
            raise LeakageError(f"фолд {k}: модель {spec.name} обучалась на отложенной записи")
        res = eval_fn(spec, k)
        out.append({"fold": k, "model": spec.name, **res})
    return out


def prebuilt_fold_train_fn(pattern: str, *, kind: str, family: str, name: str = "{family}@fold{k}",
                           weights_name: str = "unet_rcnn_v2.pt") -> Callable[[TrainView], ModelSpec]:
    """train_fn для уже обученных фолдов (cv_rcnn.py): берёт pattern.format(k=fold), проверяет manifest."""

    def fn(view: TrainView) -> ModelSpec:
        k = view.fold
        root = Path(pattern.format(k=k))
        man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        hold = man.get("holdout_record")
        train = tuple(int(r) for r in man.get("train_records") or ())
        if hold != k or k in train:
            raise LeakageError(f"{root}: holdout_record={hold}, train_records={train}, ожидался фолд {k}")
        if set(train) - set(view.records):
            raise LeakageError(f"{root}: train_records {train} вне TrainView {sorted(view.records)}")
        return ModelSpec(name=name.format(family=family, k=k), kind=kind, weights=root / weights_name,
                         train_records=train, family=family, loro_fold=k,
                         note=f"LORO-фолд {k}: с нуля, без записи {k} (manifest {root.name})")

    return fn
