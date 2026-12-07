# ruff: noqa: E701, E702
"""Кластерный bootstrap по записям (ресемплируются записи, не события) и парная разница F1.

Почему по записям: события одной записи зависимы (один кабель, одна погода, один фон), а записей всего 6.
Ресемпл событий даёт слишком узкие интервалы. Здесь реплика = выборка записей с возвращением,
метрики pooled по выбранным записям. Для пары моделей используются ОДНИ И ТЕ ЖЕ реплики
(только общие записи) → интервал разницы F1 учитывает, что модели оценены на одних данных.
При < 2 записях интервал не строится (None) — честнее, чем вырожденный.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

Hits = tuple[Sequence[bool], Sequence[bool]]  # (pred_hit, gold_hit) одной записи


def _pooled(per: Sequence[Hits], idx) -> tuple[float, float, float]:
    tp_p = n_p = tp_g = n_g = 0
    for i in idx:
        ph, gh = per[i]
        tp_p += int(np.sum(ph)); n_p += len(ph); tp_g += int(np.sum(gh)); n_g += len(gh)
    p = tp_p / n_p if n_p else np.nan
    r = tp_g / n_g if n_g else np.nan
    if np.isnan(p) or np.isnan(r):
        f = np.nan
    else:
        f = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return p, r, f


def _ci(vals, alpha):
    v = np.asarray(vals, float); v = v[~np.isnan(v)]
    if v.size == 0:
        return None
    return [float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))]


def replicates(n_records: int, n_boot: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n_records, (n_boot, n_records))


def cluster_ci(per_record: Mapping[int, Hits], *, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    recs = sorted(per_record)
    out = {"ci_method": "cluster_bootstrap_records", "n_records": len(recs), "n_boot": n_boot, "seed": seed}
    if len(recs) < 2:
        return {**out, "precision_ci": None, "recall_ci": None, "f1_ci": None, "note": "меньше 2 записей — интервал не строится"}
    per = [per_record[r] for r in recs]
    reps = np.array([_pooled(per, idx) for idx in replicates(len(recs), n_boot, seed)])
    return {**out, "precision_ci": _ci(reps[:, 0], alpha), "recall_ci": _ci(reps[:, 1], alpha), "f1_ci": _ci(reps[:, 2], alpha)}


def paired_f1_diff(a: Mapping[int, Hits], b: Mapping[int, Hits], *, n_boot: int = 2000, seed: int = 0,
                   alpha: float = 0.05) -> dict:
    """F1(a) − F1(b) pooled по общим записям; ДИ — на одних и тех же репликах записей."""
    common = sorted(set(a) & set(b))
    out = {"records": common, "n_boot": n_boot, "seed": seed, "ci_method": "paired_cluster_bootstrap_records"}
    if not common:
        return {**out, "diff": None, "ci": None, "p_a_better": None}
    pa = [a[r] for r in common]; pb = [b[r] for r in common]
    all_idx = range(len(common))
    diff = _pooled(pa, all_idx)[2] - _pooled(pb, all_idx)[2]
    out["diff"] = None if np.isnan(diff) else float(diff)
    if len(common) < 2:
        return {**out, "ci": None, "p_a_better": None, "note": "меньше 2 общих записей — интервал не строится"}
    d = np.array([_pooled(pa, idx)[2] - _pooled(pb, idx)[2] for idx in replicates(len(common), n_boot, seed)])
    v = d[~np.isnan(d)]
    return {**out, "ci": _ci(d, alpha), "p_a_better": float((v > 0).mean()) if v.size else None}
