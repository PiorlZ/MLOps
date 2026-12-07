# ruff: noqa: E702
"""Метки для дообучения: только из данных (pseudo_labels) + отметки операторов. Предсказания модели не используются."""
from __future__ import annotations

import numpy as np

from ml_common.unet_rcnn.features import pseudo_labels

MARK_WEIGHT = 5.0      # отметка оператора весит больше, чем псевдометка из данных
MISSED_MIN_DEV_C = 0.3  # «пропущено»: аномальный класс ставим только на ячейки с таким |dev| нужного знака


# Ось времени отметки. Сайт (flow.py, ось `record.elapsed_s`) пишет t0_s/t1_s в секундах от первого
# профиля записи; npz хранит абсолютную координату `fiber.io.Record.time_s`. Без перевода бокс
# отметки не попадал ни в одну строку и молча выпадал из обучения (задача 0.1 плана разметки).
TIME_AXIS_ELAPSED = "elapsed_s"   # секунды от первого профиля записи (так пишет UI)
TIME_AXIS_ABSOLUTE = "time_s"     # абсолютная координата fiber.io (epoch для aware, wall-clock для naive)
TIME_AXES = (TIME_AXIS_ELAPSED, TIME_AXIS_ABSOLUTE)


class MarkOutsideRecord(ValueError):
    """Бокс отметки не накрывает ни одной ячейки записи: это ошибка данных, а не тихий пропуск."""


def mark_time_axis(m: dict) -> str:
    axis = m.get("time_axis") or TIME_AXIS_ELAPSED  # все отметки сайта до 0.1 — в elapsed
    if axis not in TIME_AXES:
        raise ValueError(f"отметка {m.get('id')}: неизвестная ось времени {axis!r}")
    return axis


def mark_box(m: dict, x: np.ndarray, t: np.ndarray) -> tuple[slice, slice] | None:
    """Бокс отметки в индексах npz. `t` — абсолютная ось npz (`Record.time_s`)."""
    t = np.asarray(t, dtype=np.float64)
    if mark_time_axis(m) == TIME_AXIS_ELAPSED and t.size:
        t = t - t[0]
    x0, x1 = sorted((float(m["x0_m"]), float(m["x1_m"])))
    t0, t1 = sorted((float(m["t0_s"]), float(m["t1_s"])))
    c0, c1 = np.searchsorted(x, x0, "left"), np.searchsorted(x, x1, "right")
    r0, r1 = np.searchsorted(t, t0, "left"), np.searchsorted(t, t1, "right")
    if c1 <= c0 or r1 <= r0:
        return None
    return slice(int(r0), int(r1)), slice(int(c0), int(c1))


def missed_polarity(m: dict, dev_box: np.ndarray) -> int:
    p = str(m.get("polarity") or "").lower()
    if p in ("hot", "heating", "нагрев", "1"):
        return 1
    if p in ("cold", "cooling", "охлаждение", "2"):
        return 2
    med = float(np.nanmedian(dev_box)) if dev_box.size else 0.0
    return 1 if med >= 0 else 2


def apply_marks(L, W, dev, av, marks, x, t, weight=MARK_WEIGHT, holdout_zero=True, strict=True):
    """Накладывает отметки на (L, W) на месте. Отметки holdout получают вес 0 (не учим на них).

    strict: бокс, не попавший ни в одну ячейку, — MarkOutsideRecord (раньше отметка молча терялась).
    """
    used = 0
    for m in marks:
        box = mark_box(m, x, t)
        if box is None:
            if strict:
                raise MarkOutsideRecord(f"отметка {m.get('id')} ({m.get('time_axis') or TIME_AXIS_ELAPSED} "
                                        f"t={m.get('t0_s')}..{m.get('t1_s')}, x={m.get('x0_m')}..{m.get('x1_m')}) "
                                        "не попала ни в одну ячейку записи")
            continue
        if m.get("split") == "holdout":
            if holdout_zero:
                W[box] = 0.0
            continue
        ok = av[box]
        if m["kind"] == "false_zone":
            L[box] = np.where(ok, 0, L[box]); W[box] = np.where(ok, weight, 0.0)
        else:  # missed / real: аномалия подтверждена экспертом
            d = dev[box]; c = missed_polarity(m, d[ok])
            hit = ok & ((d >= MISSED_MIN_DEV_C) if c == 1 else (d <= -MISSED_MIN_DEV_C))
            L[box] = np.where(hit, c, L[box]); W[box] = np.where(hit, weight, 0.0)
        used += 1
    return used


def record_labels(d, marks=(), holdout_zero=True, strict=True):
    """d: npz кэша. Возвращает (L, W, n_marks)."""
    L, W = pseudo_labels(d["clean"], d["z"], d["bg"], d["av"])
    av = np.asarray(d["av"], bool) & np.isfinite(d["clean"]) & np.isfinite(d["bg"])
    dev = np.where(av, d["clean"] - d["bg"], 0.0)
    n = apply_marks(L, W, dev, av, list(marks), np.asarray(d["x"]), np.asarray(d["t"]), holdout_zero=holdout_zero, strict=strict)
    return L, W, n
