"""Регионы по маске U-Net: гистерезис, разрезание watershed, фильтры размера.

Полный Mask R-CNN на CPU здесь не считается. Предложения регионов — связные
компоненты вероятности класса (нагрев и охлаждение отдельно). Слипшиеся
компоненты режутся watershed по вероятности от пиков distance transform.
Склейки разрывов по времени нет. Torch не используется.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
from scipy import ndimage as ndi

from fiber.grid import sample_widths

SEED_P = 0.6
GROW_P = 0.4
MIN_WIDTH_M = 3.0
MIN_PROFILES = 6
MIN_CELLS = 24
MAX_CONTOUR = 64
# Пост-обработка регионов (подобрана на реальных записях против дробления): закрытие маски
# по времени x расстоянию в ячейках, разрезание watershed, минимальная оценка и контраст.
CLOSE_ROWS = 1
CLOSE_COLS = 1
SPLIT = False
MIN_SCORE = 0.5
MIN_PEAK_DT_C = 0.0
_NEIGH = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


def _hysteresis(prob: np.ndarray) -> np.ndarray:
    """Слабая маска p≥GROW_P, оставлены только компоненты с зерном p≥SEED_P."""
    strong = prob >= SEED_P
    weak = prob >= GROW_P
    labels, count = ndi.label(weak, structure=np.ones((3, 3), dtype=bool))
    if count == 0:
        return np.zeros(prob.shape, dtype=bool)
    keep = np.zeros(count + 1, dtype=bool)
    keep[np.unique(labels[strong])] = True
    keep[0] = False
    return keep[labels]


def _peak_seeds(dist: np.ndarray, comp: np.ndarray) -> list[tuple[int, int]]:
    """Центры distance transform. Тонкая перемычка (низкий пик) отбрасывается."""
    if not comp.any():
        return []
    local = comp & (dist >= 2.0) & (dist + 1e-6 >= ndi.maximum_filter(dist, size=5))
    peak_labels, n_peaks = ndi.label(local)
    if n_peaks == 0:
        return []
    height = float(dist[comp].max())
    seeds: list[tuple[int, int]] = []
    for index in range(1, n_peaks + 1):
        ys, xs = np.nonzero(peak_labels == index)
        peak = float(dist[ys, xs].max())
        if n_peaks > 1 and peak < 0.55 * height:
            continue
        choice = int(np.argmax(dist[ys, xs]))
        seeds.append((int(ys[choice]), int(xs[choice])))
    return seeds


def _watershed(comp: np.ndarray, prob: np.ndarray, seeds: list[tuple[int, int]]) -> np.ndarray:
    """Meyer: затопление от пиков вниз по вероятности, только внутри маски."""
    labels = np.zeros(comp.shape, dtype=np.int32)
    if len(seeds) <= 1:
        if seeds:
            labels[comp] = 1
        return labels
    elev = np.clip(np.rint((1.0 - prob) * 255.0), 0, 255).astype(np.uint8)
    buckets: list[deque] = [deque() for _ in range(256)]
    for index, (y, x) in enumerate(seeds, start=1):
        labels[y, x] = index
        level = int(elev[y, x])
        buckets[level].append((y, x))
    height, width = comp.shape
    current = 0
    while current < 256:
        bucket = buckets[current]
        if not bucket:
            current += 1
            continue
        y, x = bucket.popleft()
        label = labels[y, x]
        for dy, dx in _NEIGH:
            yy = y + dy
            xx = x + dx
            if yy < 0 or xx < 0 or yy >= height or xx >= width:
                continue
            if labels[yy, xx] or not comp[yy, xx]:
                continue
            labels[yy, xx] = label
            level = int(elev[yy, xx])
            buckets[level].append((yy, xx))
            if level < current:
                current = level
    missing = comp & (labels == 0)
    if missing.any():
        labels[missing] = 1
    return labels


def _split(mask: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Метки 1..N. Компонент с одним пиком не гоняется через watershed."""
    base, count = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
    out = np.zeros(mask.shape, dtype=np.int32)
    if count == 0:
        return out
    next_id = 1
    for index, sl in enumerate(ndi.find_objects(base), start=1):
        if sl is None:
            continue
        comp = base[sl] == index
        # Бокс find_objects вплотную к компоненту: без рамки нулей EDT
        # считает край пятна внутренностью.
        padded = np.pad(comp, 1, constant_values=False)
        dist = ndi.distance_transform_edt(padded)[1:-1, 1:-1]
        seeds = _peak_seeds(dist, comp)
        if len(seeds) <= 1:
            out[sl][comp] = next_id
            next_id += 1
            continue
        parts = _watershed(comp, prob[sl], seeds)
        for part_id in range(1, int(parts.max()) + 1):
            selected = parts == part_id
            if not selected.any():
                continue
            out[sl][selected] = next_id
            next_id += 1
    return out


def _close(mask: np.ndarray) -> np.ndarray:
    if CLOSE_ROWS <= 1 and CLOSE_COLS <= 1:
        return mask
    return ndi.binary_closing(mask, structure=np.ones((CLOSE_ROWS, CLOSE_COLS), dtype=bool))


def _label(mask: np.ndarray, prob: np.ndarray) -> np.ndarray:
    if SPLIT:
        return _split(mask, prob)
    labels, _count = ndi.label(mask, structure=np.ones((3, 3), dtype=bool))
    return labels.astype(np.int32)


def _contour(comp: np.ndarray, x_m: np.ndarray, time_s: np.ndarray, row0: int, col0: int) -> list[list[float]]:
    eroded = ndi.binary_erosion(comp, structure=np.ones((3, 3), dtype=bool))
    boundary = comp & ~eroded
    if not boundary.any():
        boundary = comp
    rows, cols = np.nonzero(boundary)
    if rows.size == 0:
        return []
    angle = np.arctan2(rows - rows.mean(), cols - cols.mean())
    order = np.argsort(angle)
    rows, cols = rows[order], cols[order]
    if rows.size > MAX_CONTOUR:
        pick = np.unique(np.linspace(0, rows.size - 1, MAX_CONTOUR).astype(int))
        rows, cols = rows[pick], cols[pick]
    points = []
    for row, col in zip(rows, cols, strict=True):
        points.append([
            round(float(x_m[col0 + int(col)]), 3),
            round(float(time_s[row0 + int(row)]), 3),
        ])
    return points


def _one_zone(
    comp: np.ndarray,
    sl: tuple[slice, slice],
    polarity: str,
    prob: np.ndarray,
    x_m: np.ndarray,
    time_s: np.ndarray,
    dev: np.ndarray,
    z: np.ndarray,
    dx: float,
    dt: np.ndarray,
) -> dict | None:
    n_cells = int(comp.sum())
    rows = np.flatnonzero(comp.any(axis=1))
    cols = np.flatnonzero(comp.any(axis=0))
    if rows.size == 0 or cols.size == 0:
        return None
    width_m = float((int(cols[-1]) - int(cols[0]) + 1) * abs(dx))
    n_profiles = int(rows.size)
    if n_profiles < MIN_PROFILES or width_m < MIN_WIDTH_M or n_cells < MIN_CELLS:
        return None
    row0 = int(sl[0].start or 0)
    col0 = int(sl[1].start or 0)
    t_index = row0 + rows
    x_index = col0 + cols
    sign = 1.0 if polarity == "hot" else -1.0
    class_p = prob[sl][comp]
    mean_p = float(class_p.mean())
    dev_vals = dev[sl][comp]
    z_vals = z[sl][comp]
    finite_dev = dev_vals[np.isfinite(dev_vals)]
    finite_z = z_vals[np.isfinite(z_vals)]
    if finite_dev.size:
        peak_dt = float(finite_dev.max() if polarity == "hot" else finite_dev.min())
        median_dt = float(np.median(finite_dev))
    else:
        peak_dt = 0.0
        median_dt = 0.0
    peak_abs = float(np.max(np.abs(finite_z))) if finite_z.size else 0.0
    t0 = int(t_index[0])
    t1 = int(t_index[-1])
    x0 = int(x_index[0])
    x1 = int(x_index[-1])
    observed = float(dt[t_index].sum())
    if not np.isfinite(observed) or observed <= 0:
        observed = float(time_s[t1] - time_s[t0])
    if observed <= 0:
        return None
    if peak_dt == 0.0 and median_dt == 0.0:
        peak_dt = sign * 1e-3
    return {
        "polarity": polarity,
        "start_m": round(float(x_m[x0]), 3),
        "end_m": round(float(x_m[x1]), 3),
        "width_m": round(width_m, 3),
        "t_start": str(float(time_s[t0])),
        "t_end": str(float(time_s[t1])),
        "t_start_s": float(time_s[t0]),
        "t_end_s": float(time_s[t1]),
        "duration_s": round(float(time_s[t1] - time_s[t0]), 1),
        "observed_duration_s": round(observed, 1),
        "time_support_convention": "midpoint_cells_no_gap_time",
        "max_gap_s": None,
        "time_segment": 0,
        "n_profiles": n_profiles,
        "n_cells": n_cells,
        "peak_z": round(sign * peak_abs, 3),
        "median_z": round(float(np.median(finite_z)) if finite_z.size else 0.0, 3),
        "median_contrast_c": round(median_dt, 3),
        "peak_contrast_c": round(peak_dt, 3),
        "peak_dT_C": round(peak_dt, 3),
        "peak_prob": round(float(class_p.max()), 6),
        "score": round(mean_p * (1.0 - math.exp(-n_cells / 200.0)), 6),
        "contour": _contour(comp, x_m, time_s, row0, col0),
    }


def segment_regions(
    prob: np.ndarray,
    x_m: np.ndarray,
    time_s: np.ndarray,
    *,
    clean: np.ndarray,
    background: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
) -> tuple[list[dict], np.ndarray]:
    """Зоны и маска оставленных ячеек: 0 фон, 1 нагрев, 2 охлаждение."""
    prob = np.asarray(prob, dtype=np.float32)
    x = np.asarray(x_m, dtype=np.float64)
    times = np.asarray(time_s, dtype=np.float64)
    live = np.asarray(valid, dtype=bool)
    if prob.ndim != 3 or prob.shape[0] != 3 or prob.shape[1:] != live.shape:
        raise ValueError("prob must have shape [3, len(time_s), len(x_m)]")
    if live.shape != (len(times), len(x)) or clean.shape != live.shape or background.shape != live.shape or z.shape != live.shape:
        raise ValueError("region arrays and axes must agree")
    dx = float(np.median(np.diff(x))) if x.size > 1 else 1.0
    dt = sample_widths(times, max_gap=300.0)
    dev = np.asarray(clean, dtype=np.float64) - np.asarray(background, dtype=np.float64)
    hot = _close(_hysteresis(prob[1])) & live
    cold = _close(_hysteresis(prob[2])) & live & ~hot
    labeled = {"hot": _label(hot, prob[1]), "cold": _label(cold, prob[2])}
    mask = np.zeros(live.shape, dtype=np.uint8)
    class_id = {"hot": 1, "cold": 2}
    zones: list[dict] = []
    for polarity, labels in labeled.items():
        if labels.max() == 0:
            continue
        for index, sl in enumerate(ndi.find_objects(labels), start=1):
            if sl is None:
                continue
            comp = labels[sl] == index
            zone = _one_zone(comp, sl, polarity, prob[class_id[polarity]], x, times, dev, np.asarray(z), dx, dt)
            if zone is None or zone["score"] < MIN_SCORE or abs(zone["peak_dT_C"]) < MIN_PEAK_DT_C:
                continue
            mask[sl][comp] = class_id[polarity]
            zones.append(zone)
    zones.sort(key=lambda item: item["score"], reverse=True)
    return zones, mask


def extract_regions(
    prob: np.ndarray,
    x_m: np.ndarray,
    time_s: np.ndarray,
    *,
    clean: np.ndarray,
    background: np.ndarray,
    z: np.ndarray,
    valid: np.ndarray,
) -> list[dict]:
    zones, _mask = segment_regions(
        prob, x_m, time_s, clean=clean, background=background, z=z, valid=valid,
    )
    return zones
