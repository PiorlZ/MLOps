"""Оценка unet_rcnn на кэше реальных записей против fiber и, если есть, других моделей.

Запуск из корня worktree:

  OMP_NUM_THREADS=4 PYTHONPATH=. python -m ml_common.unet_rcnn.eval_real \\
      --weights /path/to/dir --tag trained

`--weights` — каталог с unet_rcnn.pt и manifest.json, либо сам файл .pt.
Смоук: --weights /workspace/unet/smoke --tag smoke
Выход: <out>/<tag>/metrics.json, metrics.md, overlay_<n>.png

Все модели вызываются через ml_common.service.detect.detect_field.
Если запись не проходит over_budget, поле режется по профилям времени,
зоны соседних окон одной полярности склеиваются.
ens_gen2: DTS_MODELS_DIR=/workspace/plan_work/pipeline/weights.
fiber_nn: DTS_MODELS_DIR=/workspace/plan_work/fiber_nn/release.
Флаг --skip-slow не запускает ens_gen2. Если оценка всех шести записей
дольше 10 минут, ens_gen2 считается только на 4, 2 и 3.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE = Path("/workspace/unet/cache")
OUT_ROOT = Path("/workspace/unet/eval")
RECORDS = (1, 2, 3, 4, 5, 6)
Z_BOX = 3.5
EVENT_IOU = 0.1
FIBER_NN_DIR = Path("/workspace/plan_work/fiber_nn/release")
ENS_DIR = Path("/workspace/plan_work/pipeline/weights")
ENS_BUDGET_S = 600.0
ENS_REF_RECORD = 4
ENS_REF_SECONDS = 60.0
ENS_PREFERRED = (4, 2, 3)


def resolve_weights(path: Path) -> Path:
    if path.is_file():
        return path
    for candidate in (path / "unet_rcnn.pt", path / "unet_rcnn" / "unet_rcnn.pt"):
        if candidate.is_file():
            return candidate
    raise SystemExit(f"нет unet_rcnn.pt в {path}")


def _finite_zone(zone: dict) -> dict | None:
    try:
        start = float(zone.get("start_m", zone.get("x_from_m")))
        end = float(zone.get("end_m", zone.get("x_to_m")))
        t0 = float(zone.get("t_start_s"))
        t1 = float(zone.get("t_end_s"))
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(value) for value in (start, end, t0, t1)):
        return None
    if end < start:
        start, end = end, start
    if t1 < t0:
        t0, t1 = t1, t0
    polarity = str(zone.get("polarity") or "").lower()
    if polarity not in {"hot", "cold"}:
        label = str(zone.get("class") or zone.get("shape_hypothesis") or "").lower()
        polarity = "cold" if ("cool" in label or "cold" in label) else "hot"
    item = {"start_m": start, "end_m": end, "t_start_s": t0, "t_end_s": t1, "polarity": polarity}
    contour = zone.get("contour")
    if isinstance(contour, list) and len(contour) >= 3:
        item["contour"] = contour
    try:
        item["n_cells"] = int(zone.get("n_cells") or 0)
    except (TypeError, ValueError):
        item["n_cells"] = 0
    try:
        item["score"] = float(zone.get("score") or 0.0)
    except (TypeError, ValueError):
        item["score"] = 0.0
    if "_window" in zone:
        item["_window"] = int(zone["_window"])
    return item


def _box_area(zone: dict, dx: float, dt: float) -> float:
    width = max(float(zone["end_m"] - zone["start_m"]), dx)
    height = max(float(zone["t_end_s"] - zone["t_start_s"]), dt)
    return width * height


def box_iou(left: dict, right: dict, dx: float, dt: float) -> float:
    width = max(0.0, min(left["end_m"], right["end_m"]) - max(left["start_m"], right["start_m"]))
    height = max(0.0, min(left["t_end_s"], right["t_end_s"]) - max(left["t_start_s"], right["t_start_s"]))
    inter = width * height
    union = _box_area(left, dx, dt) + _box_area(right, dx, dt) - inter
    if union <= 0:
        return 0.0
    return inter / union


def hit_rate(source: list[dict], target: list[dict], dx: float, dt: float, *, same_polarity: bool) -> float | None:
    if not source:
        return None
    hits = 0
    for zone in source:
        others = target
        if same_polarity:
            others = [item for item in target if item["polarity"] == zone["polarity"]]
        if any(box_iou(zone, item, dx, dt) >= EVENT_IOU for item in others):
            hits += 1
    return hits / len(source)


def _paint_zone(mask: np.ndarray, zone: dict, x_m: np.ndarray, time_s: np.ndarray, *, contours: bool) -> None:
    cols = np.flatnonzero((x_m >= zone["start_m"] - 1e-6) & (x_m <= zone["end_m"] + 1e-6))
    rows = np.flatnonzero((time_s >= zone["t_start_s"] - 1e-6) & (time_s <= zone["t_end_s"] + 1e-6))
    if rows.size == 0 or cols.size == 0:
        return
    contour = zone.get("contour") if contours else None
    if not isinstance(contour, list) or len(contour) < 3:
        mask[np.ix_(rows, cols)] = True
        return
    try:
        xs = np.asarray([float(point[0]) for point in contour], dtype=np.float64)
        ts = np.asarray([float(point[1]) for point in contour], dtype=np.float64)
    except (TypeError, ValueError, IndexError):
        mask[np.ix_(rows, cols)] = True
        return
    local_x = np.interp(xs, x_m[cols], np.arange(cols.size, dtype=np.float64))
    local_y = np.interp(ts, time_s[rows], np.arange(rows.size, dtype=np.float64))
    from PIL import Image, ImageDraw

    image = Image.new("1", (int(cols.size), int(rows.size)), 0)
    ImageDraw.Draw(image).polygon(list(zip(local_x.tolist(), local_y.tolist())), fill=1)
    mask[np.ix_(rows, cols)] |= np.asarray(image, dtype=bool)


def raster_boxes(
    zones: list[dict],
    x_m: np.ndarray,
    time_s: np.ndarray,
    polarity: str,
    z=None,
    *,
    contours: bool = False,
) -> np.ndarray:
    mask = np.zeros((len(time_s), len(x_m)), dtype=bool)
    for zone in zones:
        if zone["polarity"] != polarity:
            continue
        _paint_zone(mask, zone, x_m, time_s, contours=contours)
    if z is not None:
        score = np.asarray(z)
        if polarity == "hot":
            mask &= np.isfinite(score) & (score >= Z_BOX)
        else:
            mask &= np.isfinite(score) & (score <= -Z_BOX)
    return mask


def pixel_iou(left: np.ndarray, right: np.ndarray) -> float:
    union = np.logical_or(left, right).sum()
    if int(union) == 0:
        return 1.0
    return float(np.logical_and(left, right).sum() / union)


def _counts(zones: list[dict], hot: np.ndarray, cold: np.ndarray, n_valid: int, seconds: float, windows: int) -> dict:
    return {
        "n_zones": len(zones),
        "n_hot": sum(zone["polarity"] == "hot" for zone in zones),
        "n_cold": sum(zone["polarity"] == "cold" for zone in zones),
        "area_hot": None if n_valid <= 0 else float(hot.sum() / n_valid),
        "area_cold": None if n_valid <= 0 else float(cold.sum() / n_valid),
        "infer_s": round(float(seconds), 3),
        "n_windows": int(windows),
    }


def _pair(unet_zones, other_zones, unet_hot, unet_cold, other_hot, other_cold, dx, dt) -> dict:
    return {
        "pixel_iou_hot": pixel_iou(unet_hot, other_hot),
        "pixel_iou_cold": pixel_iou(unet_cold, other_cold),
        "unet_hit_other": hit_rate(unet_zones, other_zones, dx, dt, same_polarity=False),
        "other_hit_unet": hit_rate(other_zones, unet_zones, dx, dt, same_polarity=False),
        "unet_hit_other_same_polarity": hit_rate(unet_zones, other_zones, dx, dt, same_polarity=True),
        "other_hit_unet_same_polarity": hit_rate(other_zones, unet_zones, dx, dt, same_polarity=True),
    }


def _steps(x_m: np.ndarray, time_s: np.ndarray) -> tuple[float, float]:
    dx = float(np.median(np.diff(x_m))) if len(x_m) > 1 else 1.0
    dt = float(np.median(np.diff(time_s))) if len(time_s) > 1 else 1.0
    return max(dx, 1e-6), max(dt, 1e-6)


# Конволюционное рецептивное поле по оси времени, в строках (T-HARN-WIN): опора |grad|>0 при GroupNorm→Identity,
# scripts/analysis/t_harn_win_rf.py, проверяется tests/test_harn_win_rf.py. unet — карта сегментации U-Net 463c (188);
# rcnn — objectness RPN unet_rcnn_v2 (204, больше сегментации 188). Предобработка по времени строк не добавляет.
# GroupNorm связывает всё окно (статистики по H×W), это перекрытием не убирается.
RF_ROWS: dict[str, int] = {"unet": 188, "rcnn": 204}


@dataclass(frozen=True)
class Window:
    """Окно инференса [start, end) и ядро [core_start, core_end), индексы строк записи."""

    start: int
    end: int
    core_start: int
    core_end: int


def overlap_windows(n_rows: int, max_rows: int, overlap_rows: int) -> list[Window]:
    """Окна высоты max_rows. Ядра — разбиение 0..n_rows.

    n_rows <= max_rows → одно окно (0, n, 0, n). Иначе нужно 0 <= overlap_rows < max_rows,
    шаг = max_rows − overlap_rows, последнее окно прижато к концу (start = n_rows − max_rows),
    повторные старты отбрасываются. Граница ядер окон i и i+1 — (start_{i+1} + end_i) // 2.
    Хвост короче двух строк не выделяется: при max_rows >= 2 каждое окно не короче двух строк.
    """
    n_rows = int(n_rows)
    max_rows = int(max_rows)
    overlap_rows = int(overlap_rows)
    if n_rows <= max_rows:
        return [Window(0, n_rows, 0, n_rows)]
    if overlap_rows < 0 or overlap_rows >= max_rows:
        raise ValueError(
            f"need 0 <= overlap_rows < max_rows, got overlap_rows={overlap_rows}, max_rows={max_rows}"
        )
    step = max_rows - overlap_rows
    last = n_rows - max_rows
    starts = list(range(0, last + 1, step))
    if not starts or starts[-1] != last:
        starts.append(last)
    unique: list[int] = []
    for start in starts:
        if not unique or unique[-1] != start:
            unique.append(start)
    spans = [(start, start + max_rows) for start in unique]
    bounds: list[int] = []
    for index in range(len(spans) - 1):
        next_start, _next_end = spans[index + 1]
        _start, end = spans[index]
        bounds.append((next_start + end) // 2)
    windows: list[Window] = []
    count = len(spans)
    for index, (start, end) in enumerate(spans):
        core_start = 0 if index == 0 else bounds[index - 1]
        core_end = n_rows if index == count - 1 else bounds[index]
        windows.append(Window(start, end, core_start, core_end))
    return windows


def crop_to_core(zone: dict, time_s: np.ndarray, w: Window) -> dict | None:
    """Обрезать t_start_s/t_end_s по [time_s[core_start], time_s[core_end − 1]].

    Зона без пересечения с ядром → None. Остальные поля, включая _window, сохраняются.
    """
    if w.core_end <= w.core_start:
        return None
    t0 = float(time_s[w.core_start])
    t1 = float(time_s[w.core_end - 1])
    if t1 < t0:
        t0, t1 = t1, t0
    try:
        z0 = float(zone["t_start_s"])
        z1 = float(zone["t_end_s"])
    except (KeyError, TypeError, ValueError):
        return None
    if z1 < z0:
        z0, z1 = z1, z0
    lo = max(z0, t0)
    hi = min(z1, t1)
    if hi < lo:
        return None
    cropped = dict(zone)
    cropped["t_start_s"] = lo
    cropped["t_end_s"] = hi
    return cropped


def junction_tolerances(
    time_s: np.ndarray, windows: list[Window], dt: float
) -> dict[tuple[int, int], float]:
    """Допуск склейки соседних окон: max(фактический шаг на границе ядер, dt).

    Не «шаг + dt»: тогда одна пустая строка на стыке (зазор 2·dt) склеивала бы два события.
    На равномерном стыке это прежний dt, на скачке времени — сам скачок.
    """
    out: dict[tuple[int, int], float] = {}
    for index in range(len(windows) - 1):
        left = windows[index]
        right = windows[index + 1]
        step = float(time_s[right.core_start] - time_s[left.core_end - 1])
        out[(index, index + 1)] = max(step, float(dt))
    return out


def _intervals_touch(a0: float, a1: float, b0: float, b1: float, tol: float) -> bool:
    return min(a1, b1) + tol >= max(a0, b0) - 1e-9


def merge_zones(
    zones: list[dict],
    dx: float,
    dt: float,
    junction_tol: dict[tuple[int, int], float] | None = None,
) -> list[dict]:
    """Склеить зоны разных окон одной полярности, если зазор не больше допуска.

    Без junction_tol допуск по t равен dt. Если словарь задан, у соседних окон
    (|i−j| = 1) допуск — junction_tol[(min, max)], у несоседних — по-прежнему dt.
    """
    count = len(zones)
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    for i in range(count):
        left = zones[i]
        for j in range(i + 1, count):
            right = zones[j]
            if left["polarity"] != right["polarity"]:
                continue
            if int(left.get("_window", 0)) == int(right.get("_window", 0)):
                continue
            if not _intervals_touch(left["start_m"], left["end_m"], right["start_m"], right["end_m"], dx):
                continue
            tol_t = dt
            if junction_tol is not None:
                wi = int(left.get("_window", 0))
                wj = int(right.get("_window", 0))
                if abs(wi - wj) == 1:
                    pair = (wi, wj) if wi < wj else (wj, wi)
                    tol_t = junction_tol[pair]
            if not _intervals_touch(left["t_start_s"], left["t_end_s"], right["t_start_s"], right["t_end_s"], tol_t):
                continue
            union(i, j)
    groups: dict[int, list[dict]] = {}
    for index, zone in enumerate(zones):
        groups.setdefault(find(index), []).append(zone)
    merged: list[dict] = []
    for items in groups.values():
        if len(items) == 1:
            one = dict(items[0])
            one.pop("_window", None)
            merged.append(one)
            continue
        start = min(item["start_m"] for item in items)
        end = max(item["end_m"] for item in items)
        t0 = min(item["t_start_s"] for item in items)
        t1 = max(item["t_end_s"] for item in items)
        merged.append(
            {
                "polarity": items[0]["polarity"],
                "start_m": start,
                "end_m": end,
                "t_start_s": t0,
                "t_end_s": t1,
                "n_cells": int(sum(item.get("n_cells") or 0 for item in items)),
                "score": float(max(item.get("score") or 0.0 for item in items)),
                "merged_windows": sorted({int(item.get("_window", 0)) for item in items}),
            }
        )
    return merged


def _max_fitting_rows(raw: np.ndarray, x_m: np.ndarray, time_s: np.ndarray) -> int | None:
    from ml_common.service.detect import over_budget

    rows = int(raw.shape[0])
    if not over_budget(raw[:2], x_m, time_s[:2]):
        best = 2
    else:
        return None
    lo, hi = 2, rows
    while lo <= hi:
        mid = (lo + hi) // 2
        if over_budget(raw[:mid], x_m, time_s[:mid]):
            hi = mid - 1
        else:
            best = mid
            lo = mid + 1
    return best


def time_windows(raw: np.ndarray, x_m: np.ndarray, time_s: np.ndarray) -> list[tuple[int, int]]:
    """Окна по профилям. Хвост короче двух строк перекрывает предыдущее окно."""
    from ml_common.service.detect import over_budget

    rows = int(raw.shape[0])
    if rows <= 2 or not over_budget(raw, x_m, time_s):
        return [(0, rows)]
    width = _max_fitting_rows(raw, x_m, time_s)
    if width is None or width >= rows:
        return [(0, rows)]
    spans: list[tuple[int, int]] = []
    start = 0
    while start < rows:
        if rows - start < 2:
            start = rows - 2
        end = min(rows, start + width)
        if end - start < 2:
            end = rows
            start = rows - 2
        span = (start, end)
        if not spans or spans[-1] != span:
            spans.append(span)
        if end >= rows:
            break
        start = end
    return spans


def plan_windows(
    raw: np.ndarray,
    x_m: np.ndarray,
    time_s: np.ndarray,
    overlap_rows: int,
    max_rows: int | None = None,
) -> list[Window]:
    """План окон. overlap_rows <= 0 — прежние time_windows, ядро совпадает с окном.

    При overlap_rows > 0 высота — max_rows или бюджет _max_fitting_rows, перекрытие
    min(overlap_rows, max_rows // 2). Запись короче окна — одно окно на всё поле.
    """
    n_rows = int(np.shape(raw)[0])
    overlap_rows = int(overlap_rows)
    if overlap_rows <= 0:
        spans = time_windows(raw, x_m, time_s)
        return [Window(int(start), int(end), int(start), int(end)) for start, end in spans]
    fitted = _max_fitting_rows(raw, x_m, time_s) if max_rows is None else int(max_rows)
    if fitted is None or int(fitted) >= n_rows:
        return [Window(0, n_rows, 0, n_rows)]
    height = int(fitted)
    overlap = min(overlap_rows, height // 2)
    return overlap_windows(n_rows, height, overlap)


def detect_windowed(
    raw: np.ndarray,
    x_m: np.ndarray,
    time_s: np.ndarray,
    model: str,
    overlap_rows: int = 0,
):
    """detect_field по окнам. Время — сумма вызовов. Склейка с допуском стыка.

    overlap_rows > 0: ядра overlap_windows, зоны обрезаются до ядра.
    overlap_rows == 0: окна time_windows, ядро = окно (времена зон не режутся).
    Возврат прежний: zones, spent, n_windows, model_key.
    """
    from fastapi import HTTPException

    from ml_common.service.detect import detect_field

    overlap_rows = int(overlap_rows)
    windows = plan_windows(raw, x_m, time_s, overlap_rows)
    collected: list[dict] = []
    spent = 0.0
    model_key = None
    for index, window in enumerate(windows):
        win_raw = np.asarray(raw[window.start:window.end]).tolist()
        win_x = np.asarray(x_m).tolist()
        win_t = np.asarray(time_s[window.start:window.end]).tolist()
        started = time.perf_counter()
        try:
            result = detect_field(win_raw, win_x, win_t, model)
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
            raise RuntimeError(f"HTTP {exc.status_code}: {detail}") from None
        spent += time.perf_counter() - started
        model_key = result.get("model_key")
        for zone in result.get("zones") or []:
            if not isinstance(zone, dict):
                continue
            copied = dict(zone)
            copied["_window"] = index
            if overlap_rows > 0:
                cropped = crop_to_core(copied, time_s, window)
                if cropped is None:
                    continue
                copied = cropped
            collected.append(copied)
    normalized = [item for zone in collected if (item := _finite_zone(zone)) is not None]
    dx, dt = _steps(x_m, time_s)
    if len(windows) > 1:
        zones = merge_zones(
            normalized, dx, dt, junction_tol=junction_tolerances(time_s, windows, dt)
        )
    else:
        zones = []
        for zone in normalized:
            zone.pop("_window", None)
            zones.append(zone)
    return zones, spent, len(windows), model_key


@contextmanager
def _model_env(updates: dict[str, str]):
    from ml_common.service.fiber_nn import reset_cache as reset_nn
    from ml_common.service.unet_rcnn import reset_cache as reset_unet
    from ml_common.service.weights import reset_weights_cache

    saved = {key: os.environ.get(key) for key in updates}
    try:
        for key, value in updates.items():
            os.environ[key] = value
        reset_nn()
        reset_unet()
        reset_weights_cache()
        yield
    finally:
        for key, previous in saved.items():
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous
        reset_nn()
        reset_unet()
        reset_weights_cache()


def _save_overlay(path: Path, dev: np.ndarray, x_m, time_s, unet_zones, fiber_zones) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    show = np.asarray(dev, dtype=np.float64)
    finite = show[np.isfinite(show)]
    if finite.size:
        show = show - float(np.median(finite))
    step_t = max(1, show.shape[0] // 480)
    step_x = max(1, show.shape[1] // 1400)
    view = show[::step_t, ::step_x]
    finite = view[np.isfinite(view)]
    limit = float(np.percentile(np.abs(finite), 98)) if finite.size else 1.0
    limit = max(limit, 1e-3)
    figure, axis = plt.subplots(figsize=(12, 4.2))
    axis.imshow(
        np.nan_to_num(view, nan=0.0),
        cmap="bwr", vmin=-limit, vmax=limit, origin="lower", aspect="auto",
        extent=[float(x_m[0]), float(x_m[-1]), float(time_s[0]), float(time_s[-1])],
    )
    for zone in fiber_zones:
        xs = [zone["start_m"], zone["end_m"], zone["end_m"], zone["start_m"], zone["start_m"]]
        ts = [zone["t_start_s"], zone["t_start_s"], zone["t_end_s"], zone["t_end_s"], zone["t_start_s"]]
        axis.plot(xs, ts, color="#1b7f3a", linestyle="--", linewidth=0.8)
    for zone in unet_zones:
        contour = zone.get("contour") or []
        if len(contour) >= 2:
            xs = [point[0] for point in contour] + [contour[0][0]]
            ts = [point[1] for point in contour] + [contour[0][1]]
        else:
            xs = [zone["start_m"], zone["end_m"], zone["end_m"], zone["start_m"], zone["start_m"]]
            ts = [zone["t_start_s"], zone["t_start_s"], zone["t_end_s"], zone["t_end_s"], zone["t_start_s"]]
        color = "#8B0000" if zone["polarity"] == "hot" else "#1f4b99"
        axis.plot(xs, ts, color=color, linewidth=1.0)
    axis.set_xlabel("м")
    axis.set_ylabel("с")
    axis.set_title(path.stem.replace("overlay_", "запись "))
    figure.tight_layout()
    figure.savefig(path, dpi=100)
    plt.close(figure)


def _run_named(fn):
    started = time.perf_counter()
    try:
        value = fn()
    except Exception as exc:
        return None, round(time.perf_counter() - started, 3), f"{type(exc).__name__}: {exc}"[:300]
    return value, round(time.perf_counter() - started, 3), None


def _record_shapes(cache: Path) -> dict[int, tuple[int, int]]:
    shapes = {}
    for number in RECORDS:
        path = cache / f"{number}.npz"
        if not path.is_file():
            continue
        data = np.load(path, mmap_mode="r")
        shape = tuple(int(item) for item in data["raw"].shape[:2])
        data.close()
        shapes[number] = shape
    return shapes


def ens_record_plan(shapes: dict[int, tuple[int, int]], *, skip_slow: bool, available: bool) -> tuple[list[int], str | None]:
    """Какие записи отдать ens_gen2. Оценка: 60 с на число ячеек записи 4."""
    if not available:
        return [], None
    if skip_slow:
        return [], "флаг --skip-slow; веса ens_gen2 на месте, модель не запускалась"
    ref_shape = shapes.get(ENS_REF_RECORD)
    ref_cells = int(ref_shape[0] * ref_shape[1]) if ref_shape else 708 * 1691
    ref_cells = max(ref_cells, 1)

    def estimate(number: int) -> float:
        shape = shapes.get(number)
        if shape is None:
            return 0.0
        return (shape[0] * shape[1]) / ref_cells * ENS_REF_SECONDS

    present = [number for number in RECORDS if number in shapes]
    total = sum(estimate(number) for number in present)
    if total <= ENS_BUDGET_S:
        return present, None
    chosen = [number for number in ENS_PREFERRED if number in shapes]
    chosen_s = sum(estimate(number) for number in chosen)
    reason = (
        f"оценка всех записей {total:.0f} с больше {ENS_BUDGET_S:.0f} с "
        f"(~{ENS_REF_SECONDS:.0f} с на {ref_cells} ячеек записи {ENS_REF_RECORD}); "
        f"запущены только {chosen}, оценка {chosen_s:.0f} с"
    )
    return chosen, reason


def _fmt(value, digits=3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown(report: dict) -> str:
    lines = [
        f"# unet_rcnn, тег {report['tag']}",
        "",
        f"Веса: `{report['weights']}`, sha256 `{report['weights_sha256']}`.",
        "Вызов — detect_field. Время — сумма окон, без чтения CSV и без склейки зон.",
        "Длинная запись режется по профилям времени; зоны одной полярности склеиваются, если зазор не больше шага сетки.",
        "Доля площади — ячейки маски к числу валидных ячеек всего поля.",
        "Маска unet_rcnn — заливка контура, а после склейки окон прямоугольник бокса: detect_field не отдаёт region_mask.",
        "Для fiber маска: бокс зоны и пиксели |Z| ≥ 3,5 кэша той же полярности.",
        "Для fiber_nn, ens_gen2 и larpathon маска — бокс зоны. Событие совпало, если IoU боксов ≥ 0,1.",
        "",
        "| Запись | Модель | Зон | Нагрев | Охлаждение | Доля нагрева | Доля охлаждения | Окон | Время, с |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record, body in report["records"].items():
        for name, stats in body.get("models", {}).items():
            lines.append(
                "| {rec} | {name} | {n} | {hot} | {cold} | {ah} | {ac} | {win} | {sec} |".format(
                    rec=record, name=name, n=stats["n_zones"], hot=stats["n_hot"], cold=stats["n_cold"],
                    ah=_fmt(stats["area_hot"]), ac=_fmt(stats["area_cold"]),
                    win=stats.get("n_windows", "—"), sec=_fmt(stats["infer_s"]),
                )
            )
    lines += [
        "",
        "| Запись | С чем | IoU нагрев | IoU охлаждение | Доля зон unet | Доля зон другой | Доля unet, та же полярность | Доля другой, та же полярность |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record, body in report["records"].items():
        for name, pair in body.get("compare", {}).items():
            lines.append(
                "| {rec} | {name} | {ih} | {ic} | {uh} | {oh} | {us} | {os_} |".format(
                    rec=record, name=name,
                    ih=_fmt(pair["pixel_iou_hot"]), ic=_fmt(pair["pixel_iou_cold"]),
                    uh=_fmt(pair["unet_hit_other"]), oh=_fmt(pair["other_hit_unet"]),
                    us=_fmt(pair["unet_hit_other_same_polarity"]),
                    os_=_fmt(pair["other_hit_unet_same_polarity"]),
                )
            )
    if report["skipped"]:
        lines += ["", "## Пропущено", ""]
        for name, reason in report["skipped"].items():
            lines.append(f"- {name}: {reason}")
    lines.append("")
    return "\n".join(lines)


def _masks(name: str, zones: list[dict], x_m, time_s, cache_z) -> tuple[np.ndarray, np.ndarray]:
    if name == "unet_rcnn":
        return (
            raster_boxes(zones, x_m, time_s, "hot", contours=True),
            raster_boxes(zones, x_m, time_s, "cold", contours=True),
        )
    if name == "fiber":
        return (
            raster_boxes(zones, x_m, time_s, "hot", cache_z),
            raster_boxes(zones, x_m, time_s, "cold", cache_z),
        )
    return (
        raster_boxes(zones, x_m, time_s, "hot"),
        raster_boxes(zones, x_m, time_s, "cold"),
    )


def _probe_named(env: dict[str, str], probe):
    with _model_env(env):
        return probe()


def evaluate(weights: Path, cache: Path, out_dir: Path, *, skip_slow: bool) -> dict:
    from fiber.quality import quality_mask
    from ml_common.service.fiber_nn import probe_fiber_nn
    from ml_common.service.weights import probe_ens_gen2
    from ml_common.unet_rcnn.infer import load_network

    loaded = load_network(weights)
    unet_env = {"DTS_UNET_RCNN_DIR": str(weights.parent)}
    nn_env = {"DTS_MODELS_DIR": str(FIBER_NN_DIR)}
    ens_env = {"DTS_MODELS_DIR": str(ENS_DIR)}
    nn_status = _probe_named(nn_env, probe_fiber_nn)
    ens_status = _probe_named(ens_env, probe_ens_gen2)
    shapes = _record_shapes(cache)
    ens_ids, ens_reason = ens_record_plan(shapes, skip_slow=skip_slow, available=bool(ens_status.available))
    skipped: dict[str, str] = {}
    if not nn_status.available:
        skipped["fiber_nn"] = f"веса недоступны ({nn_status.reason}) в {FIBER_NN_DIR}"
    if not ens_status.available:
        skipped["ens_gen2"] = f"веса недоступны ({ens_status.reason}) в {ENS_DIR}"
    elif ens_reason:
        skipped["ens_gen2"] = ens_reason
    report = {
        "tag": out_dir.name,
        "weights": str(weights),
        "weights_sha256": loaded.sha256,
        "model_key": loaded.model_key,
        "invocation": "detect_field",
        "skip_slow": bool(skip_slow),
        "ens_gen2_records": ens_ids,
        "fiber_nn_dir": str(FIBER_NN_DIR),
        "ens_dir": str(ENS_DIR),
        "records": {},
        "skipped": skipped,
        "mask_note": {
            "unet_rcnn": "заливка контура; после склейки окон — бокс. region_mask detect_field не отдаёт",
            "fiber": "бокс зоны и |Z|≥3.5 кэша той же полярности",
            "fiber_nn": "бокс зоны",
            "ens_gen2": "бокс зоны",
            "larpathon": "бокс зоны",
            "windows": "over_budget режет поле по времени; склейка зон одной полярности при зазоре ≤ шага сетки",
        },
    }
    for number in RECORDS:
        path = cache / f"{number}.npz"
        if not path.is_file():
            report["records"][str(number)] = {"error": "нет файла кэша"}
            continue
        raw, x_m, time_s, cache_z, dev = _load_record(path)
        n_valid = int(quality_mask(raw)["valid"].sum())
        dx, dt = _steps(x_m, time_s)
        record: dict = {
            "shape": [int(raw.shape[0]), int(raw.shape[1])],
            "n_valid": n_valid,
            "models": {},
            "compare": {},
            "skipped_models": {},
        }
        if ens_status.available and number not in ens_ids:
            record["skipped_models"]["ens_gen2"] = skipped.get("ens_gen2", "пропуск")
        calls = [("unet_rcnn", unet_env), ("fiber", {}), ("larpathon", {})]
        if nn_status.available:
            calls.append(("fiber_nn", nn_env))
        _run_calls(record, number, calls, raw, x_m, time_s, cache_z, dx, dt)
        if "unet_rcnn" in record["models"] and "fiber" in record["models"]:
            _save_overlay(
                out_dir / f"overlay_{number}.png", dev, x_m, time_s,
                record.get("_unet_zones") or [], record.get("_fiber_zones") or [],
            )
        record.pop("_fiber_zones", None)
        report["records"][str(number)] = record
        del raw, cache_z, dev
    ens_clock = _run_ens(
        report, cache, ens_ids, ens_env, ens_status.available and not skip_slow
    )
    for record in report["records"].values():
        if isinstance(record, dict):
            record.pop("_unet_zones", None)
            record.pop("_fiber_zones", None)
    report["ens_clock_s"] = round(ens_clock, 3)
    return report


def _load_record(path: Path):
    data = np.load(path)
    raw = np.asarray(data["raw"], dtype=np.float32)
    x_m = np.asarray(data["x"], dtype=np.float64)
    time_s = np.asarray(data["t"], dtype=np.float64)
    cache_z = np.asarray(data["z"])
    dev = np.asarray(data["clean"], dtype=np.float64) - np.asarray(data["bg"], dtype=np.float64)
    data.close()
    return raw, x_m, time_s, cache_z, dev


def _run_calls(record, number, calls, raw, x_m, time_s, cache_z, dx, dt, unet_pack=None) -> None:
    if unet_pack is None:
        unet_zones = None
        unet_hot = unet_cold = None
    else:
        unet_zones, unet_hot, unet_cold = unet_pack
    for name, env in calls:
        with _model_env(env):
            outcome, _spent, error = _run_named(
                lambda raw=raw, x_m=x_m, time_s=time_s, name=name: detect_windowed(raw, x_m, time_s, name)
            )
        if error or outcome is None:
            record.setdefault("errors", {})[name] = error
            print(f"record {number} {name} failed {error}", flush=True)
            continue
        zones, seconds, windows, model_key = outcome
        hot, cold = _masks(name, zones, x_m, time_s, cache_z)
        stats = _counts(zones, hot, cold, record["n_valid"], seconds, windows)
        if model_key:
            stats["model_key"] = model_key
        record["models"][name] = stats
        if name == "unet_rcnn":
            unet_zones, unet_hot, unet_cold = zones, hot, cold
            record["_unet_zones"] = zones
        elif unet_zones is not None and unet_hot is not None and unet_cold is not None:
            record["compare"][name] = _pair(unet_zones, zones, unet_hot, unet_cold, hot, cold, dx, dt)
        if name == "fiber":
            record["_fiber_zones"] = zones
        print(
            f"record {number} {name} zones {stats['n_zones']} windows {windows} s {stats['infer_s']}",
            flush=True,
        )


def _run_ens(report: dict, cache: Path, ens_ids: list[int], ens_env: dict, enabled: bool) -> float:
    """ens_gen2 отдельно, в порядке ens_ids (при лимите это 4, затем 2, затем 3)."""
    if not enabled:
        return 0.0
    clock = 0.0
    for number in ens_ids:
        record = report["records"].get(str(number))
        if record is None or "error" in record and "models" not in record:
            continue
        if clock >= ENS_BUDGET_S:
            record.setdefault("skipped_models", {})["ens_gen2"] = (
                f"стенные часы ens_gen2 уже {clock:.0f} с, лимит {ENS_BUDGET_S:.0f} с"
            )
            print(f"record {number} ens_gen2 skipped clock {clock:.0f}", flush=True)
            continue
        path = cache / f"{number}.npz"
        raw, x_m, time_s, cache_z, _dev = _load_record(path)
        dx, dt = _steps(x_m, time_s)
        stored = record.get("_unet_zones")
        pack = None
        if stored is not None:
            pack = (stored, *_masks("unet_rcnn", stored, x_m, time_s, cache_z))
        _run_calls(
            record, number, [("ens_gen2", ens_env)], raw, x_m, time_s, cache_z, dx, dt, unet_pack=pack
        )
        spent = float(record.get("models", {}).get("ens_gen2", {}).get("infer_s") or 0.0)
        if "ens_gen2" not in record.get("models", {}):
            spent = ENS_REF_SECONDS
        clock += spent
        del raw, cache_z
    return clock


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--out", type=Path, default=OUT_ROOT)
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="не запускать ens_gen2 (около минуты на запись 4 и дольше на длинных)",
    )
    args = parser.parse_args()
    weights = resolve_weights(args.weights)
    out_dir = args.out / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        report = evaluate(weights, args.cache, out_dir, skip_slow=args.skip_slow)
    except Exception:
        traceback.print_exc()
        raise
    (out_dir / "metrics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "metrics.md").write_text(_markdown(report), encoding="utf-8")
    print(f"wrote {out_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
