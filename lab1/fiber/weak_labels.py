"""Слабые метки реальных кропов. Не экспертная истина и не ответы Захара.

Строка остаётся, только если её временные ряды делят один код temporal_partition
из {0 train, 1 development}. Holdout (2), guard (-1) и смешанное окно отбрасываются.
Ответы Захара не сиды, не эталон и не вес EXPERT_WEIGHT (T-ZAK-SEEDS).
Генерация — только автоматические origins: spatial_z, rule, quiet.
presence=no отображается в Background. Заметка не выбирает класс.
Неясное presence или пустая форма не мапятся. analyze_field и порог |Z| >= 3.5 не меняются.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from fiber.classify.rules import LABELS, profile_shift
from fiber.classify.scan import (
    SPACE_CROP,
    SPACE_STRIDE,
    TIME_CROP,
    TIME_STRIDE,
    stops,
    window_valid_counts,
)
from fiber.pipeline import analyze_field
from fiber.real_data import RULE_CONFIG, crop_partition, temporal_partition, weak_evidence

AUTOMATIC_WEIGHT = 1.0
EXPERT_WEIGHT = 10.0
AUTOMATIC_ORIGINS = ("spatial_z", "rule", "quiet")
KEPT_SPLIT_CODES = (0, 1)

# Ответы Захара не входят в набор сидов (T-ZAK-SEEDS). Исторические jsonl не читаются.
# EXPERT_WEIGHT остаётся числом для совместимости импортов и больше не ставится строкам.
EXPERT_SEEDS: tuple = ()
EXPERT_SEED_BY_ID: dict = {}
# T-ZAK-ML: scripts/write_expert_seeds.py ещё импортирует имя. Путь к загрузке снят.
_ASK_DOWNLOAD = None


# A comma-separated shape keeps every written name in recorded_shape and
# emits the first name that is one of the six classes. The same rule is used
# for every such row. A prose shape such as "несколько Local_Heating" is not
# a list of class names and stays on the older heating rule.
MULTI_LABEL_RULE = "first_named_class"


def _named_shape_classes(shape: str) -> list[str] | None:
    parts = [part.strip() for part in str(shape).split(",")]
    if not parts or any(part not in LABELS for part in parts):
        return None
    return parts


def map_expert_class(presence: str, shape: str) -> str:
    """Map presence and the written shape onto the six class names.

    presence no is Background, including a note that only sounds like cooling.
    The note is not an argument here. A single class name is that class.
    A comma-separated list of class names uses the first name. The written
    shape is stored separately and is not replaced by that first name.
    """
    if presence == "no":
        return "Background"
    if presence != "yes":
        raise ValueError(f"presence must be yes or no, got {presence}")
    named = _named_shape_classes(shape)
    if named is not None:
        return named[0]
    if "Local_Heating" in shape and "Local_Cooling" not in shape:
        return "Local_Heating"
    raise ValueError(f"unmapped expert shape {shape!r}")


def class_from_presence_and_shape(presence: str, shape: str) -> str | None:
    """Return a class, or None when the answer stays unmapped.

    Unmapped means presence is unclear, or presence is yes and the shape is
    empty. The note is not read. Any other pair still goes through
    map_expert_class, which raises when it cannot name one of the six classes.
    """
    if presence == "unclear" or (presence == "yes" and str(shape).strip() == ""):
        return None
    return map_expert_class(presence, shape)


def load_gap_answers() -> list[dict]:
    """Не читает ответы Захара как сиды (T-ZAK-SEEDS)."""
    return []


def gap_answer_items(times_by_record: dict) -> list[dict]:
    """Пусто: gap-ответы Захара не становятся сидами (T-ZAK-SEEDS)."""
    del times_by_record
    return []


def gap_seed_index(times_by_record: dict) -> dict:
    """Пустой индекс. Gap-ответы не сиды (T-ZAK-SEEDS)."""
    del times_by_record
    return {}


def current_expert_ids() -> frozenset:
    """Нет экспертных id из ответов Захара (T-ZAK-SEEDS)."""
    return frozenset()


def load_ask_answers(path=None) -> list[dict]:
    """Не читает ask-ответы Захара как сиды. path игнорируется (T-ZAK-SEEDS)."""
    del path
    return []


def ask_seed_report(answers: list[dict], times_by_record: dict, existing_ids: frozenset) -> tuple[list[dict], dict]:
    """Не выпускает сиды веса EXPERT_WEIGHT из ответов (T-ZAK-SEEDS).

    Скрипт scripts/write_expert_seeds.py — задача T-ZAK-ML и здесь не переписан.
    """
    del answers, times_by_record, existing_ids
    report = {
        "schema": "expert_seeds_ask_v1",
        "source": None,
        "n_answers": 0,
        "n_kept": 0,
        "n_excluded": 0,
        "n_unclear": 0,
        "n_empty_shape": 0,
        "excluded_reasons": {},
        "cards": [],
        "generated_ids": [],
        "holdout_used_for_generation": False,
        "guard_used_for_generation": False,
        "automatic_weight": AUTOMATIC_WEIGHT,
        "expert_weight": EXPERT_WEIGHT,
        "automatic_jsonl_regenerated": False,
        "answers_are_seeds": False,
    }
    return [], report


_SPLIT_NAMES = {0: "train", 1: "development", 2: "internal_holdout", -1: "excluded_guard_or_mixed"}


def _rule_class(evidence: dict) -> str | None:
    """Map one decisive raw-contrast vote onto the six class names."""
    if evidence.get("weak_presence_label") is None or evidence.get("rule_conflict"):
        return None
    shapes = set(evidence.get("shape_hypotheses") or [])
    if "repeated_local_change" in shapes:
        return "Periodic_Thermal"
    if "local_heating" in shapes:
        return "Local_Heating"
    if "local_cooling" in shapes:
        return "Local_Cooling"
    return None


def crops_to_weak_rows(crops: list[dict], seed_index: dict | None = None) -> list[dict]:
    """Кропы spatial_z, rule и quiet → строки weak labels.

    Holdout, guard и смешанное окно отбрасываются. origin expert_seed
    не выпускается и не получает EXPERT_WEIGHT (T-ZAK-SEEDS). seed_index
    игнорируется: ответы Захара больше не таблица сидов.
    Остальные строки — expert_confirmed false и AUTOMATIC_WEIGHT.
    """
    del seed_index
    rows = []
    for crop in crops:
        code = int(crop_partition(np.asarray(crop["split_codes"])))
        if code not in KEPT_SPLIT_CODES:
            continue
        origin = crop["origin"]
        if origin == "expert_seed":
            continue
        if origin not in AUTOMATIC_ORIGINS:
            raise ValueError(f"unknown origin {origin}")
        crop_id = str(crop["id"])
        class_name = crop["class_name"]
        if class_name not in LABELS:
            raise ValueError(f"class_name must be one of {LABELS}")
        weight = AUTOMATIC_WEIGHT
        expert_confirmed = False
        presence = None
        polarity = crop.get("polarity")
        structure = None
        recorded_shape = None
        notes = None
        record = str(crop["record"])
        rows_half_open = [int(crop["rows_half_open"][0]), int(crop["rows_half_open"][1])]
        x_m = [float(crop["x_m"][0]), float(crop["x_m"][1])]
        provenance = dict(crop.get("provenance") or {})
        provenance["source_kind"] = origin
        provenance["split_code_name"] = _SPLIT_NAMES[code]
        provenance["holdout_used_for_generation"] = False
        provenance["guard_used_for_generation"] = False
        rows.append({
            "id": crop_id,
            "record": record,
            "origin": origin,
            "class_name": class_name,
            "rows_half_open": rows_half_open,
            "x_m": x_m,
            "time_s": [float(crop["time_s"][0]), float(crop["time_s"][1])],
            "time_iso": [str(crop["time_iso"][0]), str(crop["time_iso"][1])],
            "split_code": code,
            "weight": weight,
            "expert_confirmed": expert_confirmed,
            "presence": presence,
            "polarity": polarity,
            "structure": structure,
            "recorded_shape": recorded_shape,
            "notes": notes,
            "provenance": provenance,
        })
    return rows


def summarize_weak_rows(rows: list[dict]) -> dict:
    """Counts and leak flags. Both count groups add up to the row count."""
    by_file = Counter(str(row["record"]) for row in rows)
    by_class = Counter(row["class_name"] for row in rows)
    by_origin = Counter(row["origin"] for row in rows)
    codes = {int(row["split_code"]) for row in rows}
    return {
        "n_rows": len(rows),
        "counts_by_file": dict(by_file),
        "counts_by_class": dict(by_class),
        "counts_by_origin": dict(by_origin),
        "split_codes": sorted(codes),
        "holdout_used_for_generation": 2 in codes,
        "guard_used_for_generation": -1 in codes,
    }


def _zone_span(zone: dict, x_m: np.ndarray, time_s: np.ndarray) -> tuple[int, int, int, int]:
    t0 = int(np.searchsorted(time_s, zone["t_start_s"], side="left"))
    t1 = int(np.searchsorted(time_s, zone["t_end_s"], side="right"))
    t0 = max(0, min(t0, len(time_s) - 1))
    t1 = max(t0 + 1, min(t1, len(time_s)))
    c0 = int(np.searchsorted(x_m, float(zone["start_m"]) - 1e-3, side="left"))
    c1 = int(np.searchsorted(x_m, float(zone["end_m"]) + 1e-3, side="right"))
    c0 = max(0, min(c0, len(x_m) - 1))
    c1 = max(c0 + 1, min(c1, len(x_m)))
    return t0, t1, c0, c1


def _quiet_pairs(t_starts: np.ndarray, x_starts: np.ndarray, boxes: list[tuple[int, int, int, int]]):
    n_time, n_space = len(t_starts), len(x_starts)
    if n_time == 0 or n_space == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    if not boxes:
        grid_t, grid_x = np.meshgrid(np.arange(n_time), np.arange(n_space), indexing="ij")
        return grid_t.ravel(), grid_x.ravel()
    t0 = np.array([box[0] for box in boxes], dtype=np.int32)
    t1 = np.array([box[1] for box in boxes], dtype=np.int32)
    x0 = np.array([box[2] for box in boxes], dtype=np.int32)
    x1 = np.array([box[3] for box in boxes], dtype=np.int32)
    space_hit = (x_starts[:, None] < x1) & (x_starts[:, None] + SPACE_CROP > x0)
    parts_t, parts_x = [], []
    for start in range(0, n_time, 64):
        sl = t_starts[start:start + 64]
        time_hit = (sl[:, None] < t1) & (sl[:, None] + TIME_CROP > t0)
        covered = time_hit.astype(np.int32) @ space_hit.astype(np.int32).T
        free = np.argwhere(covered == 0)
        if len(free):
            parts_t.append(free[:, 0] + start)
            parts_x.append(free[:, 1])
    if not parts_t:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(parts_t), np.concatenate(parts_x)


def crops_from_record(record) -> tuple[list[dict], dict]:
    """Кропы spatial_z, rule и quiet. Ответы Захара не добавляются (T-ZAK-SEEDS).

    Zones come from analyze_field (median_x3, spatial_z_halo, |Z| >= 3.5).
    Rule crops are weak_evidence votes on those zone cores and profile_shift
    Broad_Shift windows. Quiet crops are 28x40 scan windows that miss every
    alarm zone. temporal_innovation is not a source.
    """
    split, info = temporal_partition(record.time_s, RULE_CONFIG["split_guard_s"])
    detected = analyze_field(
        record.raw_c, record.x_m, record.time_s, valid=record.valid, time_iso=record.time_iso,
    )
    zones = detected["zones"]
    clean = detected["clean"]
    crops: list[dict] = []
    boxes: list[tuple[int, int, int, int]] = []
    for index, zone in enumerate(zones):
        t0, t1, c0, c1 = _zone_span(zone, record.x_m, record.time_s)
        boxes.append((t0, t1, c0, c1))
        label = zone.get("shape_hypothesis")
        if label not in LABELS:
            continue
        codes = split[t0:t1]
        if int(crop_partition(codes)) not in KEPT_SPLIT_CODES:
            continue
        base = {
            "record": str(record.name),
            "rows_half_open": [t0, t1],
            "x_m": [float(zone["start_m"]), float(zone["end_m"])],
            "time_s": [float(record.time_s[t0]), float(record.time_s[t1 - 1])],
            "time_iso": [record.time_iso[t0], record.time_iso[t1 - 1]],
            "split_codes": codes,
            "polarity": zone["polarity"],
        }
        crops.append({
            **base,
            "id": f"spatial-{record.name}-{index:05d}",
            "origin": "spatial_z",
            "class_name": label,
            "provenance": {
                "detector": "spatial_z_halo",
                "clean": "median_x3",
                "threshold_z": 3.5,
                "min_width_m": 3.0,
                "min_profiles": 6,
                "min_cells": 24,
                "max_gap_s": 300.0,
                "shape_rule": "classify_zones",
            },
        })
        xa = int(np.searchsorted(record.x_m, float(zone["start_m"]) - 40.0, side="left"))
        xb = int(np.searchsorted(record.x_m, float(zone["end_m"]) + 40.0, side="right"))
        xb = max(xa + 1, min(xb, len(record.x_m)))
        evidence, _ = weak_evidence(
            record.raw_c[t0:t1, xa:xb],
            record.valid[t0:t1, xa:xb],
            record.x_m[xa:xb],
            record.time_s[t0:t1],
            [float(zone["start_m"]), float(zone["end_m"])],
        )
        rule_name = _rule_class(evidence)
        if rule_name is None:
            continue
        crops.append({
            **base,
            "id": f"rule-vote-{record.name}-{index:05d}",
            "origin": "rule",
            "class_name": rule_name,
            "provenance": {
                "rule": "weak_evidence",
                "shape_hypotheses": list(evidence["shape_hypotheses"]),
            },
        })
    print(f"Record {record.name}: zones {len(zones)} crops after rules {len(crops)}", flush=True)
    measured = np.flatnonzero(np.asarray(record.valid).any(axis=0))
    t_starts = stops(record.n_profiles, TIME_CROP, TIME_STRIDE)
    if measured.size >= 2 and t_starts.size:
        cable = [float(record.x_m[measured[0]]), float(record.x_m[measured[-1]])]
        for t0 in t_starts:
            t0 = int(t0)
            t1 = t0 + TIME_CROP
            if int(crop_partition(split[t0:t1])) not in KEPT_SPLIT_CODES:
                continue
            shift = profile_shift(clean[t0:t1], record.valid[t0:t1], record.x_m)
            if shift["label"] != "Broad_Shift":
                continue
            crops.append({
                "id": f"rule-broad-{record.name}-{t0:05d}",
                "origin": "rule",
                "record": str(record.name),
                "class_name": "Broad_Shift",
                "rows_half_open": [t0, t1],
                "x_m": cable,
                "time_s": [float(record.time_s[t0]), float(record.time_s[t1 - 1])],
                "time_iso": [record.time_iso[t0], record.time_iso[t1 - 1]],
                "split_codes": split[t0:t1],
                "polarity": None,
                "provenance": {"rule": "profile_shift", "delta_c": shift["delta_c"], "side": shift["side"]},
            })
    print(f"Record {record.name}: crops after profile_shift {len(crops)}", flush=True)
    x_starts = stops(len(record.x_m), SPACE_CROP, SPACE_STRIDE)
    pair_t, pair_x = _quiet_pairs(t_starts, x_starts, boxes)
    if len(pair_t):
        origins = np.column_stack([t_starts[pair_t], x_starts[pair_x]]).astype(np.int64, copy=False)
        counts = window_valid_counts(record.valid, origins)
        keep = counts * 2 >= TIME_CROP * SPACE_CROP
        for t0, x0 in origins[keep]:
            t0, x0 = int(t0), int(x0)
            t1 = t0 + TIME_CROP
            if int(crop_partition(split[t0:t1])) not in KEPT_SPLIT_CODES:
                continue
            x1 = x0 + SPACE_CROP
            crops.append({
                "id": f"quiet-{record.name}-{t0:05d}-{x0:05d}",
                "origin": "quiet",
                "record": str(record.name),
                "class_name": "Background",
                "rows_half_open": [t0, t1],
                "x_m": [float(record.x_m[x0]), float(record.x_m[x1 - 1])],
                "time_s": [float(record.time_s[t0]), float(record.time_s[t1 - 1])],
                "time_iso": [record.time_iso[t0], record.time_iso[t1 - 1]],
                "split_codes": split[t0:t1],
                "polarity": None,
                "provenance": {
                    "window": f"{TIME_CROP}x{SPACE_CROP}",
                    "time_stride": TIME_STRIDE,
                    "space_stride": SPACE_STRIDE,
                    "overlaps_alarm_zone": False,
                },
            })
    return crops, info


def expert_crops(record_name: str, time_s, time_iso, split, seeds=None) -> list[dict]:
    """Не строит кропы origin expert_seed (T-ZAK-SEEDS)."""
    del record_name, time_s, time_iso, split, seeds
    return []


def expert_card_report(times_by_record: dict) -> tuple[list[dict], dict]:
    """Не выпускает сиды из ответов Захара (T-ZAK-SEEDS).

    Скрипт scripts/write_expert_seeds.py — задача T-ZAK-ML.
    """
    del times_by_record
    report = {
        "schema": "expert_seeds_v1",
        "n_cards": 0,
        "n_kept": 0,
        "n_excluded": 0,
        "n_unmapped": 0,
        "cards": [],
        "generated_ids": [],
        "split_codes_emitted": [],
        "holdout_used_for_generation": False,
        "guard_used_for_generation": False,
        "automatic_weight": AUTOMATIC_WEIGHT,
        "expert_weight": EXPERT_WEIGHT,
        "automatic_jsonl_regenerated": False,
        "answers_are_seeds": False,
    }
    return [], report
