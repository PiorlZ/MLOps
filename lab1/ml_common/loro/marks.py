# ruff: noqa: E701, E702
"""Отметки аналитиков МГТС (mgts1, mgts3, …) как отложенный эталон: только оценка.

Жёсткие правила (RULES §2.6, §4.6):
- `unclear` («неясно») — никуда: ни в обучение, ни в оценку;
- рамки T-ZAK (таблица рамок миграции 8) — никуда;
- остальные отметки аналитиков — только eval; в train_fn не передаются (см. folds.py).

Вход: jsonl/json выгрузки сайта `dts-training-rows/1`, `dts-operator-marks/3` или список строк
с полями kind, x0_m, x1_m, t0_s, t1_s, time_axis, source_sha256 | record.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

EVAL_KINDS = ("false_zone", "real", "missed")
EXCLUDED_KINDS = ("unclear",)
FRAME_ROW_KEYS = ("frame_id", "presence", "patch_sha256")  # поля строки рамок T-ZAK (таблица рамок миграции 8)


class ExcludedLabelError(ValueError):
    """В оценку/обучение попала запрещённая метка (unclear или рамка T-ZAK)."""


def is_frame_row(row: dict) -> bool:
    """Строка рамок T-ZAK (таблица рамок миграции 8). Литералы — только здесь: значение CHECK миграции 8 и источник."""
    role = str(row.get("label_role") or "").lower()
    src = " ".join(str(row.get(k) or "") for k in ("source", "label_source", "table", "origin")).lower()
    return (role == "gold_eval" or "gold_eval" in src or "zakhar" in src or "захар" in src
            or any(k in row for k in FRAME_ROW_KEYS))


def is_transcribed(row: dict) -> bool:
    """Ручная транскрипция из отчёта (не выгрузка сайта) — только пометка, не эталон."""
    prov = str(row.get("provenance") or "").strip().upper()
    return bool(row.get("transcribed")) or prov.startswith("ТРАНСКРИП") or prov.startswith("TRANSCRIB")


def exclusion_reason(row: dict) -> str | None:
    if is_frame_row(row):
        return "frame_row"
    if is_transcribed(row):
        return "transcribed_not_gold"
    kind = str(row.get("kind") or "").lower()
    if kind in EXCLUDED_KINDS:
        return "unclear"
    if kind not in EVAL_KINDS:
        return "unknown_kind"
    if row.get("deleted") or str(row.get("action") or "").lower() in ("delete", "revoke", "revoked"):
        return "deleted"
    return None


def filter_marks(rows: list[dict]) -> tuple[list[dict], dict]:
    """→ (допустимые для eval, счётчик исключённых по причинам). Порядок сохраняется."""
    kept, why = [], Counter()
    for row in rows:
        reason = exclusion_reason(row)
        if reason:
            why[reason] += 1
        else:
            kept.append(row)
    return kept, dict(why)


def assert_clean(rows: list[dict]) -> None:
    """Последний рубеж перед метриками и обучением: бросает, если осталась запрещённая метка."""
    bad = [exclusion_reason(r) for r in rows if exclusion_reason(r) in ("unclear", "frame_row")]
    if bad:
        raise ExcludedLabelError(f"запрещённые метки в наборе: {Counter(bad)}")


def discover(paths=(), dirs=(), patterns=("*.jsonl", "*.json")) -> list[Path]:
    """Файлы отметок: явные пути + все *.jsonl/*.json из каталогов (выгрузки Data Engineer, T-4.2)."""
    out = [Path(p) for p in paths]
    for d in dirs:
        for pat in patterns:
            out += sorted(Path(d).glob(pat))
    seen, uniq = set(), []
    for p in out:
        k = str(Path(p).resolve()) if Path(p).exists() else str(p)
        if k not in seen:
            seen.add(k); uniq.append(Path(p))
    return uniq


def dedupe(rows: list[dict]) -> tuple[list[dict], int]:
    """Одна отметка в нескольких выгрузках → один раз (по mark_id/id, иначе по содержимому)."""
    seen, out = set(), []
    for r in rows:
        k = r.get("mark_id") or r.get("id") or json.dumps(r, sort_keys=True, default=str)
        if k in seen:
            continue
        seen.add(k); out.append(r)
    return out, len(rows) - len(out)


def load_rows(path: Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    else:
        doc = json.loads(text)
        rows = doc.get("rows") or doc.get("marks") or doc.get("items") if isinstance(doc, dict) else doc
    return [r for r in (rows or []) if isinstance(r, dict)]


def to_events(rows: list[dict], records: dict[int, dict]) -> tuple[dict[int, list[dict]], dict]:
    """Отметки → события на абсолютной оси записи. records: n → {csv_sha256, t0_abs}.

    time_axis=elapsed_s (ось сайта, с от первого профиля) → t + t0_abs; time_s — как есть.
    """
    from ml_common.loro.matching import event

    assert_clean(rows)
    by_sha = {str(v["csv_sha256"]): n for n, v in records.items()}
    out: dict[int, list[dict]] = {n: [] for n in records}
    skipped = Counter()
    for row in rows:
        n = row.get("record")
        if n is None:
            n = by_sha.get(str(row.get("source_sha256") or ""))
        try:
            n = int(n)
        except (TypeError, ValueError):
            skipped["unmapped_record"] += 1
            continue
        if n not in out:
            skipped["unmapped_record"] += 1
            continue
        try:
            x0, x1, t0, t1 = (float(row[k]) for k in ("x0_m", "x1_m", "t0_s", "t1_s"))
        except (KeyError, TypeError, ValueError):
            skipped["no_geometry"] += 1
            continue
        axis = str(row.get("time_axis") or "elapsed_s")
        if axis == "elapsed_s":
            base = float(records[n]["t0_abs"]); t0, t1 = t0 + base, t1 + base
        elif axis != "time_s":
            skipped["unknown_time_axis"] += 1
            continue
        out[n].append(event(x0, x1, t0, t1, polarity=row.get("polarity") or "hot", kind=row["kind"],
                            model=row.get("model"), author=row.get("author_alias") or row.get("author"),
                            mark_id=row.get("mark_id") or row.get("id")))
    return out, dict(skipped)
