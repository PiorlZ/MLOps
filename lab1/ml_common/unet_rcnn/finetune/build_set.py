# ruff: noqa: E401, E702
"""Сборка обучающего набора для дообучения unet_rcnn строго по белому списку.

python -m ml_common.unet_rcnn.finetune.build_set --data DIR [--data DIR2] [--marks export.json] --out SET [--strict]

* Каждый CSV в --data хэшируется (sha256). В набор попадает файл, только если его sha256 есть в
  whitelist.json или админ явно пометил запись source=mgts_real (поле record_sources в выгрузке --marks).
  Остальное печатается как SKIP; с --strict любой SKIP — ошибка (exit 3).
* Если какой-то запись из белого списка нет — ошибка (обучаемся всегда на всём сразу).
* Метки строятся позже, в train_ft, только из данных (features.pseudo_labels) и отметок операторов;
  предсказания модели нигде не используются.
* Отметки операторов берутся только для допущенных записей; отметки на прочих записях считаются и
  отбрасываются. `unclear` и рамки T-ZAK отбрасываются всегда.
* Сплит отметок — ПО ЗАПИСЯМ и АВТОРАМ, не случайный (T-LORO, решение пользователя 24.10, RULES §4.6):
  - отметки на отложенных записях (whitelist holdout + --holdout-record, фолд LORO) → holdout;
  - отметки аналитиков МГТС (mgts1, mgts3, … и --eval-author) → holdout, только оценка;
  - в train идут только отметки авторов из --train-author (псевдоним author_alias или имя);
    автор неизвестен → holdout (fail-safe). Прежний случайный 80/20 по sha256(id) удалён:
    он не смотрел на автора и мог отправить отметки mgts1/mgts3 в train.
"""
from __future__ import annotations

import argparse, hashlib, json, re, sys, time
from pathlib import Path

import numpy as np

from ml_common.loro.marks import is_frame_row  # одна функция для T-LORO и дообучения: рамки T-ZAK
from ml_common.unet_rcnn.finetune.authors import MGTS_ANALYST_RE, denylist, eval_only_entries

HERE = Path(__file__).resolve().parent
WHITELIST = HERE / "whitelist.json"
MARK_KINDS = ("false_zone", "missed", "real")
LEGACY_MODEL = "unet_rcnn"  # отметки без модели (до миграции 5) относятся к unet_rcnn


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def load_whitelist(path: Path = WHITELIST) -> dict:
    wl = json.loads(path.read_text())
    wl["_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return wl


def flagged_real(export: dict | None, value: str = "mgts_real") -> dict[str, dict]:
    """sha256 -> запись record_sources, у которых админ явно выставил source=mgts_real."""
    out = {}
    for r in (export or {}).get("record_sources", []):
        if r.get("source") == value and len(str(r.get("source_sha256", ""))) == 64:
            out[r["source_sha256"]] = r
    return out


class EvalMarkInTrain(RuntimeError):
    """Отметка eval-only (аналитик МГТС / отложенная запись / неизвестный автор) оказалась в train."""


def mark_author(mark: dict) -> str:
    for k in ("author_alias", "author_name", "author"):
        v = mark.get(k)
        if v:
            return str(v)
    return ""


def check_train_authors(train_authors, eval_authors=frozenset()) -> None:
    """mgts* (аналитики МГТС) и eval-only авторы в allowlist обучения — ошибка конфигурации."""
    bad = sorted(a for a in train_authors if MGTS_ANALYST_RE.match(str(a)) or a in eval_authors)
    if bad:
        raise EvalMarkInTrain(f"eval-only авторы в --train-author/FT_TRAIN_AUTHORS: {bad} (отметки аналитиков МГТС — только оценка)")


def mark_split(mark: dict, holdout_shas: set[str], frac=None, *, train_authors=frozenset(), eval_authors=frozenset()) -> tuple[str, str]:
    """→ (split, причина). frac не используется (оставлен для совместимости вызова).

    eval_authors — денайлист (псевдонимы a-<sha10> аналитиков МГТС, см. authors.denylist) + --eval-author.
    Флаг выгрузки `author_eval_only: true` (предложение для #278) — дополнительный, код работает и без него."""
    if mark["source_sha256"] in holdout_shas:
        return "holdout", "holdout_record"
    if mark.get("author_eval_only") is True:
        return "holdout", "eval_only_flag"
    who = mark_author(mark)
    if not who:
        return "holdout", "author_unknown"
    if MGTS_ANALYST_RE.match(who) or who in eval_authors:
        return "holdout", "mgts_analyst_eval_only"
    if who in train_authors:
        return "train", "train_author"
    return "holdout", "author_not_in_train_allowlist"


def select_marks(export: dict | None, admitted: set[str], holdout_shas: set[str], frac=None, model: str = LEGACY_MODEL,
                 *, train_authors=frozenset(), eval_authors=frozenset()):
    """Только отметки дообучаемой модели: «ложная на ens_gen2» не трогает unet_rcnn."""
    check_train_authors(train_authors, eval_authors)
    used = []
    dropped = {"not_whitelisted": 0, "bad": 0, "deleted": 0, "other_model": 0, "unclear": 0, "frame_row": 0}
    for m in (export or {}).get("marks", []):
        if is_frame_row(m):
            dropped["frame_row"] += 1; continue
        if m.get("kind") == "unclear":
            dropped["unclear"] += 1; continue
        if (m.get("model") or LEGACY_MODEL) != model:
            dropped["other_model"] += 1; continue
        if m.get("deleted"):
            dropped["deleted"] += 1; continue
        if m.get("kind") not in MARK_KINDS or None in (m.get("x0_m"), m.get("x1_m"), m.get("t0_s"), m.get("t1_s")):
            dropped["bad"] += 1; continue
        if m.get("source_sha256") not in admitted:
            dropped["not_whitelisted"] += 1; continue
        split, why = mark_split(m, holdout_shas, train_authors=train_authors, eval_authors=eval_authors)
        used.append({k: m.get(k) for k in ("id", "kind", "source_sha256", "record_id", "polarity", "x0_m", "x1_m", "t0_s", "t1_s", "zone_id", "model", "model_version", "time_axis", "author_alias", "author_eval_only")}
                    | {"author_key": mark_author(m), "split": split, "split_reason": why})
    assert_no_eval_in_train(used, holdout_shas, eval_authors)
    return used, dropped


def assert_no_eval_in_train(marks: list[dict], holdout_shas: set[str], eval_authors=frozenset()) -> None:
    """Последний рубеж: в train нет отметок аналитиков МГТС, отложенных записей и неизвестных авторов."""
    for m in marks:
        if m.get("split") != "train":
            continue
        who = m.get("author_key") or mark_author(m)
        if (not who or MGTS_ANALYST_RE.match(who) or who in eval_authors or m.get("source_sha256") in holdout_shas
                or m.get("author_eval_only") is True):
            raise EvalMarkInTrain(f"отметка {m.get('id')} (автор {who or '?'}) не может идти в train")


def marks_outside(marks: list[dict], included: list[dict], out: Path) -> list[dict]:
    """Отметки, бокс которых не ложится ни на одну ячейку своей записи (ось времени/метров не та)."""
    from ml_common.unet_rcnn.finetune.labels import mark_box
    by_sha = {r["sha256"]: r for r in included}
    bad, axes = [], {}
    for m in marks:
        r = by_sha.get(m["source_sha256"])
        if r is None:
            continue
        if r["sha256"] not in axes:
            with np.load(out / r["npz"]) as z:
                axes[r["sha256"]] = (np.asarray(z["x"]), np.asarray(z["t"]))
        if mark_box(m, *axes[r["sha256"]]) is None:
            bad.append(m)
    return bad


def build_npz(csv: Path, out: Path) -> tuple[int, int]:
    from fiber.anomaly import spatial_z
    from fiber.anomaly.detect import spatial_availability
    from fiber.denoise.dsp import median_x
    from fiber.io import load_csv
    from fiber.pipeline import PipelineConfig
    from fiber.quality import quality_mask
    c = PipelineConfig()
    r = load_csv(csv)
    raw = r.raw_c.astype(np.float32); valid = quality_mask(raw)["valid"] & r.valid
    clean = median_x(raw, valid)
    z, bg, _ = spatial_z(clean, valid, r.x_m, inner_m=c.inner_m, outer_m=c.outer_m, bin_m=c.bin_m, floor_c=c.floor_c)
    av = spatial_availability(clean, valid, bg)
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, raw=raw, valid=valid, clean=clean.astype(np.float32), z=z.astype(np.float32),
                        bg=bg.astype(np.float32), av=av, x=r.x_m, t=r.time_s)
    tmp.rename(out)
    return raw.shape


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, action="append", required=True)
    ap.add_argument("--marks", type=Path, help="выгрузка /api/v2/training/marks/export (json)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, help="готовые npz по sha (<sha16>.npz), чтобы не пересчитывать")
    ap.add_argument("--strict", action="store_true", help="любой файл вне белого списка — ошибка")
    ap.add_argument("--whitelist", type=Path, default=WHITELIST)
    ap.add_argument("--model", default=LEGACY_MODEL, help="дообучаемая модель: берутся только её отметки")
    ap.add_argument("--holdout-record", action="append", default=[], help="sha256 записи, отложенной в этом фолде LORO")
    ap.add_argument("--train-author", action="append", default=[], help="псевдоним/имя автора, чьи отметки можно учить")
    ap.add_argument("--eval-author", action="append", default=[], help="доп. eval-only автор (кроме mgts*)")
    ap.add_argument("--project", action="append", default=[], help="проект выгрузки (для псевдонимов); по умолчанию local")
    ap.add_argument("--eval-only-aliases", type=Path, help="денайлист из БД: псевдонимы/пары (project,user_id) аналитиков МГТС")
    a = ap.parse_args(argv)
    wl = load_whitelist(a.whitelist)
    export = json.loads(a.marks.read_text()) if a.marks else None
    by_sha = {r["sha256"]: r for r in wl["records"]}
    flags = flagged_real(export, wl["flag"]["value"])
    holdout = set(wl["holdout"]["records_sha256"])
    known = {r["sha256"] for r in wl["records"]} | set(flags)
    for h in a.holdout_record:  # опечатка/чужой sha в фолде LORO — ошибка, не молчаливое принятие
        if not re.fullmatch(r"[0-9a-f]{64}", h) or h not in known:
            print(f"ERROR: --holdout-record {h!r}: не sha256 записи из белого списка/флагов mgts_real", file=sys.stderr); return 7
    holdout |= set(a.holdout_record)
    if a.train_author and a.eval_only_aliases is None:
        print("ERROR: --train-author без --eval-only-aliases: выгрузка даёт псевдонимы по user_id, без денайлиста из БД "
              "отметки аналитиков МГТС не отличить", file=sys.stderr); return 8
    projects = a.project or ["local"]
    try:
        if a.eval_only_aliases is not None and eval_only_entries(a.eval_only_aliases) == 0:
            print("ERROR: --eval-only-aliases пуст: нет ни псевдонима, ни пары (project, user_id)", file=sys.stderr); return 8
        deny = denylist(projects, extra_file=a.eval_only_aliases) | set(a.eval_author)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 8
    a.out.mkdir(parents=True, exist_ok=True)
    included, skipped, seen = [], [], set()
    for d in a.data:
        for p in sorted(d.glob("*.csv")):
            sha = sha256_file(p)
            if sha in seen:
                print(f"DUP   {p.name:<28} {sha} (уже включён)"); continue
            if sha in by_sha:
                why, role = "whitelist", "holdout" if sha in holdout else by_sha[sha]["role"]
            elif sha in flags:
                why, role = "admin:mgts_real", "holdout" if sha in holdout else "train"
            else:
                skipped.append({"file": str(p), "sha256": sha}); print(f"SKIP  {p.name:<28} {sha} (не в белом списке)"); continue
            seen.add(sha)
            included.append({"file": p.name, "sha256": sha, "bytes": p.stat().st_size, "role": role, "admitted_by": why,
                             "name": by_sha.get(sha, {}).get("name", p.name)})
    missing = [r["name"] for r in wl["records"] if r["sha256"] not in seen]
    if missing:
        print(f"ERROR: нет записей из белого списка: {missing}", file=sys.stderr); return 2
    if skipped and a.strict:
        print(f"ERROR: --strict и {len(skipped)} файлов вне белого списка", file=sys.stderr); return 3
    for r in included:
        r["npz"] = f"{r['sha256'][:16]}.npz"
        out = a.out / r["npz"]
        src = a.cache / r["npz"] if a.cache else None
        if not out.exists() and src is not None and src.exists():
            out.symlink_to(src.resolve())
        if not out.exists():
            t0 = time.time(); src_csv = next(d / r["file"] for d in a.data if (d / r["file"]).exists())
            shape = build_npz(src_csv, out); print(f"npz   {r['name']} {shape} {time.time()-t0:.0f}s", flush=True)
        with np.load(out) as z:
            r["shape"] = list(z["clean"].shape)
    if export and export.get("model") not in (None, a.model):
        print(f"ERROR: выгрузка для модели {export.get('model')}, а дообучаем {a.model}", file=sys.stderr); return 4
    try:
        marks, dropped = select_marks(export, seen, holdout, None, a.model,
                                      train_authors=frozenset(a.train_author), eval_authors=frozenset(deny))
    except EvalMarkInTrain as exc:
        print(f"ERROR: {exc}", file=sys.stderr); return 6
    outside = marks_outside(marks, included, a.out)
    if outside:
        for m in outside:
            print(f"ERROR: отметка {m['id']} ({m.get('time_axis') or 'elapsed_s'}) не попала ни в одну ячейку записи "
                  f"{m['source_sha256'][:12]}", file=sys.stderr)
        return 5
    (a.out / "marks.json").write_text(json.dumps(marks, ensure_ascii=False, indent=1))
    man = {"created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "whitelist_sha256": wl["_sha256"], "model": a.model,
           "records": included, "skipped": skipped,
           "marks": {"used": len(marks), "train": sum(m["split"] == "train" for m in marks),
                     "holdout": sum(m["split"] == "holdout" for m in marks), "dropped": dropped,
                     "split": "by_record+author_allowlist", "holdout_records_sha256": sorted(holdout),
                     "eval_only_denylist": {"projects": projects, "n_keys": len(deny),
                                            "from_db_file": str(a.eval_only_aliases) if a.eval_only_aliases else None},
                     "split_reasons": {r: sum(m["split_reason"] == r for m in marks) for r in sorted({m["split_reason"] for m in marks})}},
           "labels": wl["targets"]}
    (a.out / "set_manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print("INCLUDED:")
    for r in included:
        print(f"  {r['name']:<8} {r['sha256']}  {r['role']:<8} {r['admitted_by']:<16} {r['shape']}")
    print(f"SKIPPED: {len(skipped)}  marks used {len(marks)} (train {man['marks']['train']}, holdout {man['marks']['holdout']}) dropped {dropped}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
