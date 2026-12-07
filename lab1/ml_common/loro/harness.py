# ruff: noqa: E701, E702
"""CLI харнесса T-LORO: конфиг → отчёт `dts-loro-report/1` (JSON) + markdown.

  OMP_NUM_THREADS=4 PYTHONPATH=. python -m ml_common.loro.harness \
      --config ml_common/loro/configs/t_loro_box.json --out /workspace/t_loro/out

Модели × записи: готовые веса (пометка «внутри обучения» / OOS по train_records модели) и, если заданы
`loro_prebuilt`, настоящие LORO-фолды через run_loro (веса фолда k оцениваются только на записи k).
kind=service — инференс как в сервисе (ens_gen2), роль comparator не входит в критерии.
Синтетика — отдельный блок `synthetic` с `in_criteria: false`.
Данные и веса — только пути; в git не попадают. Предсказания кэшируются в <out>/preds.
Итог по записям: основной доверительный интервал — кластерный bootstrap по записям (`ci_event` — вторичный).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ml_common.loro import gold as G
from ml_common.loro.folds import ModelSpec, prebuilt_fold_train_fn, run_loro
from ml_common.loro.marks import assert_clean, dedupe, discover, filter_marks, load_rows, to_events
from ml_common.loro.matching import MatchConfig, bootstrap_ci, event_metrics, from_zone, hits_any, overlaps
from ml_common.loro.stats import cluster_ci, paired_f1_diff

SERVICE_MODELS_DIR = "/workspace/plan_work/pipeline/weights"
COMPARATOR_OOS_NOTE = "фоны синтетики взяты из этих записей"

SCHEMA = "dts-loro-report/1"
PRED_VERSION = "preds-v2"  # T-HARN-WIN: перекрытие окон ≥ RF, ядра, допуск склейки = max(шаг на стыке, dt)
# Режим «без окон» (TL, #322): unet/rcnn получают запись целиком одним вызовом. Только харнесс, сервис не меняется.
NO_WINDOWS = False


def pred_version() -> str:
    """Версия кэша предсказаний: у режима без окон своя, чтобы не смешивать с оконными."""
    return f"{PRED_VERSION}-nowin" if NO_WINDOWS else PRED_VERSION


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state(repo: Path | None = None) -> dict:
    """Состояние git для отчёта: sha, грязное дерево, родители слияния, незакоммиченный MERGE_HEAD.

    git_merge_parents — sha HEAD^1, HEAD^2, … только если текущий HEAD уже является слиянием.
    git_merge_head — sha из MERGE_HEAD, если слияние начато и ещё не закоммичено.
    """
    root = str(repo or G.REPO)
    empty = {"git_sha": None, "git_dirty": False, "git_merge_parents": [], "git_merge_head": None}

    def run(args: list[str]) -> str | None:
        try:
            return subprocess.check_output(["git", "-C", root, *args], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    sha = run(["rev-parse", "HEAD"])
    if sha is None:
        return empty
    dirty = bool(run(["status", "--porcelain"]))
    parents_raw = run(["rev-parse", "HEAD^@"])
    parents = parents_raw.split() if parents_raw else []
    if len(parents) < 2:
        parents = []
    merge_head = None
    git_path = run(["rev-parse", "--git-path", "MERGE_HEAD"])
    if git_path:
        path = Path(git_path)
        if not path.is_absolute():
            path = Path(root) / path
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            merge_head = text or None
    return {"git_sha": sha, "git_dirty": dirty, "git_merge_parents": parents, "git_merge_head": merge_head}


# ---------- данные ----------

def load_records(cfg: dict) -> dict[int, dict]:
    wl = json.loads((G.REPO / cfg["whitelist"]).read_text(encoding="utf-8")) if not Path(cfg["whitelist"]).is_absolute() \
        else json.loads(Path(cfg["whitelist"]).read_text(encoding="utf-8"))
    csv_sha = {int(r["name"].split(".")[0]): r["sha256"] for r in wl["records"]}
    out = {}
    for n in cfg["records"]:
        path = Path(cfg["cache_dir"]) / f"{n}.npz"
        with np.load(path) as d:
            t = np.asarray(d["t"], float); x = np.asarray(d["x"], float)
            shape = list(d["raw"].shape)
        out[int(n)] = {"path": str(path), "cache_sha256": sha256_file(path), "csv_sha256": csv_sha[int(n)],
                       "shape": shape, "t0_abs": float(t[0]), "hours": float(t[-1] - t[0]) / 3600.0,
                       "km": float(x[-1] - x[0]) / 1000.0,
                       "dx_m": float(np.median(np.diff(x))), "dt_s": float(np.median(np.diff(t)))}
    return out


def arrays(rec: dict) -> dict:
    with np.load(rec["path"]) as d:
        return {k: d[k] for k in d.files}


# ---------- инференс ----------

def _window_fields(time_s, windows, overlap_rows: int, max_rows: int, rf_rows: int) -> dict:
    """Поля meta про окна: допуск перекрытия и секунды границ ядер."""
    ts = np.asarray(time_s, dtype=float)
    junctions = [
        [float(ts[left.core_end - 1]), float(ts[right.core_start])]
        for left, right in zip(windows, windows[1:])
    ]
    return {
        "overlap_rows": int(overlap_rows),
        "max_rows": int(max_rows),
        "rf_rows": int(rf_rows),
        "overlap_ok": int(overlap_rows) >= int(rf_rows),
        "junctions": junctions,
    }


def predict(spec: ModelSpec, d: dict) -> tuple[list[dict], dict]:
    """Инференс как в сервисе, затем фильтр стационарных полос.

    kind=service: detect_windowed с перекрытием RF (бюджет сервиса, перекрытие min(RF, max_rows//2)).
    kind=unet/rcnn: офлайн-окна не короче 2·RF, перекрытие = RF, склейка с допуском max(шаг на стыке, dt).
    Хеш весов kind=service — sha256 файла manifest.json (путь spec.weights).
    """
    from ml_common.unet_rcnn import eval_real as E

    raw, x, t = d["raw"], d["x"], d["t"]
    n = int(np.shape(raw)[0])
    if spec.kind == "service":
        model_name = spec.service_model or "ens_gen2"
        models_dir = spec.models_dir or SERVICE_MODELS_DIR
        rf = int(E.RF_ROWS["unet"])
        with E._model_env({"DTS_MODELS_DIR": models_dir}):
            zones, spent, nwin, model_key = E.detect_windowed(raw, x, t, model_name, overlap_rows=rf)
        kept, hid = G.split_transient(zones, d["clean"], d["valid"], x, t)
        events = [e for z in kept if (e := from_zone(z)) is not None]
        budget = E._max_fitting_rows(raw, x, t)
        fitted = n if budget is None else int(budget)
        planned = E.plan_windows(raw, x, t, rf, max_rows=fitted)
        applied = rf if n <= fitted else min(rf, fitted // 2)
        return events, {"windows": nwin, "infer_s": round(float(spent), 2), "n_raw": len(zones),
                        "n_stationary": len(hid), "model_key": model_key, "det_thr": None,
                        **_window_fields(t, planned, applied, fitted, rf)}
    if spec.kind == "rcnn":
        from ml_common.unet_rcnn.infer_rcnn import analyze_field_rcnn as fn, weights_threshold
        thr = weights_threshold(spec.weights)
    elif spec.kind == "unet":
        from ml_common.unet_rcnn.infer import analyze_field_unet as fn
        thr = None
    else:
        raise ValueError(spec.kind)
    # Харнесс офлайн, не HTTP-бюджет сервиса: окно не меньше 2·RF, чтобы перекрытие = RF поместилось.
    rf = int(E.RF_ROWS[spec.kind])
    budget_rows = E._max_fitting_rows(raw, x, t) or n
    max_rows = n if NO_WINDOWS else max(int(budget_rows), 2 * rf)
    overlap = rf
    windows = E.plan_windows(raw, x, t, overlap, max_rows=max_rows)
    applied = overlap if n <= max_rows else min(overlap, max_rows // 2)
    zones, spent = [], 0.0
    for i, w in enumerate(windows):
        s0 = time.perf_counter()
        res = fn(raw[w.start:w.end], x, t[w.start:w.end], spec.weights)
        spent += time.perf_counter() - s0
        for z in res["zones"]:
            item = E._finite_zone(z)
            if item is None:
                continue
            item["_window"] = i
            cropped = E.crop_to_core(item, t, w)
            if cropped is not None:
                zones.append(cropped)
    dx, dt = E._steps(x, t)
    if len(windows) > 1:
        zones = E.merge_zones(zones, dx, dt, junction_tol=E.junction_tolerances(t, windows, dt))
    else:
        zones = [{k: v for k, v in z.items() if k != "_window"} for z in zones]
    kept, hid = G.split_transient(zones, d["clean"], d["valid"], x, t)
    events = [e for z in kept if (e := from_zone(z)) is not None]
    return events, {"windows": len(windows), "infer_s": round(spent, 2), "n_raw": len(zones),
                    "n_stationary": len(hid), "det_thr": thr,
                    **_window_fields(t, windows, applied, max_rows, rf)}


def cached_predict(spec: ModelSpec, rec: dict, n: int, d_loader, cache_dir: Path, w_sha: str):
    path = cache_dir / f"{pred_version()}_{w_sha[:16]}_{rec['cache_sha256'][:16]}.json"
    if path.is_file():
        doc = json.loads(path.read_text()); return doc["events"], {**doc["meta"], "cached": True}
    ev, meta = predict(spec, d_loader())
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"events": ev, "meta": meta}))
    return ev, meta


# ---------- метрики ----------

def match_cfgs(cfg: dict, rec: dict) -> dict[str, MatchConfig]:
    out = {}
    for name, params in cfg["match"].items():
        out[name] = MatchConfig(**{**params, "min_dx_m": rec["dx_m"], "min_dt_s": rec["dt_s"]})
    return out


def legacy_hit(src: list[dict], tgt: list[dict], mc: MatchConfig):
    """Как eval_real.hit_rate (многие-к-одному) — только для сверки со старыми цифрами."""
    from ml_common.loro.matching import pair_score
    if not src:
        return None
    return sum(any(pair_score(s, g, mc) > 0 for g in tgt) for s in src) / len(src)


def score(preds, golds, rec, cfg) -> dict:
    out = {}
    for name, mc in match_cfgs(cfg, rec).items():
        out[name] = event_metrics(preds, golds, hours=rec["hours"], km=rec["km"], cfg=mc)
    prim = cfg["match"][cfg["primary_match"]]
    pm = MatchConfig(**{**prim, "min_dx_m": rec["dx_m"], "min_dt_s": rec["dt_s"]})
    out["legacy_hit"] = {"recall": legacy_hit(golds, preds, pm), "precision": legacy_hit(preds, golds, pm)}
    return out


def analyst_score(preds, marks) -> dict | None:
    if not marks:
        return None
    false_regions = [m for m in marks if m["kind"] == "false_zone"]
    positives = [m for m in marks if m["kind"] in ("real", "missed")]
    return {"n_false_zone": len(false_regions), "n_positive": len(positives),
            "preds_in_false_zone": hits_any(preds, false_regions),
            "positives_found": sum(any(overlaps(p, g) for p in preds) for g in positives),
            "note": "отметки аналитиков МГТС — только eval; false_zone поставлена на зону другой модели"}


def summarize(rows: list[dict], cfg: dict) -> dict:
    """По модели и источнику эталона: внутри обучения и OOS отдельно.

    macro — среднее ± σ по записям. Основной ДИ pooled — кластерный bootstrap по записям.
    Прежний ДИ по событиям остаётся вторичным полем ci_event. Меньше двух записей — ДИ = None.
    Компаратор (role=comparator или in_criteria=false) в критерии приёмки не входит.
    """
    bcfg = cfg["bootstrap"]; prim = cfg["primary_match"]
    groups: dict = {}
    for r in rows:
        eligible_row = r.get("role") != "comparator" and bool(r.get("in_criteria", True))
        for gname, gm in (r.get("gold") or {}).items():
            if prim not in (gm or {}):
                continue
            key = (r["model"], gname, r["sample"])
            groups.setdefault(key, []).append((r["record"], gm[prim], eligible_row))
    out = {}
    for (model, gname, sample), items in sorted(groups.items()):
        macro = {}
        for k in ("recall", "precision", "f1", "far_per_h_km"):
            vals = [m[k] for _n, m, _e in items if m[k] is not None]
            macro[k] = None if not vals else {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}
        ph = sum((list(m["_pred_hit"]) for _n, m, _e in items), [])
        gh = sum((list(m["_gold_hit"]) for _n, m, _e in items), [])
        tp = int(sum(gh)); n_pred = len(ph); n_gold = len(gh)
        fp = n_pred - int(sum(ph)); expo = sum(m["exposure_h_km"] for _n, m, _e in items)
        per = {int(n): (list(m["_pred_hit"]), list(m["_gold_hit"])) for n, m, _e in items}
        clust = cluster_ci(per, n_boot=int(bcfg["n"]), seed=int(cfg["seed"]), alpha=float(bcfg["alpha"]))
        event = bootstrap_ci(ph, gh, n_boot=int(bcfg["n"]), seed=int(cfg["seed"]), alpha=float(bcfg["alpha"]))
        pooled = {"tp": tp, "n_pred": n_pred, "n_gold": n_gold,
                  "recall": tp / n_gold if n_gold else None, "precision": sum(ph) / n_pred if n_pred else None,
                  "far_per_h_km": fp / expo if expo else None,
                  "precision_ci": clust["precision_ci"], "recall_ci": clust["recall_ci"], "f1_ci": clust["f1_ci"],
                  "ci_method": clust["ci_method"], "n_records_ci": clust["n_records"],
                  "ci_event": {"ci_method": "event_bootstrap",
                               "note": "вторичный интервал: ресемпл событий; события одной записи зависимы, интервал заужен",
                               "precision_ci": event["precision_ci"], "recall_ci": event["recall_ci"],
                               "f1_ci": event["f1_ci"], "n_boot": event["n_boot"], "seed": event["seed"]}}
        if clust.get("note"):
            pooled["ci_note"] = clust["note"]
        p, rr = pooled["precision"], pooled["recall"]
        pooled["f1"] = None if p is None or rr is None else (0.0 if p + rr == 0 else 2 * p * rr / (p + rr))
        out.setdefault(model, {}).setdefault(gname, {})[sample] = {
            "records": [n for n, _m, _e in items], "macro": macro, "pooled": pooled,
            "criteria_eligible": sample == "out_of_sample" and gname in cfg.get("criteria_gold", ["spatial_z", "analyst"])
            and all(e for _n, _m, e in items)}
    return out


def paired_report(rows: list[dict], cfg: dict) -> list[dict]:
    """Пары comparisons: разница F1 на общих записях OOS, одни и те же реплики.

    Эталоны — spatial_z и, если по этой паре есть попадания, analyst (отметки real/missed).
    """
    pairs = cfg.get("comparisons") or []
    if not pairs:
        return []
    prim = cfg["primary_match"]; bcfg = cfg["bootstrap"]
    by: dict[tuple[str, str], dict[int, tuple]] = {}
    for r in rows:
        if r.get("sample") != "out_of_sample":
            continue
        for gname, gm in (r.get("gold") or {}).items():
            if gname not in ("spatial_z", "analyst"):
                continue
            m = (gm or {}).get(prim) or {}
            if "_pred_hit" not in m or "_gold_hit" not in m:
                continue
            by.setdefault((r["model"], gname), {})[int(r["record"])] = (list(m["_pred_hit"]), list(m["_gold_hit"]))
    out = []
    for pair in pairs:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        a, b = pair
        for gname in ("spatial_z", "analyst"):
            if (a, gname) not in by and (b, gname) not in by:
                continue
            diff = paired_f1_diff(by.get((a, gname), {}), by.get((b, gname), {}),
                                  n_boot=int(bcfg["n"]), seed=int(cfg["seed"]), alpha=float(bcfg["alpha"]))
            out.append({"a": a, "b": b, "gold": gname, **diff})
    return out


# ---------- прогон ----------

def model_specs(cfg: dict) -> list[ModelSpec]:
    """Спецификации моделей. У kind=service weights — путь к manifest.json: его sha256 и есть хеш весов."""
    out = []
    for m in cfg.get("models", []):
        role = str(m.get("role") or "candidate")
        in_criteria = bool(m["in_criteria"]) if "in_criteria" in m else role != "comparator"
        out.append(ModelSpec(
            name=m["name"], kind=m["kind"], weights=Path(m["weights"]),
            train_records=tuple(m.get("train_records") or ()), note=m.get("note", ""), family=m.get("family", ""),
            role=role, in_criteria=in_criteria, service_model=str(m.get("service_model") or ""),
            models_dir=str(m.get("models_dir") or ""), oos_note=str(m.get("oos_note") or "")))
    return out


def evaluate(cfg: dict, out: Path, *, only_models=None, only_records=None) -> dict:
    seed = int(cfg["seed"]); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
    recs = load_records(cfg)
    # отметки аналитиков: только eval
    raw_rows, excluded, marks_files, notes = [], {}, [], []
    for p in discover(cfg.get("analyst_marks", []), cfg.get("analyst_marks_dirs", [])):
        if not p.is_file():
            marks_files.append({"path": str(p), "missing": True}); continue
        rows = load_rows(p); kept, why = filter_marks(rows)
        marks_files.append({"path": str(p), "sha256": sha256_file(p), "rows": len(rows), "kept": len(kept)})
        for k, v in why.items():
            excluded[k] = excluded.get(k, 0) + v
        notes += [{k: r.get(k) for k in ("mark_id", "kind", "record", "x0_m", "x1_m", "provenance")}
                  for r in rows if r.get("transcribed") or str(r.get("provenance") or "").upper().startswith("ТРАНСКРИП")]
        raw_rows += kept
    raw_rows, n_dup = dedupe(raw_rows)
    if n_dup:
        excluded["duplicate"] = excluded.get("duplicate", 0) + n_dup
    assert_clean(raw_rows)
    analyst, skipped_marks = to_events(raw_rows, recs)
    legacy_zones = None
    if cfg["gold"].get("fiber_nn_ref"):
        import pickle
        with open(cfg["gold"]["fiber_nn_ref"], "rb") as f:
            legacy_zones = pickle.load(f)
    gold_cache: dict[int, dict] = {}
    data_cache: dict[int, dict] = {}

    def data(n):
        if n not in data_cache:
            data_cache.clear(); data_cache[n] = arrays(recs[n])
        return data_cache[n]

    def golds(n):
        if n not in gold_cache:
            d = data(n); g = {}
            if cfg["gold"].get("spatial_z"):
                g["spatial_z"] = G.spatial_z_gold(d)
            if legacy_zones is not None:
                g["fiber_nn_ref"] = G.zones_gold(legacy_zones[n]["fiber_nn"], d)
            gold_cache[n] = g
        return gold_cache[n]

    w_sha: dict[str, str] = {}
    rows = []
    pred_dir = out / "preds"

    def eval_one(spec: ModelSpec, n: int) -> dict:
        key = str(spec.weights)
        if key not in w_sha:
            w_sha[key] = sha256_file(spec.weights)
        rec = recs[n]
        preds, meta = cached_predict(spec, rec, n, lambda: data(n), pred_dir, w_sha[key])
        sample_note = spec.oos_note
        if spec.role == "comparator" and not sample_note:
            sample_note = COMPARATOR_OOS_NOTE
        row = {"model": spec.name, "family": spec.family, "record": n, "sample": spec.sample(n),
               "loro_fold": spec.loro_fold, "weights_sha256": w_sha[key], "pred": meta,
               "role": spec.role, "in_criteria": spec.in_criteria, "note": spec.note,
               "sample_note": sample_note if spec.role == "comparator" else "",
               "gold": {g: score(preds, ev, rec, cfg) for g, ev in golds(n).items()},
               "analyst": analyst_score(preds, analyst.get(n) or [])}
        for g, m in row["gold"].items():
            row["gold"][g]["n_gold"] = len(golds(n)[g])
        positives = [e for e in (analyst.get(n) or []) if e.get("kind") in ("real", "missed")]
        if positives:
            row["gold"]["analyst"] = score(preds, positives, rec, cfg)
            row["gold"]["analyst"]["n_gold"] = len(positives)
        print(f"[loro] {spec.name} rec {n} {row['sample']} preds {len(preds)} "
              f"R/P(sz)={row['gold'].get('spatial_z', {}).get(cfg['primary_match'], {}).get('recall')}/"
              f"{row['gold'].get('spatial_z', {}).get(cfg['primary_match'], {}).get('precision')} {meta}", flush=True)
        return row

    specs = [s for s in model_specs(cfg) if not only_models or s.name in only_models]
    order = sorted(n for n in recs if not only_records or n in only_records)  # по записям: данные грузятся раз
    for n in order:
        for spec in specs:
            rows.append(eval_one(spec, n))
    loro_meta = []
    for lp in cfg.get("loro_prebuilt", []):
        if only_models and lp["family"] not in only_models:
            continue
        fn = prebuilt_fold_train_fn(lp["pattern"], kind=lp["kind"], family=lp["family"],
                                    weights_name=lp.get("weights_name", "unet_rcnn_v2.pt"))
        res = run_loro(recs, fn, lambda s, k: {"row": eval_one(s, k)}, seed=seed, only=order)
        for r in res:
            rows.append({**r["row"], "model": lp["family"] + "@LORO"})
        loro_meta.append({**lp, "folds": [r["fold"] for r in res], "note": lp.get("note", "")})
    # компактные строки для отчёта: массивы попаданий только в полном JSON
    state = git_state()
    report = {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": state["git_sha"], "git_dirty": state["git_dirty"],
        "git_merge_parents": state["git_merge_parents"], "git_merge_head": state["git_merge_head"],
        "seed": seed, "pred_version": pred_version(), "no_windows": NO_WINDOWS,
        "config": cfg, "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        "records": {str(n): {k: v for k, v in r.items() if k != "path"} | {"cache": Path(r["path"]).name}
                    for n, r in recs.items()},
        "weights_sha256": w_sha,
        "gold_sources": {
            "spatial_z": "псевдорамки Spatial Z из данных (правило, на котором учились все unet_rcnn) — согласие с правилом, не независимый эталон",
            "fiber_nn_ref": "зоны fiber_nn после фильтра стационарности — согласие моделей (так считалось 0,26±0,18), справочно",
            "analyst": "отметки аналитиков МГТС, только оценка; unclear и рамки T-ZAK исключены",
        },
        "analyst_marks": {"files": marks_files, "excluded": excluded, "skipped": skipped_marks,
                          "notes_not_gold": notes,
                          "per_record": {str(n): len(v) for n, v in analyst.items()}},
        "rows": rows, "summary": summarize(rows, cfg), "paired": paired_report(rows, cfg),
        "loro_prebuilt": loro_meta,
        "legacy_reference": cfg.get("legacy_reference"),
    }
    syn = cfg.get("synthetic") or {}
    if syn.get("dir") and (not only_models or set(syn.get("models", [])) & set(only_models)):
        report["synthetic"] = evaluate_synth(syn, cfg, specs, pred_dir)
    return report


def evaluate_synth(syn: dict, cfg: dict, specs: list[ModelSpec], pred_dir: Path) -> dict:
    """Синтетика dts_synth по уже сгенерированным кэшам (X/T/ev/valid/x/t). Вне критериев приёмки."""
    from fiber.denoise.dsp import median_x
    from fiber.quality import quality_mask

    files = sorted(Path(syn["dir"]).glob("seq*.npz"))[: int(syn.get("limit", 10))]
    names = set(syn.get("models", []))
    out = {"in_criteria": False, "label": "SYNTH — не входит в критерии T-2.3 (решение пользователя 24.10)",
           "dir": syn["dir"], "files": [f.name for f in files], "rows": []}
    prim = cfg["primary_match"]
    for spec in specs:
        if spec.name not in names:
            continue
        ph, gh, recs_out = [], [], []
        w = sha256_file(spec.weights)
        for f in files:
            with np.load(f) as z:
                raw = np.asarray(z["T"], np.float32); x = np.asarray(z["x"], float); t = np.asarray(z["t"], float)
                ev = np.asarray(z["ev"]); valid = np.asarray(z["valid"], bool)
            v = quality_mask(raw)["valid"] & valid
            d = {"raw": raw, "x": x, "t": t, "clean": median_x(raw, v), "valid": v}
            rec = {"cache_sha256": sha256_file(f), "hours": (t[-1] - t[0]) / 3600, "km": (x[-1] - x[0]) / 1000,
                   "dx_m": float(np.median(np.diff(x))), "dt_s": float(np.median(np.diff(t)))}
            preds, meta = cached_predict(spec, rec, 0, lambda: d, pred_dir, w)
            m = score(preds, G.synth_gold(ev, x, t), rec, cfg)[prim]
            ph += m["_pred_hit"]; gh += m["_gold_hit"]
            recs_out.append({"file": f.name, "recall": m["recall"], "precision": m["precision"],
                             "n_gold": m["n_gold"], "n_pred": m["n_pred"]})
        n_g, n_p = len(gh), len(ph)
        out["rows"].append({"model": spec.name, "weights_sha256": w, "per_file": recs_out,
                            "pooled": {"recall": sum(gh) / n_g if n_g else None,
                                       "precision": sum(ph) / n_p if n_p else None,
                                       **bootstrap_ci(ph, gh, n_boot=cfg["bootstrap"]["n"], seed=cfg["seed"])}})
        print(f"[loro][SYNTH] {spec.name} {out['rows'][-1]['pooled']}", flush=True)
    return out


def strip_hits(obj):
    if isinstance(obj, dict):
        return {k: strip_hits(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_hits(v) for v in obj]
    return obj


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--models", default="", help="через запятую: только эти модели/семейства LORO")
    ap.add_argument("--records", default="", help="через запятую: только эти записи (фолды LORO те же)")
    ap.add_argument("--no-windows", action="store_true",
                    help="unet/rcnn: запись целиком, без окон (только харнесс; kind=service — как раньше)")
    a = ap.parse_args()
    global NO_WINDOWS
    NO_WINDOWS = bool(a.no_windows)
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    cfg = json.loads(a.config.read_text(encoding="utf-8"))
    a.out.mkdir(parents=True, exist_ok=True)
    only = [s for s in a.models.split(",") if s] or None
    report = evaluate(cfg, a.out, only_models=only,
                      only_records=[int(s) for s in a.records.split(",") if s] or None)
    (a.out / "report_full.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, default=float))
    (a.out / "report.json").write_text(json.dumps(strip_hits(report), ensure_ascii=False, indent=1, default=float))
    from ml_common.loro.report_md import render
    (a.out / "report.md").write_text(render(strip_hits(report)), encoding="utf-8")
    print(f"wrote {a.out / 'report.json'}", flush=True)


if __name__ == "__main__":
    main()
