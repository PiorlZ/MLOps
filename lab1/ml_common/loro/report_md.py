# ruff: noqa: E701, E702
"""Таблицы markdown из отчёта dts-loro-report/1 (без массивов попаданий)."""
from __future__ import annotations


def _f(v, d=2):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{d}f}"
    return str(v)


def _ms(m):
    return "—" if not m else f"{m['mean']:.2f} ± {m['std']:.2f} (n={m['n']})"


def _ci(c, n_records=None):
    """Кластерный интервал. Меньше двух записей — «н/д (1 запись)», не вырожденный ноль."""
    if c:
        return f"[{c[0]:.2f}; {c[1]:.2f}]"
    if n_records == 1:
        return "н/д (1 запись)"
    return "—"


def _sample(sample: str) -> str:
    return "**OOS**" if sample == "out_of_sample" else "внутри"


def _row_line(r, prim) -> str:
    sz = (r["gold"].get("spatial_z") or {}).get(prim, {})
    fn = r["gold"].get("fiber_nn_ref") or {}
    fnp = fn.get(prim, {})
    a = r.get("analyst")
    name = r["model"] + (f" (фолд {r['loro_fold']})" if r.get("loro_fold") else "")
    analyst = "—" if not a else f"{a['preds_in_false_zone']}/{a['n_false_zone']}"
    return "| {m} | {n} | {s} | {np} | {ng} | {r} | {p} | {f1} | {far} | {dl} | {fr} | {fp} | {fl} | {an} |".format(
        m=name, n=r["record"], s=_sample(r["sample"]), np=sz.get("n_pred", "—"), ng=sz.get("n_gold", "—"),
        r=_f(sz.get("recall")), p=_f(sz.get("precision")), f1=_f(sz.get("f1")),
        far=_f(sz.get("far_per_h_km"), 1), dl=_f(sz.get("delay_s_median"), 0),
        fr=_f(fnp.get("recall")), fp=_f(fnp.get("precision")),
        fl=_f((fn.get("legacy_hit") or {}).get("recall")), an=analyst)


def _summary_lines(rep: dict, names: set[str]) -> list[str]:
    lines = [
        "| модель | эталон | выборка | записи | R macro | P macro | F1 macro | R pooled [95% CI] | P pooled [95% CI] | F1 pooled [CI] | FAR/ч·км pooled | в критерии |",
        "|---|---|---|---|---|---|---|---|---|---|---:|---|",
    ]
    for model, by_g in rep["summary"].items():
        if model not in names:
            continue
        for g, by_s in by_g.items():
            for s, v in by_s.items():
                p = v["pooled"]
                mac = v["macro"]
                nrec = p.get("n_records_ci", len(v["records"]))
                lines.append(
                    f"| {model} | {g} | {_sample(s)} | {v['records']} | "
                    f"{_ms(mac['recall'])} | {_ms(mac['precision'])} | {_ms(mac['f1'])} | "
                    f"{_f(p['recall'])} {_ci(p.get('recall_ci'), nrec)} | "
                    f"{_f(p['precision'])} {_ci(p.get('precision_ci'), nrec)} | "
                    f"{_f(p['f1'])} {_ci(p.get('f1_ci'), nrec)} | "
                    f"{_f(p['far_per_h_km'], 1)} | {'да' if v['criteria_eligible'] else 'нет'} |")
    return lines


def render(rep: dict) -> str:
    prim = rep["config"]["primary_match"]
    mc = rep["config"]["match"][prim]
    comp = {r["model"] for r in rep["rows"] if r.get("role") == "comparator"}
    cand_rows = [r for r in rep["rows"] if r["model"] not in comp]
    cand_names = {r["model"] for r in cand_rows}
    dirty = "грязное дерево" if rep.get("git_dirty") else "чистое дерево"
    extra = ""
    parents = rep.get("git_merge_parents") or []
    if parents:
        extra += ", родители слияния " + ", ".join(f"`{p[:12]}`" for p in parents)
    if rep.get("git_merge_head"):
        extra += f", MERGE_HEAD `{str(rep['git_merge_head'])[:12]}` (незакоммиченное слияние)"
    lines = [
        f"# T-LORO — отчёт `{rep['schema']}`", "",
        f"git `{rep['git_sha']}` ({dirty}){extra}, seed {rep['seed']}, {rep['created_utc']}, матчинг `{prim}` {mc}.", "",
        "Эталон `spatial_z` — псевдорамки правила Spatial Z (на нём учились все unet_rcnn): метрика — согласие с правилом.",
        "`fiber_nn_ref` — согласие с другой моделью. Ни то, ни другое не независимая разметка.", "",
        "Основной 95% ДИ — кластерный bootstrap по записям (ресемплируются записи, не события). "
        "Поле `ci_event` — вторичный bootstrap по событиям: события одной записи зависимы, этот интервал заужен. "
        "При менее чем двух записях кластерный ДИ не строится: «н/д (1 запись)».", "",
        "## Модель × запись", "",
        "| модель | запись | выборка | предсказаний | эталон sz | R sz | P sz | F1 sz | FAR/ч·км | задержка, с | R fnn | P fnn | R fnn (как раньше) | аналитик: в false_zone |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in cand_rows:
        lines.append(_row_line(r, prim))
    lines += ["", "## Итог по моделям", ""]
    lines += _summary_lines(rep, cand_names)
    if comp:
        lines += ["", "## Компаратор (не кандидат)", "",
                  "Не входит в критерии приёмки (`in_criteria: false`). Все записи считаются OOS.",
                  "Фоны синтетики взяты из этих записей.", ""]
        seen = set()
        for r in rep["rows"]:
            if r["model"] not in comp:
                continue
            for text in (r.get("note"), r.get("sample_note")):
                if text and text not in seen and text != "фоны синтетики взяты из этих записей":
                    seen.add(text)
                    lines.append(text)
        if seen:
            lines.append("")
        lines += ["| модель | запись | выборка | пометка | предсказаний | R sz | P sz | F1 sz | в критерии |",
                  "|---|---|---|---|---:|---:|---:|---:|---|"]
        for r in rep["rows"]:
            if r["model"] not in comp:
                continue
            sz = (r["gold"].get("spatial_z") or {}).get(prim, {})
            mark = r.get("sample_note") or "фоны синтетики взяты из этих записей"
            lines.append(
                f"| {r['model']} | {r['record']} | **OOS** | {mark} | {sz.get('n_pred', '—')} | "
                f"{_f(sz.get('recall'))} | {_f(sz.get('precision'))} | {_f(sz.get('f1'))} | нет |")
        lines += ["", "### Итог компаратора", ""]
        lines += _summary_lines(rep, comp)
    paired = rep.get("paired") or []
    if paired:
        lines += ["", "## Парные сравнения (общие записи OOS)", "",
                  "Разница F1 (A−B) на одних и тех же репликах записей.", "",
                  "| A | B | эталон | разница F1 (A−B) | 95% CI | P(A лучше) | записей |",
                  "|---|---|---|---:|---|---:|---:|"]
        for item in paired:
            recs = item.get("records") or []
            lines.append(
                f"| {item['a']} | {item['b']} | {item['gold']} | {_f(item.get('diff'))} | "
                f"{_ci(item.get('ci'), len(recs))} | {_f(item.get('p_a_better'))} | {len(recs)} |")
    syn = rep.get("synthetic")
    if syn:
        lines += ["", f"## {syn['label']}", "", f"Файлы: {len(syn['files'])} из `{syn['dir']}`.", "",
                  "| модель | R pooled [CI] | P pooled [CI] |", "|---|---|---|"]
        for r in syn["rows"]:
            p = r["pooled"]
            lines.append(f"| {r['model']} | {_f(p['recall'])} {_ci(p.get('recall_ci'))} | "
                         f"{_f(p['precision'])} {_ci(p.get('precision_ci'))} |")
    am = rep["analyst_marks"]
    lines += ["", "## Отметки аналитиков (отложенная оценка)", "",
              f"Файлы: {am['files']}",
              f"Исключено: {am['excluded']}; пропущено: {am['skipped']}; по записям: {am['per_record']}", ""]
    return "\n".join(lines) + "\n"
