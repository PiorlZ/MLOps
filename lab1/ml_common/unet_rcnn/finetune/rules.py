# ruff: noqa: E401, E702
"""Полосы строк и вердикт gate. Без torch: и train_ft, и gate берут константы отсюда.

Хвост train-записи — две полосы по 10 %:
  train [0, cut), val [cut+GAP, cut2), test [cut2+GAP, end).
Чекпоинт выбирается по val, precision_rec* в gate считается по test.
"""
from __future__ import annotations

# val и test — по 10 % строк; GAP между train|val и val|test не входит ни в обучение, ни в метрику.
VAL_FRAC, TEST_FRAC, GAP = 0.1, 0.1, 8
BAND_FRAC = VAL_FRAC

TOL = 0.002  # метрики на псевдометках близки к 1, поэтому допуск узкий
THRESHOLDS = {
    "holdout_recall": {"rule": "candidate >= current - tol", "tol": TOL},
    "holdout_ap": {"rule": "candidate >= current - tol", "tol": TOL},
    "precision_rec1": {"rule": "candidate >= current - tol", "tol": TOL},
    "precision_rec6": {"rule": "candidate >= current - tol", "tol": TOL},
    "marks_missed_recall": {"rule": "candidate >= current (если есть holdout-отметки)", "tol": 0.0},
    "marks_false_rate": {"rule": "candidate <= current (если есть holdout-отметки)", "tol": 0.0},
}
MARK_CHECKS = ("marks_missed_recall", "marks_false_rate")
# Почему проверка не применялась, если метрика None.
NA_WHY = {
    "marks_missed_recall": "нет holdout-отметок «пропущено»/«реальная»",
    "marks_false_rate": "нет holdout-отметок «ложная зона»",
    "precision_rec1": "нет precision на test-полосе 1.csv",
    "precision_rec6": "нет precision на test-полосе 6.csv",
    "holdout_recall": "нет holdout-записи или recall не посчитан",
    "holdout_ap": "нет holdout-записи или AP не посчитан",
}


def split_rows(h: int) -> tuple[int, int]:
    """cut, cut2: val — [cut+GAP, cut2), test — [cut2+GAP, h)."""
    h = int(h)
    cut = int(h * (1 - VAL_FRAC - TEST_FRAC))
    cut2 = int(h * (1 - TEST_FRAC))
    return cut, cut2


def band_bounds(h: int) -> dict:
    cut, cut2 = split_rows(h)
    return {
        "rows": int(h), "cut": cut, "cut2": cut2, "gap": GAP,
        "train": [0, cut], "val": [cut + GAP, cut2], "test": [cut2 + GAP, int(h)],
    }


def row_split_spec() -> dict:
    return {
        "band_frac": BAND_FRAC, "gap": GAP,
        "train": "[0, cut)", "val": "[cut+GAP, cut2)", "test": "[cut2+GAP, end)",
    }


def _na_why(key: str) -> str:
    return NA_WHY.get(key, "метрика None — проверка не применяется")


def decide(cur: dict, cand: dict, allow_no_marks: bool = False) -> dict:
    """Вердикт по уже посчитанным метрикам. None → status n/a, это не pass.

    ACCEPTED — все применимые проверки pass и сработала хотя бы одна проверка по отметкам.
    Без отметок и без allow_no_marks — отказ. С флагом и без отметок — принятие со статусом marks n/a.
    """
    checks = {}
    for k, th in THRESHOLDS.items():
        a, b = cur.get(k), cand.get(k)
        if a is None or b is None:
            checks[k] = {
                "current": a, "candidate": b, "status": "n/a", "pass": False, "note": _na_why(k),
            }
            continue
        ok = b <= a + th["tol"] if k == "marks_false_rate" else b >= a - th["tol"]
        checks[k] = {
            "current": round(float(a), 5), "candidate": round(float(b), 5), "delta": round(float(b - a), 5),
            "status": "pass" if ok else "fail", "pass": bool(ok), "rule": th["rule"], "tol": th["tol"],
        }
    not_applied = [{"check": k, "why": c["note"]} for k, c in checks.items() if c["status"] == "n/a"]
    applicable_ok = all(c["status"] == "pass" for c in checks.values() if c["status"] != "n/a")
    marks_checks = "applied" if any(checks[k]["status"] != "n/a" for k in MARK_CHECKS) else "n/a"
    if not applicable_ok:
        accepted, line, verdict = False, "REJECTED", "отклонён — остаётся текущая версия"
    elif marks_checks == "n/a" and not allow_no_marks:
        accepted = False
        line = "REJECTED: no analyst marks applicable"
        verdict = "отклонён: нет применимых отметок аналитиков"
    elif marks_checks == "n/a":
        accepted = True
        line = "ACCEPTED (marks n/a)"
        verdict = "принят (отметки аналитиков n/a)"
    else:
        accepted, line, verdict = True, "ACCEPTED", "принят"
    return {
        "accepted": accepted, "line": line, "verdict": verdict, "marks_checks": marks_checks,
        "not_applied": not_applied, "checks": checks, "allow_no_marks": bool(allow_no_marks),
    }


def reject_same_sha(report: dict) -> dict:
    """Одинаковые веса заменять нечем: это fail, даже если метрики сошлись."""
    checks = dict(report["checks"])
    checks["changed"] = {
        "status": "fail", "pass": False,
        "note": "кандидат совпадает с текущей версией (sha256) — заменять нечего",
    }
    out = dict(report, checks=checks, accepted=False)
    if str(out["line"]).startswith("ACCEPTED"):
        out["line"] = "REJECTED"
    out["verdict"] = "отклонён — кандидат совпадает с текущей версией"
    return out


def stdout_lines(report: dict) -> list[str]:
    lines = []
    for k, c in report["checks"].items():
        label = {"pass": "PASS", "fail": "FAIL", "n/a": "N/A"}[c["status"]]
        if "current" in c or "candidate" in c:
            line = f"{label}  {k:<22} current {c.get('current')}  candidate {c.get('candidate')}"
        else:
            line = f"{label}  {k:<22} {c.get('note') or ''}".rstrip()
        if c["status"] == "n/a":
            line += f"  — {c.get('note') or ''}"
        lines.append(line)
    if report["not_applied"]:
        lines.append("не применялись:")
        for item in report["not_applied"]:
            lines.append(f"  {item['check']}: {item['why']}")
    lines.append(report["line"])
    return lines
