"""Псевдонимы авторов отметок — та же функция, что в выгрузке сайта, и денайлист аналитиков МГТС.

Выгрузка `/api/v2/training/marks/export` (services/web-api/workbench/operator_marks.py: author_alias) отдаёт
только `author_alias = "a-" + sha256(f"{project}:{author_id or author_name}")[:10]`, где author_id — uuid
пользователя (users.id). Логин в выгрузку не попадает, поэтому регэксп по имени на реальной выгрузке не
срабатывает. Здесь — точная копия функции (тест сверяет с оригиналом) и сборка денайлиста:
- по логинам/именам mgts1, mgts3 (ловит legacy-отметки без author_id);
- по парам (project, user_id) из БД (файл --eval-only-aliases) — основной путь для отметок с author_id.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

MGTS_LOGINS = ("mgts1", "mgts3")
MGTS_ANALYST_RE = re.compile(r"^mgts\d*$", re.I)
ALIAS_RE = re.compile(r"^a-[0-9a-f]{10}$")


def author_alias(project, who):
    """Точная копия workbench.operator_marks.author_alias (проверяется тестом)."""
    if not who:
        return None
    return "a-" + hashlib.sha256(f"{project}:{who}".encode()).hexdigest()[:10]


def login_variants(logins=MGTS_LOGINS) -> list[str]:
    out = []
    for name in logins:
        for v in (name, name.lower(), name.upper()):
            if v not in out:
                out.append(v)
    return out


def _as_list(doc: dict, key: str) -> list:
    """None и отсутствие ключа — пустой список. Не список (в том числе число) — ValueError, не TypeError."""
    if key not in doc or doc[key] is None:
        return []
    value = doc[key]
    if not isinstance(value, list):
        raise ValueError(f"--eval-only-aliases: {key} должен быть списком")
    return value


def load_eval_only(path: Path | None) -> dict:
    """Файл денайлиста: {"aliases": [...], "users": [...]}.

    Пустой файл и пробельный текст — пустой объект, не JSONDecodeError.
    Не объект, битый JSON и не-список aliases/users — ValueError.
    Нет файла и прочая ошибка чтения — ValueError с путём, не FileNotFoundError/OSError.
    """
    if path is None:
        return {"aliases": [], "users": []}
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"--eval-only-aliases: не удалось прочитать {path}") from exc
    if not text.strip():
        return {"aliases": [], "users": []}
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError("--eval-only-aliases: ожидался объект {aliases, users}") from exc
    if not isinstance(doc, dict):
        raise ValueError("--eval-only-aliases: ожидался объект {aliases, users}")
    return {"aliases": _as_list(doc, "aliases"), "users": _as_list(doc, "users")}


def eval_only_entries(path: Path | None) -> int:
    """Сколько псевдонимов и пар (project, user_id) в файле. Ноль — файл пуст."""
    doc = load_eval_only(path)
    return len(doc["aliases"]) + len(doc["users"])


def denylist(projects, logins=MGTS_LOGINS, extra_file: Path | None = None) -> set[str]:
    """Eval-only ключи авторов: сами логины + их псевдонимы во всех проектах + псевдонимы из файла БД.

    Файл: {"aliases": ["a-…"], "users": [{"project": "local", "user_id": "<uuid>"}]} — готовит DevOps/DE
    запросом к users/memberships (username ~ '^mgts\\d*$'); значения не секретны (псевдонимы и uuid).
    """
    keys = set(login_variants(logins))
    for p in projects:
        for v in login_variants(logins):
            keys.add(author_alias(p, v))
    if extra_file is not None:
        doc = load_eval_only(extra_file)
        for a in doc["aliases"]:
            if not ALIAS_RE.match(str(a)):
                raise ValueError(f"не псевдоним a-<sha10>: {a!r}")
            keys.add(str(a))
        for u in doc["users"]:
            if not isinstance(u, dict) or "project" not in u or "user_id" not in u:
                raise ValueError(f"--eval-only-aliases: в users нет project/user_id: {u!r}")
            if u["user_id"] is None or u["user_id"] == "":
                raise ValueError(f"--eval-only-aliases: пустой user_id: {u!r}")
            keys.add(author_alias(u["project"], u["user_id"]))
    return keys
