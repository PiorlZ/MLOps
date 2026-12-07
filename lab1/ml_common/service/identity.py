"""Sha кода, который health отдаёт как implementation_sha."""
from __future__ import annotations

import os

from ml_common.events import code_sha


SHA_FILE_DEFAULT = "/app/IMPLEMENTATION_SHA"


def _hex40(value: str) -> str | None:
    value = value.strip().lower()
    if len(value) == 40 and all(char in "0123456789abcdef" for char in value):
        return value
    return None


def implementation_sha() -> str:
    """Sha кода: DTS_IMPLEMENTATION_SHA, GIT_SHA, файл сборки образа, иначе git/код.

    Порядок: env DTS_IMPLEMENTATION_SHA (deploy-ml.sh) → env GIT_SHA →
    файл $DTS_IMPLEMENTATION_SHA_FILE (по умолчанию /app/IMPLEMENTATION_SHA,
    пишет Dockerfile.ml-runner из build-arg GIT_SHA) → code_sha().
    """
    for name in ("DTS_IMPLEMENTATION_SHA", "GIT_SHA"):
        found = _hex40(os.environ.get(name, ""))
        if found:
            return found
    path = os.environ.get("DTS_IMPLEMENTATION_SHA_FILE", SHA_FILE_DEFAULT)
    try:
        with open(path, encoding="utf-8") as handle:
            found = _hex40(handle.read())
    except OSError:
        found = None
    if found:
        return found
    return code_sha()


def listen_port() -> int:
    raw = os.environ.get("APP_PORT", "8082").strip()
    try:
        port = int(raw)
    except ValueError:
        return 8082
    if port < 1 or port > 65535:
        return 8082
    return port
