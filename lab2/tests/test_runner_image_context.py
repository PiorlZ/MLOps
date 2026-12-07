"""Контекст образа ml-runner: наследие ens_gen2 не копируется. Без docker и TestClient."""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXCLUDED = (
    "field_ensemble/dts/infer.py",
    "fiber/api.py",
    "ml_common/cli.py",
)
NEEDED = (
    "ml_common/service/app.py",
    "fiber/pipeline.py",
    "field_ensemble/dts/__init__.py",
    "solutions/larpathon/mgts_anomaly.py",
)

# -I сбрасывает PYTHONPATH, поэтому изоляция: -P -s и PYTHONPATH=корень имитации.
CHILD = r"""
import os
import sys
from pathlib import Path

repo = Path(os.environ["REPO_ROOT"]).resolve()
app = Path(os.environ["APP_ROOT"]).resolve()
bad = []
for entry in sys.path:
    if not entry:
        bad.append("<empty>")
        continue
    resolved = Path(entry).resolve()
    if resolved == repo or repo in resolved.parents:
        bad.append(str(resolved))
if bad:
    raise SystemExit("repo on sys.path: " + ", ".join(bad))

import ml_common.service.app as m

if Path(m.__file__).resolve().is_relative_to(repo):
    raise SystemExit("app imported from repo: " + m.__file__)
if not Path(m.__file__).resolve().is_relative_to(app):
    raise SystemExit("app imported from " + m.__file__)
assert m.app is not None

from fastapi import HTTPException
from ml_common.service.catalog import health_summary, models_document
from ml_common.service.detect import resolve_model
from ml_common.service.weights import probe_ens_gen2

for name in ("ens_gen2", "dts_gen2"):
    try:
        resolve_model(name)
    except HTTPException as exc:
        if exc.status_code != 422:
            raise SystemExit(f"{name} -> {exc.status_code} {exc.detail}")
    except ImportError as exc:
        raise SystemExit(f"{name} ImportError {exc}") from exc
    else:
        raise SystemExit(f"{name} did not raise")

if resolve_model("unet_rcnn") != "unet_rcnn":
    raise SystemExit("unet_rcnn")
# Код модели по умолчанию unet_rcnn@463c700b549a: detect.py и infer.py импортируют его лениво.
import ml_common.unet_rcnn.infer  # noqa: F401
import fiber.anomaly.detect, fiber.anomaly.evidence, fiber.classify.rules  # noqa: E401,F401
import fiber.denoise.dsp, fiber.grid, fiber.quality  # noqa: E401,F401
from ml_common.service.catalog import card_document

if card_document("unet_rcnn").get("key") != "unet_rcnn":
    raise SystemExit("card unet_rcnn")
health = health_summary()
if "default_model" not in health:
    raise SystemExit("health " + repr(health))
document = models_document(probe_ens_gen2())
if "models" not in document:
    raise SystemExit("models")
# dts.infer не импортируем: field_ensemble не на sys.path образа (путь добавляет только адаптер),
# поэтому ModuleNotFoundError был бы и с файлом. Настоящая проверка — файла нет в контексте.
for mod in ("fiber.api", "ml_common.cli"):
    try:
        __import__(mod)
    except ModuleNotFoundError:
        continue
    raise SystemExit("imported " + mod)
print("ok")
"""


def _glob(pattern: str) -> str:
    index = 0
    parts: list[str] = []
    while index < len(pattern):
        if pattern.startswith("**/", index):
            parts.append("(?:.*/)?")
            index += 3
            continue
        if pattern.startswith("**", index):
            parts.append(".*")
            index += 2
            continue
        char = pattern[index]
        if char == "*":
            parts.append("[^/]*")
        elif char == "?":
            parts.append("[^/]")
        else:
            parts.append(re.escape(char))
        index += 1
    return "".join(parts)


def _compile(pattern: str) -> re.Pattern[str]:
    # Имитация следует gitignore: шаблон без «/» матчится на любой глубине.
    # Docker привязывает такой шаблон к корню контекста. Имитация строже.
    pattern = pattern.lstrip("/")
    if pattern.endswith("/"):
        pattern = pattern[:-1]
    body = _glob(pattern)
    if "/" not in pattern and "**" not in pattern:
        body = rf"(?:^|/){body}"
    return re.compile(rf"^{body}$")


def _rules(text: str) -> list[tuple[bool, re.Pattern[str]]]:
    rules = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negate = line.startswith("!")
        pattern = line[1:].strip() if negate else line
        if pattern:
            rules.append((negate, _compile(pattern)))
    return rules


def _ignored(rel: str, rules: list[tuple[bool, re.Pattern[str]]]) -> bool:
    parts = rel.strip("/").split("/")
    prefixes = ["/".join(parts[:size]) for size in range(1, len(parts) + 1)]
    ignored = False
    for negate, regex in rules:
        if any(regex.match(prefix) for prefix in prefixes):
            ignored = not negate
    return ignored


def _copy_instructions(text: str) -> list[tuple[list[str], str]]:
    found = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line.upper().startswith("COPY ") or "--from" in line:
            continue
        tokens = shlex.split(line)
        args: list[str] = []
        index = 1
        while index < len(tokens):
            token = tokens[index]
            if token.startswith("--"):
                index += 1 if "=" in token else 2
                continue
            args.append(token)
            index += 1
        if len(args) >= 2:
            found.append((args[:-1], args[-1]))
    return found


def _copy_tree(src: Path, src_rel: str, dest: Path, rules: list[tuple[bool, re.Pattern[str]]]) -> None:
    if _ignored(src_rel, rules):
        return
    for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
        rel_dir = Path(dirpath).relative_to(REPO).as_posix()
        kept = []
        for name in dirnames:
            full = Path(dirpath) / name
            if full.is_symlink() or _ignored(f"{rel_dir}/{name}", rules):
                continue
            kept.append(name)
        dirnames[:] = kept
        for name in filenames:
            full = Path(dirpath) / name
            rel = f"{rel_dir}/{name}"
            if full.is_symlink() or _ignored(rel, rules):
                continue
            target = dest / Path(rel).relative_to(src_rel)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(full, target)


def _place(src_rel: str, dest: str, app: Path, outside: Path, rules, multi: bool) -> None:
    src = REPO / src_rel
    if not src.exists():
        raise AssertionError(src_rel)
    absolute = dest.startswith("/")
    root = outside if absolute else app
    rel_dest = dest.lstrip("/") if absolute else (dest[2:] if dest.startswith("./") else dest)
    into_dir = multi or dest.endswith("/") or rel_dest in {"", "."} or src.is_dir()
    target = root if rel_dest in {"", "."} else root / rel_dest
    if src.is_dir():
        _copy_tree(src, src_rel.strip("/"), target, rules)
        return
    if _ignored(src_rel, rules) or src.is_symlink():
        return
    outfile = target / src.name if into_dir else target
    outfile.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, outfile)


def _image(tmp: Path) -> Path:
    app = tmp / "app"
    outside = tmp / "outside"
    app.mkdir()
    rules = _rules((REPO / ".dockerignore").read_text(encoding="utf-8"))
    copies = _copy_instructions((REPO / "Dockerfile.ml-runner").read_text(encoding="utf-8"))
    assert copies, "Dockerfile.ml-runner has no COPY"
    for sources, dest in copies:
        for src in sources:
            _place(src, dest, app, outside, rules, len(sources) > 1)
    return app


def test_runner_context_drops_ens_legacy_and_imports(tmp_path: Path) -> None:
    for rel in EXCLUDED:
        assert (REPO / rel).is_file(), rel
    app = _image(tmp_path)
    for rel in EXCLUDED:
        assert not (app / rel).exists(), rel
    for rel in NEEDED:
        assert (app / rel).is_file(), rel
    assert not (app / "usr" / "local" / "bin" / "ml-runner-entrypoint").exists()

    models = tmp_path / "models"
    models.mkdir()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(app)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["DTS_MODELS_DIR"] = str(models)
    env["REPO_ROOT"] = str(REPO)
    env["APP_ROOT"] = str(app)
    env.pop("DTS_CATALOG_DIR", None)
    env.pop("DTS_ENABLE_UNET_RCNN_V2", None)
    env.pop("DTS_UNET_RCNN_DIR", None)
    env.pop("DTS_WEIGHTS_ROOT", None)
    proc = subprocess.run(
        [sys.executable, "-P", "-s", "-c", CHILD],
        cwd=app,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "ok" in proc.stdout


def test_app_module_sources_are_ml_service_not_fiber_api() -> None:
    """Четыре источника модуля — ml_common.service.app:app, не fiber.api. Без docker.

    Импорт этого модуля в имитации контекста уже делает тест выше (CHILD, Dockerfile.ml-runner).
    """
    expected = "ml_common.service.app:app"
    runner = (REPO / "Dockerfile.ml-runner").read_text(encoding="utf-8")
    entry = (REPO / "ops/ml-runner-entrypoint.sh").read_text(encoding="utf-8")
    compose = (REPO / "compose.ml.yaml").read_text(encoding="utf-8")
    image = (REPO / "Dockerfile.ml").read_text(encoding="utf-8")
    found = {
        "Dockerfile.ml-runner ENV": re.findall(r"DTS_APP_MODULE=([^\s\\]+)", runner),
        "entrypoint default": re.findall(r"DTS_APP_MODULE:-([^}]+)", entry),
        "compose.ml.yaml default": re.findall(r"DTS_APP_MODULE:-([^}]+)", compose),
        "Dockerfile.ml CMD": re.findall(r'CMD \["uvicorn", "([^"]+)"', image),
    }
    for name, values in found.items():
        assert values == [expected], name
        assert not any(value.startswith("fiber.api") for value in values), name
