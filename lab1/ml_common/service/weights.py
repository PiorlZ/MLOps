"""Сверка sha256 выпуска ens_gen2. Содержимое файлов не печатается и не логируется."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

PUBLISHED_CKPT_SHA256 = "d0e60b4c5277effb92ab14c742514f8830d948b0a0ea0f9b7cad004ca419c90e"
PUBLISHED_MODEL_KEY = "ens_gen2@" + PUBLISHED_CKPT_SHA256[:12]
PUBLISHED_THRESHOLD = 0.8579896092424856
DEFAULT_MODELS_DIR = Path("/opt/haklolarp-models")
PRIMARY_FILE = "models_release_gen2/s3_gen2_unet.pt"
RELEASE_FILES = (
    "models_release/det0_unet.pt",
    "models_release/det1_unet.pt",
    "models_release/det2_tcn.pt",
    "models_release/det3_pixel_lgbm.joblib",
    "models_release/eventnet.pt",
    "models_release/lgbm.joblib",
    "models_release/stage1_thresholds.json",
    "models_release_gen2/s3_gen2_unet.pt",
    "models_release_gen2/stage1_thresholds.json",
)
SECRET_NAMES = {".env", ".env.local", "id_rsa", "id_ed25519", "vault.yml", "vault.yaml"}
SECRET_SUFFIXES = {".pem", ".key", ".vault", ".p12", ".pfx"}

_CACHE: tuple | None = None


@dataclass(frozen=True)
class WeightsStatus:
    available: bool
    verified: bool
    model_key: str
    weights_sha256: str
    root: Path | None
    threshold: float
    reason: str


def unavailable(reason: str) -> WeightsStatus:
    return WeightsStatus(
        available=False,
        verified=False,
        model_key="ens_gen2@unavailable",
        weights_sha256="",
        root=None,
        threshold=PUBLISHED_THRESHOLD,
        reason=reason,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_secret_name(path: Path) -> bool:
    name = path.name.lower()
    if name in SECRET_NAMES or name.startswith(".env"):
        return True
    return any(name.endswith(suffix) for suffix in SECRET_SUFFIXES)


def service_code_sha256() -> str:
    """Отпечаток исходников сервиса для manifest.code_sha256. Не git sha."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parent
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def models_dir() -> Path:
    raw = os.environ.get("DTS_MODELS_DIR", "").strip()
    return Path(raw) if raw else DEFAULT_MODELS_DIR


def reset_weights_cache() -> None:
    global _CACHE
    _CACHE = None


def _manifest_of(base: Path) -> Path | None:
    if (base / "manifest.json").is_file():
        return base / "manifest.json"
    if not base.is_dir():
        return None
    preferred = base / PUBLISHED_MODEL_KEY / "manifest.json"
    if preferred.is_file():
        return preferred
    children = sorted(
        path / "manifest.json"
        for path in base.iterdir()
        if path.is_dir() and path.name.startswith("ens_gen2@") and (path / "manifest.json").is_file()
    )
    if len(children) == 1:
        return children[0]
    if len(children) > 1:
        return Path("__ambiguous__")
    return None


def _stamp(base: Path) -> tuple:
    manifest = _manifest_of(base)
    if manifest is None or str(manifest) == "__ambiguous__" or not manifest.is_file():
        return (base.exists(), str(manifest) if manifest is not None else "", None)
    stat = manifest.stat()
    return (True, str(manifest), stat.st_mtime_ns, stat.st_size)


def probe_ens_gen2() -> WeightsStatus:
    """Проверить манифест. Неудача не роняет процесс: fiber остаётся доступен."""
    global _CACHE
    base = models_dir()
    stamp = _stamp(base)
    if _CACHE is not None and _CACHE[0] == str(base) and _CACHE[1] == stamp:
        return _CACHE[2]
    status = _probe(base)
    _CACHE = (str(base), stamp, status)
    return status


def _relative_ok(name: str) -> bool:
    path = Path(name)
    return bool(name) and not path.is_absolute() and ".." not in path.parts and "\\" not in name


def _probe(base: Path) -> WeightsStatus:
    if not base.exists():
        return unavailable("missing")
    manifest_path = _manifest_of(base)
    if manifest_path is not None and str(manifest_path) == "__ambiguous__":
        return unavailable("ambiguous")
    if manifest_path is None or not manifest_path.is_file():
        return unavailable("manifest-missing")
    root = manifest_path.parent
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return unavailable("unreadable")
    artifacts = manifest.get("artifacts_sha256") if isinstance(manifest, dict) else None
    if not isinstance(artifacts, dict) or not artifacts:
        return unavailable("incomplete")
    missing = [name for name in RELEASE_FILES if name not in artifacts]
    if missing:
        return unavailable("incomplete")
    for rel, expected in sorted(artifacts.items()):
        if not isinstance(rel, str) or not isinstance(expected, str) or not _relative_ok(rel):
            return unavailable("unsafe")
        path = root / rel
        if is_secret_name(path):
            return unavailable("unsafe")
        if not path.is_file():
            return unavailable("incomplete")
        try:
            actual = sha256_file(path)
        except OSError:
            return unavailable("unreadable")
        if actual != expected:
            return unavailable("mismatch")
    primary = artifacts.get(PRIMARY_FILE)
    if not isinstance(primary, str) or len(primary) != 64:
        return unavailable("incomplete")
    model_key = str(manifest.get("model_key") or "")
    if model_key != "ens_gen2@" + primary[:12]:
        return unavailable("identity")
    try:
        gen2 = json.loads((root / "models_release_gen2" / "stage1_thresholds.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return unavailable("unreadable")
    if str(gen2.get("ckpt_sha256") or "") != primary:
        return unavailable("identity")
    thresholds = manifest.get("thresholds") if isinstance(manifest.get("thresholds"), dict) else {}
    ens = thresholds.get("ens_gen2") if isinstance(thresholds, dict) else None
    if not isinstance(ens, dict):
        ens = {}
    try:
        threshold = float(ens.get("far_1e-3", PUBLISHED_THRESHOLD))
    except (TypeError, ValueError):
        threshold = PUBLISHED_THRESHOLD
    return WeightsStatus(
        available=True,
        verified=True,
        model_key=model_key,
        weights_sha256=primary,
        root=root,
        threshold=threshold,
        reason="ok",
    )
