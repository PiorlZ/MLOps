"""Сборка и доставка tar-ассета весов ens_gen2.

weights_release.sh pack печатает команды gh и сам gh не вызывает.
fetch_weights.sh качает релиз (gh, иначе curl, иначе urllib), сверяет sha256
и атомарно раскладывает каталог модели. Токен в argv и в логи не попадает.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

REPO_DEFAULT = "werd0y45/haklolarp"
TAG_DEFAULT = "weights-ens_gen2-d0e60b4c5277"
MODEL_KEY_DEFAULT = "ens_gen2@d0e60b4c5277"
# Опубликованный tar начинается с этого префикса. Полный хеш — в sidecar .sha256.
OFFICIAL_SHA_PREFIX = "dcefeb4b"
SRC_DEFAULT = Path("/workspace/dts_solution")
HOST_DEFAULT = Path("/opt/haklolarp-models")
TOKEN_FILE_DEFAULT = Path("/opt/haklolarp-ml/.weights-token")
THRESHOLD_DEFAULT = 0.8579896092424856

REL_FILES = (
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

# Сверено с манифестом выпуска. Лишние файлы в models_release (det1_tcn, det2_pixel_lgbm) не входят.
KNOWN_SHA256 = {
    "models_release/det0_unet.pt": "19ebd4f24a66011434c1636b4a6558ef069cfe98faf0da6a9441827922058ba4",
    "models_release/det1_unet.pt": "b8a5e0f2542f66cc5c46c8ed7ddc63fc53d2df81e70ecdf451dca83d788b3283",
    "models_release/det2_tcn.pt": "672c0c5965523a2b979d077069bf63855c9a25e4f280535d53810ef828cb7b2e",
    "models_release/det3_pixel_lgbm.joblib": "532a40b636e7dc2394eed355fdb0d993f34145dc6afee47b63ca9969a7460429",
    "models_release/eventnet.pt": "b34c5f325fd71944913749ed0bb3644fcfc19dc7229fead412e73fa053b2944d",
    "models_release/lgbm.joblib": "b84d34429429748c1ae32594c447e34b36ca8648032ac165094e0ab9b1c03fdd",
    "models_release/stage1_thresholds.json": "ba6d8a7bb99fe59df43b1bb09cc948c625e5e3e0516bb59888ea4586e61dbb73",
    "models_release_gen2/s3_gen2_unet.pt": "d0e60b4c5277effb92ab14c742514f8830d948b0a0ea0f9b7cad004ca419c90e",
    "models_release_gen2/stage1_thresholds.json": "051ed1f9f8210110510001b1ba554b91704891562bc0be260f874815164c8bde",
}


class TransferError(Exception):
    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def redact(text: str, token: str) -> str:
    if token and text and token in text:
        return text.replace(token, "[redacted]")
    return text


def fail(prefix: str, message: str, token: str = "", code: int = 1) -> None:
    print(f"{prefix}: {redact(message, token)}", file=sys.stderr)
    raise SystemExit(code)


def read_token() -> str:
    raw = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if not raw:
        path = Path(os.environ.get("WEIGHTS_TOKEN_FILE", str(TOKEN_FILE_DEFAULT)))
        if path.is_file():
            mode = path.stat().st_mode
            if mode & 0o077:
                print(
                    f"fetch_weights: файл токена {path} доступен группе или всем; нужен chmod 600",
                    file=sys.stderr,
                )
            raw = path.read_text(encoding="utf-8")
    token = raw.strip()
    if token.lower().startswith("bearer "):
        token = token[7:].strip()
    return token


def asset_names(model_key: str) -> tuple[str, str]:
    tar_name = f"{model_key}.tar"
    return tar_name, f"{tar_name}.sha256"


def threshold_from_tree(src: Path) -> float:
    path = src / "models_release_gen2" / "stage1_thresholds.json"
    if not path.is_file():
        return THRESHOLD_DEFAULT
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        value = payload["thresholds"]["cnn_unet"]["far_1e-3"]
        return float(value)
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return THRESHOLD_DEFAULT


def copy_release_files(src: Path, dest_model: Path, check_known: bool) -> dict[str, str]:
    src = src.resolve()
    hashes: dict[str, str] = {}
    for rel in REL_FILES:
        source = (src / rel).resolve()
        if os.path.commonpath([str(src), str(source)]) != str(src):
            raise TransferError(f"путь выходит из источника: {rel}")
        if not source.is_file():
            raise TransferError(f"нет файла {rel} в {src}")
        digest = sha256_file(source)
        if check_known and KNOWN_SHA256.get(rel) != digest:
            raise TransferError(f"sha256 не совпал с выпуском: {rel}")
        target = dest_model / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        hashes[rel] = digest
    return hashes


def write_manifest(dest_model: Path, model_key: str, hashes: dict[str, str], threshold: float) -> None:
    code = hashlib.sha256("\n".join(f"{name} {hashes[name]}" for name in sorted(hashes)).encode()).hexdigest()
    manifest = {
        "model_key": model_key,
        "purpose": "ens_gen2 cpu release, sha checked before dts_gen2 loads the network",
        "thresholds": {"ens_gen2": {"far_1e-3": threshold}},
        "scaling": {"center": 0.0, "scale": 1.0, "clip": 1.0},
        "decision_policies": {
            "status": "unknown_pending_review",
            "stage2_alarm_exclude": ["hvac_diurnal", "sensor_artifact"],
            "note": "ens_gen2 score is already in [0,1]; scaling is identity",
        },
        "artifacts_sha256": {name: hashes[name] for name in sorted(hashes)},
        "code_sha256": code,
        "skipped_secret_like": [],
    }
    (dest_model / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def make_tar(parent: Path, model_key: str, tar_path: Path) -> str:
    base = parent / model_key
    with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as archive:
        paths = sorted(base.rglob("*"), key=lambda item: item.relative_to(base).as_posix())
        for path in paths:
            rel = path.relative_to(base).as_posix()
            arcname = f"{model_key}/{rel}" if rel else model_key
            info = archive.gettarinfo(str(path), arcname=arcname)
            info.uid = 0
            info.gid = 0
            info.uname = ""
            info.gname = ""
            info.mtime = 0
            if path.is_symlink() or path.is_file() and path.is_symlink():
                raise TransferError(f"symlink в архиве запрещён: {arcname}")
            if path.is_file():
                with path.open("rb") as handle:
                    archive.addfile(info, handle)
            elif path.is_dir():
                archive.addfile(info)
            else:
                raise TransferError(f"необычный файл в архиве: {arcname}")
        root = archive.gettarinfo(str(base), arcname=model_key)
        root.uid = 0
        root.gid = 0
        root.uname = ""
        root.gname = ""
        root.mtime = 0
        root.type = tarfile.DIRTYPE
        # Каталог модели уже покрыт вложенными путями; отдельная запись корня — если её ещё нет.
        names = set(archive.getnames())
        if model_key not in names:
            archive.addfile(root)
    return sha256_file(tar_path)


def write_sidecar(tar_path: Path, digest: str) -> Path:
    side = tar_path.with_name(tar_path.name + ".sha256")
    side.write_text(f"{digest}  {tar_path.name}\n", encoding="utf-8")
    return side


def print_gh(tag: str, repo: str, tar_path: Path, side_path: Path) -> None:
    title = f"weights {tag}"
    notes = (
        f"ens_gen2 weight asset. Verify {tar_path.name}.sha256 before use. "
        f"tar contains {tar_path.name[:-4]}/{{manifest.json,models_release/,models_release_gen2/}}."
    )
    print(f"tar={tar_path}")
    print(f"sha256={sha256_file(tar_path)}")
    print("files=9")
    print("# gh не выполняется. Заливает супервизор. Если релиз уже есть — достаточно upload --clobber.")
    print(
        "gh release create "
        f"{tag} --repo {repo} --title {json.dumps(title)} --notes {json.dumps(notes)}"
    )
    print(
        "gh release upload "
        f"{tag} {json.dumps(str(tar_path))} {json.dumps(str(side_path))} --repo {repo} --clobber"
    )


def command_pack(argv: list[str]) -> int:
    src = Path(argv[0]) if argv else Path(os.environ.get("DTS_WEIGHTS_SRC", str(SRC_DEFAULT)))
    out = Path(argv[1]) if len(argv) > 1 else Path(os.environ.get("DTS_WEIGHTS_OUT", "/tmp/haklolarp-weights-release"))
    if len(argv) > 2:
        fail("weights_release", "usage: weights_release.sh [SRC OUT]", code=2)
    model_key = os.environ.get("WEIGHTS_MODEL_KEY", MODEL_KEY_DEFAULT)
    tag = os.environ.get("WEIGHTS_TAG", TAG_DEFAULT)
    repo = os.environ.get("WEIGHTS_REPO", REPO_DEFAULT)
    if not src.is_dir():
        fail("weights_release", f"нет каталога источника {src}", code=2)
    out.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="weights-pack-", dir=str(out)))
    try:
        dest_model = stage / model_key
        dest_model.mkdir(parents=True)
        check_known = src.resolve() == SRC_DEFAULT.resolve()
        hashes = copy_release_files(src, dest_model, check_known)
        write_manifest(dest_model, model_key, hashes, threshold_from_tree(src))
        tar_name, _side_name = asset_names(model_key)
        tar_path = out / tar_name
        digest = make_tar(stage, model_key, tar_path)
        side_path = write_sidecar(tar_path, digest)
    except TransferError as exc:
        fail("weights_release", str(exc), code=exc.code)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    print_gh(tag, repo, tar_path, side_path)
    return 0


def parse_sidecar(path: Path, tar_name: str) -> str:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise TransferError(f"пустой sidecar {path.name}")
    first = text.split()[0]
    if len(first) != 64 or any(ch not in "0123456789abcdef" for ch in first):
        raise TransferError("sidecar sha256 не похож на hex")
    parts = text.split()
    if len(parts) >= 2 and Path(parts[-1]).name not in {tar_name, path.name}:
        raise TransferError(f"sidecar указывает на другое имя: {parts[-1]}")
    return first


def member_ok(name: str) -> bool:
    if not name or name.startswith("/") or name.startswith("\\"):
        return False
    parts = Path(name).parts
    return ".." not in parts


def safe_extract(tar_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r") as archive:
        for member in archive.getmembers():
            if not member_ok(member.name):
                raise TransferError(f"небезопасный путь в tar: {member.name}")
            if member.issym() or member.islnk():
                raise TransferError(f"ссылки в tar запрещены: {member.name}")
            if member.isdev() or member.isfifo():
                raise TransferError(f"спецфайл в tar запрещён: {member.name}")
        try:
            archive.extractall(dest, filter="data")
        except TypeError:
            archive.extractall(dest)


def chmod_tree(root: Path) -> None:
    root.chmod(0o755)
    for path in root.rglob("*"):
        mode = path.stat().st_mode
        if stat.S_ISDIR(mode):
            path.chmod(mode | 0o755)
        elif stat.S_ISREG(mode):
            path.chmod(mode | 0o644)


def verify_tree(model_dir: Path) -> None:
    manifest_path = model_dir / "manifest.json"
    if not manifest_path.is_file():
        raise TransferError("в каталоге модели нет manifest.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TransferError("manifest.json не JSON") from exc
    artifacts = manifest.get("artifacts_sha256") or {}
    if not artifacts:
        raise TransferError("manifest artifacts_sha256 пуст")
    for rel, expected in sorted(artifacts.items()):
        if not member_ok(rel):
            raise TransferError(f"небезопасный путь в манифесте: {rel}")
        path = model_dir / rel
        if not path.is_file():
            raise TransferError(f"нет файла из манифеста: {rel}")
        digest = sha256_file(path)
        if digest != expected:
            raise TransferError(f"sha256 файла не совпал с манифестом: {rel}")
    for required in ("models_release", "models_release_gen2"):
        if not (model_dir / required).is_dir():
            raise TransferError(f"нет каталога {required}")


def find_payload(extracted: Path, model_key: str) -> Path:
    direct = extracted / model_key
    if (direct / "manifest.json").is_file():
        return direct
    manifests = [path for path in extracted.rglob("manifest.json") if path.is_file()]
    if len(manifests) != 1:
        raise TransferError(f"ожидался один manifest.json, найдено {len(manifests)}")
    return manifests[0].parent


def atomic_install(host: Path, model_key: str, payload: Path) -> Path:
    host.mkdir(parents=True, exist_ok=True)
    host.chmod(0o755)
    final = host / model_key
    previous = host / f".previous-{model_key}"
    incoming = host / f".incoming-{model_key}"
    if previous.exists() and not final.exists():
        os.rename(previous, final)
    if incoming.exists():
        shutil.rmtree(incoming)
    shutil.copytree(payload, incoming, symlinks=False)
    verify_tree(incoming)
    chmod_tree(incoming)
    if previous.exists():
        shutil.rmtree(previous)
    try:
        if final.exists():
            os.rename(final, previous)
        os.rename(incoming, final)
    except OSError:
        if not final.exists() and previous.exists():
            os.rename(previous, final)
        raise
    if previous.exists():
        shutil.rmtree(previous, ignore_errors=True)
    return final


def stamp_path(host: Path, model_key: str) -> Path:
    return host / ".stamps" / f"{model_key}.sha256"


def read_stamp(path: Path) -> str:
    if not path.is_file():
        return ""
    text = path.read_text(encoding="utf-8").strip().split()
    return text[0] if text else ""


def write_stamp(path: Path, digest: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".sha256.tmp")
    tmp.write_text(digest + "\n", encoding="utf-8")
    os.replace(tmp, path)


def tree_matches(host: Path, model_key: str, digest: str) -> bool:
    final = host / model_key
    if read_stamp(stamp_path(host, model_key)) != digest:
        return False
    try:
        verify_tree(final)
    except TransferError:
        return False
    return True


def copy_local(local_tar: Path, dest_dir: Path) -> tuple[Path, Path]:
    if not local_tar.is_file():
        raise TransferError(f"нет локального tar {local_tar}")
    side = Path(str(local_tar) + ".sha256")
    if not side.is_file():
        side = local_tar.with_suffix(local_tar.suffix + ".sha256")
    if not side.is_file():
        raise TransferError(f"нет sidecar {local_tar.name}.sha256")
    dest_dir.mkdir(parents=True, exist_ok=True)
    tar_dest = dest_dir / local_tar.name
    side_dest = dest_dir / side.name
    shutil.copyfile(local_tar, tar_dest)
    shutil.copyfile(side, side_dest)
    return tar_dest, side_dest


def _run(cmd: list[str], env: dict[str, str], token: str) -> None:
    try:
        subprocess.run(cmd, env=env, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as exc:
        detail = redact((exc.stderr or exc.stdout or "").strip(), token)
        raise TransferError(f"команда завершилась с кодом {exc.returncode}: {detail[:400]}") from exc


def download_with_gh(tag: str, repo: str, dest_dir: Path, token: str, names: list[str]) -> None:
    if any(token and token in part for part in (*names, tag, repo, str(dest_dir))):
        raise TransferError("токен не должен попадать в аргументы")
    env = os.environ.copy()
    env["GH_TOKEN"] = token
    cmd = ["gh", "release", "download", tag, "--repo", repo, "--dir", str(dest_dir), "--clobber"]
    for name in names:
        cmd.extend(["--pattern", name])
    _run(cmd, env, token)
    for name in names:
        if not (dest_dir / name).is_file():
            raise TransferError(f"gh не положил {name}")


def _opener() -> urllib.request.OpenerDirector:
    class CrossHost(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
            if new_req is None:
                return None
            old = urllib.parse.urlsplit(req.full_url).netloc
            new = urllib.parse.urlsplit(newurl).netloc
            if old != new and new_req.has_header("Authorization"):
                new_req.remove_header("Authorization")
            return new_req

    return urllib.request.build_opener(CrossHost)


def http_bytes(url: str, headers: dict[str, str], token: str, timeout: int = 120) -> bytes:
    request = urllib.request.Request(url, headers=headers)
    try:
        with _opener().open(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise TransferError(f"HTTP {exc.code} для загрузки ассета") from exc
    except urllib.error.URLError as exc:
        raise TransferError(f"сеть: {redact(str(exc.reason), token)}") from exc


def download_with_curl(url: str, dest: Path, token: str, accept: str) -> None:
    header = tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False)
    try:
        header.write(f"Authorization: Bearer {token}\n")
        header.write(f"Accept: {accept}\n")
        header.write("User-Agent: haklolarp-fetch-weights\n")
        header.close()
        os.chmod(header.name, 0o600)
        cmd = ["curl", "-fsSL", "--retry", "3", "-H", f"@{header.name}", "-o", str(dest), url]
        _run(cmd, os.environ.copy(), token)
    finally:
        try:
            os.unlink(header.name)
        except OSError:
            pass


def download_with_api(tag: str, repo: str, dest_dir: Path, token: str, names: list[str]) -> None:
    api = f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": "haklolarp-fetch-weights",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    raw = http_bytes(api, headers, token, timeout=60)
    try:
        payload = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise TransferError("ответ GitHub API не JSON") from exc
    by_name = {item.get("name"): item for item in payload.get("assets") or []}
    for name in names:
        asset = by_name.get(name)
        if not asset or not asset.get("url"):
            raise TransferError(f"в релизе {tag} нет ассета {name}")
        dest = dest_dir / name
        if shutil.which("curl"):
            download_with_curl(asset["url"], dest, token, "application/octet-stream")
        else:
            body = http_bytes(
                asset["url"],
                {
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/octet-stream",
                    "User-Agent": "haklolarp-fetch-weights",
                },
                token,
                timeout=300,
            )
            dest.write_bytes(body)


def obtain_assets(dest_dir: Path, token: str) -> tuple[Path, Path]:
    model_key = os.environ.get("WEIGHTS_MODEL_KEY", MODEL_KEY_DEFAULT)
    tag = os.environ.get("WEIGHTS_TAG", TAG_DEFAULT)
    repo = os.environ.get("WEIGHTS_REPO", REPO_DEFAULT)
    tar_name, side_name = asset_names(model_key)
    local = os.environ.get("WEIGHTS_LOCAL_TAR", "")
    dest_dir.mkdir(parents=True, exist_ok=True)
    if local:
        return copy_local(Path(local), dest_dir)
    if not token:
        raise TransferError(
            "нет токена (GH_TOKEN, GITHUB_TOKEN или файл WEIGHTS_TOKEN_FILE) и каталог модели не разложен. "
            "Репозиторий приватный: анонимная загрузка релиза не работает. "
            "Аварийно, без весов: DTS_SKIP_WEIGHTS_FETCH=1",
            code=1,
        )
    names = [tar_name, side_name]
    errors: list[str] = []
    if shutil.which("gh"):
        try:
            download_with_gh(tag, repo, dest_dir, token, names)
            return dest_dir / tar_name, dest_dir / side_name
        except TransferError as exc:
            errors.append(str(exc))
            print(f"fetch_weights: gh не скачал релиз, пробую API ({exc})", file=sys.stderr)
    try:
        download_with_api(tag, repo, dest_dir, token, names)
    except TransferError as exc:
        errors.append(str(exc))
        raise TransferError("; ".join(errors)) from exc
    return dest_dir / tar_name, dest_dir / side_name


def expected_prefix() -> str:
    if "WEIGHTS_SHA256_PREFIX" in os.environ:
        return os.environ["WEIGHTS_SHA256_PREFIX"].strip().lower()
    if os.environ.get("WEIGHTS_LOCAL_TAR"):
        return ""
    tag = os.environ.get("WEIGHTS_TAG", TAG_DEFAULT)
    if tag == TAG_DEFAULT:
        return OFFICIAL_SHA_PREFIX
    return ""


def command_fetch(argv: list[str]) -> int:
    if argv:
        fail("fetch_weights", "usage: fetch_weights.sh  (параметры только через env)", code=2)
    host = Path(os.environ.get("DTS_MODELS_HOST", str(HOST_DEFAULT)))
    model_key = os.environ.get("WEIGHTS_MODEL_KEY", MODEL_KEY_DEFAULT)
    token = read_token()
    prefix = expected_prefix()
    final = host / model_key
    # Повторный деплой без сети: штамп и манифест уже на диске.
    if not os.environ.get("WEIGHTS_LOCAL_TAR") and os.environ.get("WEIGHTS_REFRESH") != "1" and not token:
        digest = read_stamp(stamp_path(host, model_key))
        if digest and tree_matches(host, model_key, digest):
            print(f"fetch_weights: уже разложено {final} sha256={digest}", file=sys.stderr)
            return 0
    host.mkdir(parents=True, exist_ok=True)
    download_root: Path | None = None
    extract_root = host / f".extract-{model_key}"
    try:
        download_root = Path(tempfile.mkdtemp(prefix=".download-", dir=str(host)))
        tar_path, side_path = obtain_assets(download_root, token)
        digest = parse_sidecar(side_path, tar_path.name)
        actual = sha256_file(tar_path)
        if actual != digest:
            raise TransferError("sha256 tar не совпал с sidecar")
        if prefix and not actual.startswith(prefix):
            raise TransferError(f"sha256 tar {actual} не начинается с {prefix}")
        if os.environ.get("WEIGHTS_REFRESH") != "1" and tree_matches(host, model_key, actual):
            print(f"fetch_weights: уже актуально {final} sha256={actual}", file=sys.stderr)
            return 0
        if extract_root.exists():
            shutil.rmtree(extract_root)
        safe_extract(tar_path, extract_root)
        payload = find_payload(extract_root, model_key)
        verify_tree(payload)
        installed = atomic_install(host, model_key, payload)
        write_stamp(stamp_path(host, model_key), actual)
        print(f"fetch_weights: установлено {installed} sha256={actual}", file=sys.stderr)
        return 0
    except TransferError as exc:
        fail("fetch_weights", str(exc), token, code=exc.code)
        return exc.code
    finally:
        if download_root is not None:
            shutil.rmtree(download_root, ignore_errors=True)
        if extract_root.exists():
            shutil.rmtree(extract_root, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        print(
            "usage: weights_transfer.py pack [SRC OUT] | fetch\n"
            "pack не вызывает gh. fetch читает GH_TOKEN/GITHUB_TOKEN или WEIGHTS_TOKEN_FILE.",
            file=sys.stderr,
        )
        return 0 if args and args[0] in {"-h", "--help"} else 2
    cmd, rest = args[0], args[1:]
    if cmd == "pack":
        return command_pack(rest)
    if cmd == "fetch":
        return command_fetch(rest)
    fail("weights", f"неизвестная команда {cmd}", code=2)
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except TransferError as exc:
        print(f"weights: {exc}", file=sys.stderr)
        raise SystemExit(exc.code) from exc
