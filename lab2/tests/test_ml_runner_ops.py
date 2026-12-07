"""Проверки деплоя ml-runner без docker: compose, пин workflow, доставка весов."""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import tarfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PIN = "5f667274534d028ec1d3adad0a8dd11e915a8152"
OLD_PIN = "f2571f3c047203a5a9a6f58c2d280996777fa1a9"


def load_weights():
    path = ROOT / "scripts" / "weights_transfer.py"
    spec = importlib.util.spec_from_file_location("weights_transfer", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def write_tiny_src(src: Path) -> None:
    for rel in load_weights().REL_FILES:
        path = src / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(rel.encode() + b"\n")
    gen2 = src / "models_release_gen2" / "stage1_thresholds.json"
    gen2.write_text(
        '{"thresholds":{"cnn_unet":{"far_1e-3":0.5}}}',
        encoding="utf-8",
    )


def test_deploy_ml_pin_matches_self_hosted_canon() -> None:
    caller_text = (ROOT / ".github/workflows/deploy-ml.yml").read_text(encoding="utf-8")
    assert PIN in caller_text
    assert OLD_PIN not in caller_text
    # После #88 копия deploy-reusable.yml на кончике ветки — только workflow_dispatch;
    # callers вызывают канон по пину, поэтому проверяем именно blob пина.
    try:
        pinned = subprocess.check_output(
            ["git", "show", f"{PIN}:.github/workflows/deploy-reusable.yml"],
            cwd=ROOT,
            stderr=subprocess.DEVNULL,
        )
    except subprocess.CalledProcessError:
        # actions/checkout по умолчанию shallow: предка пина может не быть в клоне.
        pytest.skip("пин deploy-reusable недоступен в shallow-клоне")
    text = pinned.decode()
    assert "ubuntu-latest" not in text
    assert "runs-on: [self-hosted, team-devops]" in text

    canon = yaml.safe_load(text)
    call = canon[True]["workflow_call"]
    input_names = set(call["inputs"])
    required_inputs = {name for name, spec in call["inputs"].items() if spec.get("required") is True}
    secret_names = set(call["secrets"])
    assert required_inputs == {"branch", "staging_dir", "mode"}

    caller = yaml.safe_load(caller_text)
    job = caller["jobs"]["deploy"]
    assert required_inputs <= set(job["with"])
    assert set(job["with"]) <= input_names
    assert set(job["secrets"]) <= secret_names
    for name, spec in call["secrets"].items():
        if spec.get("required") is True:
            assert name in job["secrets"]


def test_web_caller_on_self_hosted_pin() -> None:
    # #95 перевёл deploy-web/staging/data в main на тот же пин, sync main -> ml принёс это в ml.
    for name in ("deploy-web.yml", "deploy-staging.yml", "deploy-data.yml"):
        text = (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")
        assert OLD_PIN not in text.split("uses:", 1)[-1].split("\n", 1)[0]
        assert PIN in text


def test_compose_keeps_api_and_adds_runner() -> None:
    data = yaml.safe_load((ROOT / "compose.ml.yaml").read_text(encoding="utf-8"))
    assert set(data["services"]) == {"api", "ml-runner"}
    api = data["services"]["api"]
    assert api["build"]["dockerfile"] == "Dockerfile.ml"
    assert api["image"] == "haklolarp-ml-api:local"
    assert api["ports"] == ["127.0.0.1:${APP_PORT:-8082}:8082"]
    assert "cpuset" not in api

    runner = data["services"]["ml-runner"]
    assert runner["build"]["dockerfile"] == "Dockerfile.ml-runner"
    assert "DTS_ML_CPUSET" in runner["cpuset"]
    assert "DTS_ML_MEM_LIMIT" in runner["mem_limit"]
    assert runner["ports"] == ["127.0.0.1:${DTS_ML_RUNNER_PORT:-8083}:8082"]
    volume = runner["volumes"][0]
    assert "/opt/haklolarp-models" in volume
    assert volume.endswith(":ro")
    assert "ml_common.service.app:app" in runner["environment"]["DTS_APP_MODULE"]
    assert runner["build"]["args"]["GIT_SHA"] == "${DTS_IMPLEMENTATION_SHA:-}"
    assert runner["environment"]["DTS_MODELS_DIR"] == "${DTS_MODELS_DIR:-/opt/haklolarp-models}"
    assert "DTS_WEIGHTS_ROOT" not in runner["environment"]
    assert runner["environment"]["OMP_NUM_THREADS"] == "${DTS_ML_THREADS:-4}"
    assert runner["environment"]["MKL_NUM_THREADS"] == "${DTS_ML_THREADS:-4}"
    assert data["networks"]["ml-access"]["name"] == "${DTS_ML_NETWORK:-haklolarp-ml}"


def test_dockerfile_is_non_root_cpu_torch() -> None:
    text = (ROOT / "Dockerfile.ml-runner").read_text(encoding="utf-8")
    assert "python:3.12-slim" in text
    assert "https://download.pytorch.org/whl/cpu" in text
    assert "requirements-api.txt" in text
    assert "COPY ml_common" in text
    assert "COPY fiber" in text
    assert "field_ensemble/dts" in text
    assert "USER mlrunner" in text
    assert "USER root" not in text
    assert "HEALTHCHECK" in text
    assert "/health" in text
    assert "8082" in text
    assert "OMP_NUM_THREADS" in text
    assert "MKL_NUM_THREADS" in text
    assert text.rstrip().endswith('ENTRYPOINT ["/usr/local/bin/ml-runner-entrypoint"]')
    reqs = (ROOT / "requirements-ml-runner.txt").read_text(encoding="utf-8")
    assert "-r requirements-api.txt" in reqs
    assert "h5py" in reqs
    assert "<<<<<<<" not in text
    entry = (ROOT / "ops/ml-runner-entrypoint.sh").read_text(encoding="utf-8")
    assert "ml_common.service.app:app" in entry
    assert "ARG GIT_SHA" in text
    assert "/app/IMPLEMENTATION_SHA" in text
    assert "id -u" in entry
    assert "OMP_NUM_THREADS" in entry


def test_deploy_script_fetches_weights_then_compose() -> None:
    text = (ROOT / "ops/deploy-ml.sh").read_text(encoding="utf-8")
    fetch_at = text.index("scripts/fetch_weights.sh")
    compose_at = text.index("docker compose -p haklolarp-ml -f compose.ml.yaml up -d --build --remove-orphans")
    assert fetch_at < compose_at
    assert "DTS_SKIP_WEIGHTS_FETCH" in text
    assert "DTS_IMPLEMENTATION_SHA" in text
    assert text.index("DTS_IMPLEMENTATION_SHA") < compose_at
    assert "DTS_ML_RUNNER_PORT:-8083" in text
    # Ни один fetch весов не валит деплой (set -eu): у обоих есть "|| echo ... skipped".
    for line in text.splitlines():
        if "scripts/fetch_weights" in line and not line.lstrip().startswith("#"):
            assert "|| echo" in line, line
    subprocess.run(["bash", "-n", str(ROOT / "ops/deploy-ml.sh")], check=True)
    subprocess.run(["sh", "-n", str(ROOT / "scripts/fetch_weights_fiber_nn.sh")], check=True)
    subprocess.run(["sh", "-n", str(ROOT / "scripts/fetch_weights.sh")], check=True)
    subprocess.run(["sh", "-n", str(ROOT / "scripts/weights_release.sh")], check=True)


def test_pack_prints_gh_and_fetch_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "src"
    out = tmp_path / "out"
    write_tiny_src(src)
    env = os.environ.copy()
    env["PATH"] = "/usr/bin:/bin"
    marker = tmp_path / "gh-called"
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake_gh = bindir / "gh"
    fake_gh.write_text(f"#!/bin/sh\ntouch {marker}\nexit 99\n", encoding="utf-8")
    fake_gh.chmod(0o755)
    env["PATH"] = f"{bindir}:{env['PATH']}"
    proc = subprocess.run(
        ["sh", str(ROOT / "scripts/weights_release.sh"), str(src), str(out)],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert not marker.exists()
    assert "gh release create" in proc.stdout
    assert "gh release upload" in proc.stdout
    assert "--clobber" in proc.stdout
    tar_path = out / "ens_gen2@d0e60b4c5277.tar"
    side = out / "ens_gen2@d0e60b4c5277.tar.sha256"
    assert tar_path.is_file() and side.is_file()
    with tarfile.open(tar_path) as archive:
        names = set(archive.getnames())
    assert "ens_gen2@d0e60b4c5277/manifest.json" in names
    assert "ens_gen2@d0e60b4c5277/models_release/det0_unet.pt" in names
    assert "ens_gen2@d0e60b4c5277/models_release_gen2/s3_gen2_unet.pt" in names
    assert not any("det1_tcn" in name or "det2_pixel" in name for name in names)

    host = tmp_path / "models"
    token = "super-secret-token-value"
    fetch_env = env.copy()
    fetch_env.update(
        {
            "DTS_MODELS_HOST": str(host),
            "WEIGHTS_LOCAL_TAR": str(tar_path),
            "GH_TOKEN": token,
            "GITHUB_TOKEN": token,
        }
    )
    first = subprocess.run(
        ["sh", str(ROOT / "scripts/fetch_weights.sh")],
        check=True,
        capture_output=True,
        text=True,
        env=fetch_env,
    )
    assert token not in first.stdout and token not in first.stderr
    installed = host / "ens_gen2@d0e60b4c5277"
    assert (installed / "manifest.json").is_file()
    assert (installed / "models_release" / "lgbm.joblib").is_file()
    mode = (installed / "models_release" / "lgbm.joblib").stat().st_mode
    assert mode & 0o044
    stamp = (host / ".stamps" / "ens_gen2@d0e60b4c5277.sha256").read_text(encoding="utf-8").strip()
    assert stamp == side.read_text(encoding="utf-8").split()[0]

    (installed / "models_release" / "lgbm.joblib").write_bytes(b"tamper")
    # Порча без смены штампа должна лечиться повторной установкой.
    subprocess.run(
        ["sh", str(ROOT / "scripts/fetch_weights.sh")],
        check=True,
        capture_output=True,
        text=True,
        env=fetch_env,
    )
    assert (installed / "models_release" / "lgbm.joblib").read_bytes().startswith(b"models_release/lgbm.joblib")

    fetch_env.pop("WEIGHTS_LOCAL_TAR")
    fetch_env.pop("GH_TOKEN")
    fetch_env.pop("GITHUB_TOKEN")
    third = subprocess.run(
        ["sh", str(ROOT / "scripts/fetch_weights.sh")],
        check=True,
        capture_output=True,
        text=True,
        env=fetch_env,
    )
    assert "уже" in third.stderr


def test_fetch_rejects_bad_sha_and_traversal(tmp_path: Path) -> None:
    weights = load_weights()
    src = tmp_path / "src"
    out = tmp_path / "out"
    write_tiny_src(src)
    subprocess.run(
        ["sh", str(ROOT / "scripts/weights_release.sh"), str(src), str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    tar_path = out / "ens_gen2@d0e60b4c5277.tar"
    side = out / "ens_gen2@d0e60b4c5277.tar.sha256"
    side.write_text("ab" * 32 + "  ens_gen2@d0e60b4c5277.tar\n", encoding="utf-8")
    env = os.environ.copy()
    env.update({"DTS_MODELS_HOST": str(tmp_path / "host"), "WEIGHTS_LOCAL_TAR": str(tar_path)})
    env.pop("GH_TOKEN", None)
    env.pop("GITHUB_TOKEN", None)
    bad = subprocess.run(
        ["sh", str(ROOT / "scripts/fetch_weights.sh")],
        capture_output=True,
        text=True,
        env=env,
    )
    assert bad.returncode != 0
    assert "sha256" in bad.stderr

    evil = tmp_path / "evil.tar"
    with tarfile.open(evil, "w") as archive:
        info = tarfile.TarInfo("../evil.txt")
        payload = b"nope"
        info.size = len(payload)
        import io

        archive.addfile(info, io.BytesIO(payload))
    with pytest.raises(weights.TransferError):
        weights.safe_extract(evil, tmp_path / "extract")


def test_gh_argv_does_not_contain_token(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    weights = load_weights()
    seen: dict[str, object] = {}

    def fake_run(cmd, env=None, check=None, capture_output=None, text=None):
        seen["cmd"] = cmd
        seen["token"] = (env or {}).get("GH_TOKEN")
        dest = Path(cmd[cmd.index("--dir") + 1])
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("ens_gen2@d0e60b4c5277.tar", "ens_gen2@d0e60b4c5277.tar.sha256"):
            (dest / name).write_text("x", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(weights.subprocess, "run", fake_run)
    monkeypatch.setattr(weights.shutil, "which", lambda name: "/usr/bin/gh" if name == "gh" else None)
    token = "token-should-stay-in-env"
    weights.download_with_gh(
        "weights-ens_gen2-d0e60b4c5277",
        "werd0y45/haklolarp",
        tmp_path,
        token,
        ["ens_gen2@d0e60b4c5277.tar", "ens_gen2@d0e60b4c5277.tar.sha256"],
    )
    assert seen["token"] == token
    assert token not in " ".join(seen["cmd"])


def test_cross_host_redirect_drops_authorization() -> None:
    import urllib.request

    weights = load_weights()
    redirect = next(item for item in weights._opener().handlers if item.__class__.__name__ == "CrossHost")
    source = urllib.request.Request(
        "https://api.github.com/repos/acme/releases/tags/t",
        headers={"Authorization": "Bearer secret"},
    )
    new_req = redirect.redirect_request(
        source,
        None,
        302,
        "found",
        {"Location": "https://objects.example/file"},
        "https://objects.example/file",
    )
    assert new_req is not None
    assert new_req.get_header("Authorization") is None
    same = redirect.redirect_request(
        source,
        None,
        302,
        "found",
        {"Location": "https://api.github.com/next"},
        "https://api.github.com/next",
    )
    assert same is not None
    assert same.get_header("Authorization") == "Bearer secret"


def test_missing_token_without_tree_fails(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["DTS_MODELS_HOST"] = str(tmp_path / "empty")
    env["WEIGHTS_TOKEN_FILE"] = str(tmp_path / "no-such-token")
    env.pop("GH_TOKEN", None)
    env.pop("GITHUB_TOKEN", None)
    env.pop("WEIGHTS_LOCAL_TAR", None)
    proc = subprocess.run(
        ["sh", str(ROOT / "scripts/fetch_weights.sh")],
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode != 0
    assert "приватн" in proc.stderr
    assert "DTS_SKIP_WEIGHTS_FETCH" in proc.stderr


def test_docs_cover_switch_and_cpuset() -> None:
    text = (ROOT / "docs/ops/ML_RUNNER.md").read_text(encoding="utf-8")
    for needle in (
        "DTS_ML_URL",
        "DTS_ML_CPUSET",
        "fetch_weights.sh",
        "haklolarp-ml",
        "compose.ml.yaml",
        "0-3",
        "ml-runner:8082",
        "dcefeb4b",
        "GITHUB_TOKEN",
    ):
        assert needle in text


@pytest.mark.skipif(
    not Path("/workspace/dts_solution/models_release/det0_unet.pt").is_file(),
    reason="каталог весов есть только на сборочном боксе",
)
def test_real_release_tree_matches_known_sha(tmp_path: Path) -> None:
    weights = load_weights()
    out = tmp_path / "out"
    proc = subprocess.run(
        ["sh", str(ROOT / "scripts/weights_release.sh"), "/workspace/dts_solution", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "gh release create weights-ens_gen2-d0e60b4c5277" in proc.stdout
    tar_path = out / "ens_gen2@d0e60b4c5277.tar"
    with tarfile.open(tar_path) as archive:
        manifest = archive.extractfile("ens_gen2@d0e60b4c5277/manifest.json").read()
    payload = __import__("json").loads(manifest)
    assert payload["artifacts_sha256"] == weights.KNOWN_SHA256
    assert set(payload["artifacts_sha256"]) == set(weights.REL_FILES)


def test_entrypoint_module_tracks_interface() -> None:
    interface = Path("/workspace/plan_work/s_ml/INTERFACE.md")
    if not interface.is_file():
        pytest.skip("ML ещё не записал INTERFACE.md")
    text = interface.read_text(encoding="utf-8")
    found = __import__("re").search(r"uvicorn\s+([A-Za-z_][\w.]*:app)", text)
    assert found, "INTERFACE.md не содержит команду uvicorn <module>:app"
    module = found.group(1)
    blob = "\n".join(
        (ROOT / rel).read_text(encoding="utf-8")
        for rel in (
            "Dockerfile.ml-runner",
            "compose.ml.yaml",
            "ops/ml-runner-entrypoint.sh",
        )
    )
    assert module in blob


def _fiber_env(tmp_path: Path, **extra: str) -> dict[str, str]:
    bindir = tmp_path / "bin"
    bindir.mkdir(exist_ok=True)
    seen = tmp_path / "gh-token-seen"
    fake_gh = bindir / "gh"
    # Фейковый gh: записывает, видел ли он токен в env (не в argv), и падает.
    fake_gh.write_text(
        f'#!/bin/sh\n[ -n "$GH_TOKEN" ] && printf %s "$GH_TOKEN" > {seen}\n'
        f'case "$*" in *tok-from-file*|*tok-env*) echo argv-leak > {seen}.argv;; esac\nexit 3\n',
        encoding="utf-8",
    )
    fake_gh.chmod(0o755)
    env = {"PATH": f"{bindir}:/usr/bin:/bin", "DTS_MODELS_HOST": str(tmp_path / "models")}
    env.update(extra)
    return env


def test_fiber_nn_fetch_reads_token_file(tmp_path: Path) -> None:
    token_file = tmp_path / ".weights-token"
    token_file.write_text("Bearer tok-from-file\n", encoding="utf-8")
    token_file.chmod(0o600)
    env = _fiber_env(tmp_path, WEIGHTS_TOKEN_FILE=str(token_file))
    proc = subprocess.run(
        ["sh", str(ROOT / "scripts/fetch_weights_fiber_nn.sh")],
        capture_output=True, text=True, env=env,
    )
    assert proc.returncode != 0  # фейковый gh падает
    assert (tmp_path / "gh-token-seen").read_text() == "tok-from-file"
    assert not (tmp_path / "gh-token-seen.argv").exists()
    assert "tok-from-file" not in proc.stdout + proc.stderr


def test_fiber_nn_fetch_env_token_wins_over_file(tmp_path: Path) -> None:
    token_file = tmp_path / ".weights-token"
    token_file.write_text("tok-file", encoding="utf-8")
    token_file.chmod(0o600)
    env = _fiber_env(tmp_path, WEIGHTS_TOKEN_FILE=str(token_file), GITHUB_TOKEN="tok-env")
    subprocess.run(["sh", str(ROOT / "scripts/fetch_weights_fiber_nn.sh")], capture_output=True, text=True, env=env)
    assert (tmp_path / "gh-token-seen").read_text() == "tok-env"


def test_fiber_nn_fetch_without_token_fails_cleanly(tmp_path: Path) -> None:
    env = _fiber_env(tmp_path, WEIGHTS_TOKEN_FILE=str(tmp_path / "missing"))
    proc = subprocess.run(["sh", str(ROOT / "scripts/fetch_weights_fiber_nn.sh")], capture_output=True, text=True, env=env)
    assert proc.returncode != 0
    assert "приватный" in proc.stderr
    assert not (tmp_path / "gh-token-seen").exists()


def test_implementation_sha_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ml_common.service import identity

    a, b, c = "a" * 40, "b" * 40, "c" * 40
    sha_file = tmp_path / "IMPLEMENTATION_SHA"
    sha_file.write_text(c + "\n", encoding="utf-8")
    monkeypatch.setenv("DTS_IMPLEMENTATION_SHA_FILE", str(sha_file))
    monkeypatch.setenv("DTS_IMPLEMENTATION_SHA", a)
    monkeypatch.setenv("GIT_SHA", b)
    assert identity.implementation_sha() == a
    monkeypatch.setenv("DTS_IMPLEMENTATION_SHA", "")
    assert identity.implementation_sha() == b
    monkeypatch.setenv("GIT_SHA", "not-a-sha")
    assert identity.implementation_sha() == c
    sha_file.write_text("\n", encoding="utf-8")
    monkeypatch.setattr(identity, "code_sha", lambda: "d" * 40)
    assert identity.implementation_sha() == "d" * 40


def test_health_reports_build_sha(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from ml_common.service.app import create_app

    monkeypatch.setenv("DTS_IMPLEMENTATION_SHA", "e" * 40)
    health = TestClient(create_app()).get("/health").json()
    assert health["build_sha"] == health["implementation_sha"] == "e" * 40


def test_dockerfile_ml_api_uses_explicit_module_path() -> None:
    # `ml_common.service:app` резолвится в подмодуль app, а не в ASGI-объект:
    # uvicorn падает с "'module' object is not callable" и /health отдаёт 500.
    text = (ROOT / "Dockerfile.ml").read_text(encoding="utf-8")
    assert '"ml_common.service.app:app"' in text
    assert '"ml_common.service:app"' not in text


STAND_SCRIPT = ROOT / "ops/stand-ml-runner.sh"
FULL_SHA = "454ba5940b70d63a5c05643d2f785167ef7c3fea"


def _stand(mode: str, sha: str, tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    env = dict(
        os.environ,
        DTS_DRY_RUN="1",
        DTS_IMPLEMENTATION_SHA=sha,
        DTS_STAND_BACKUPS=str(tmp_path),
        DTS_STAND_LOCK=str(tmp_path / "haklo-stand.lock"),
        DTS_STAND_LOCK_HELD="0",
        DTS_STAND_LOCK_WAIT="0",
    )
    return subprocess.run(
        ["bash", str(STAND_SCRIPT), mode, *extra],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )


def test_stand_runner_script_syntax_and_scope() -> None:
    subprocess.run(["bash", "-n", str(STAND_SCRIPT)], check=True)
    text = STAND_SCRIPT.read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    # Только стенд: ни прод-контейнеров, ни compose прода, ничего не удаляем.
    for banned in ("haklolarp-ml-ml-runner-1", "haklolarp-ml-api-1", "compose", "docker rm", "rmi", "prune"):
        assert banned not in code, banned
    assert "NAME=haklolarp-ml-stand-runner" in code
    assert "stand-only-ml" in code


@pytest.mark.parametrize("sha", ["6f7ce2d", "", "g" * 40, FULL_SHA[:39]])
def test_stand_runner_rejects_short_or_bad_sha(sha: str, tmp_path: Path) -> None:
    # Короткий sha в env дал implementation_sha=unknown и «contract 0.1» на сайте (T-RUNNER).
    for mode in ("build", "swap"):
        result = _stand(mode, sha, tmp_path)
        assert result.returncode == 2, (mode, result.stdout, result.stderr)
        assert "docker" not in result.stdout


def test_stand_runner_build_passes_full_sha(tmp_path: Path) -> None:
    result = _stand("build", FULL_SHA.upper(), tmp_path)
    assert result.returncode == 0, result.stderr
    assert f"GIT_SHA={FULL_SHA}" in result.stdout
    assert "haklolarp-ml-runner:stand-454ba59" in result.stdout


def test_stand_runner_swap_keeps_old_container(tmp_path: Path) -> None:
    result = _stand("swap", FULL_SHA, tmp_path)
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert f"DTS_IMPLEMENTATION_SHA={FULL_SHA}" in out
    assert "dts.role=stand-only-ml" in out
    assert "--network-alias ml-runner-stand" in out
    assert "DTS_ENABLE_UNET_RCNN_V2=1" in out
    # старый контейнер не удаляется: restart=no, stop, rename, затем run
    order = [out.index(s) for s in ("--restart=no", "docker stop", "docker rename", "docker run")]
    assert order == sorted(order)
    assert "rollback haklolarp-ml-stand-runner-pre-" in out


def test_stand_runner_rollback_requires_name(tmp_path: Path) -> None:
    assert _stand("rollback", FULL_SHA, tmp_path).returncode == 2
    result = _stand("rollback", FULL_SHA, tmp_path, "haklolarp-ml-stand-runner-pre-x")
    assert result.returncode == 0, result.stderr
    assert "docker rename haklolarp-ml-stand-runner-pre-x haklolarp-ml-stand-runner" in result.stdout


def test_implementation_sha_ignores_short_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from ml_common.service import identity

    sha_file = tmp_path / "IMPLEMENTATION_SHA"
    sha_file.write_text(FULL_SHA + "\n", encoding="utf-8")
    monkeypatch.setenv("DTS_IMPLEMENTATION_SHA_FILE", str(sha_file))
    monkeypatch.setenv("DTS_IMPLEMENTATION_SHA", "6f7ce2d")
    monkeypatch.delenv("GIT_SHA", raising=False)
    # короткий sha в env не годится — берётся файл сборки образа
    assert identity.implementation_sha() == FULL_SHA


# --- stand-ml-runner.sh с фейковым docker (ревью #271): не DRY, проверяются реальные ветки скрипта ---

FAKE_DOCKER = r"""#!/usr/bin/env bash
# Фейковый docker для тестов stand-ml-runner.sh: пишет вызовы в $FAKE/log, состояние — файлы в $FAKE.
F="$FAKE"; NAME=haklolarp-ml-stand-runner
echo "docker $*" >> "$F/log"
if [ -n "${DTS_STAND_LOCK:-}" ] && [ -s "${DTS_STAND_LOCK}.info" ]; then
  echo "LOCKINFO:$(cat "${DTS_STAND_LOCK}.info")" >> "$F/log"
fi
case "$1" in
  image) exit 0 ;;
  inspect)
    if [ "$2" = "-f" ]; then
      case "$3" in
        *dts.role*)
          # Метка не-NAME (сохранённый -pre-) отдельно: сбой внутри restore автоотката, не до swap.
          tgt="${4:-}"
          if [ "$tgt" != "$NAME" ]; then
            [ -n "${FAKE_PRE_INSPECT_FAIL:-}" ] && exit 1
            if [ -n "${FAKE_PRE_ROLE+x}" ]; then echo "$FAKE_PRE_ROLE"; exit 0; fi
          fi
          echo "${FAKE_ROLE-stand-only-ml}" ;;
        *RestartPolicy*) echo unless-stopped ;;
        *Health*)
          [ -f "$F/exists" ] || { echo missing; exit 1; }
          if [ "$(cat "$F/who")" = new ]; then echo "${FAKE_NEW_HEALTH:-healthy}"; else echo "${FAKE_OLD_HEALTH:-healthy}"; fi ;;
      esac
      exit 0
    fi
    # без -f: NAME — файл exists; прочее имя — только если rename его создал (иначе сигнал до rename).
    if [ "$2" = "$NAME" ]; then
      [ -f "$F/exists" ] || exit 1
      echo '[{}]'; exit 0
    fi
    [ -f "$F/have-$2" ] || exit 1
    echo '[{}]'; exit 0 ;;
  run)
    # PPID — bash скрипта: run() не подшелл. Trap сработает после завершения этой команды.
    [ -n "${FAKE_SIGNAL_ON_RUN:-}" ] && kill -s "$FAKE_SIGNAL_ON_RUN" "$PPID"
    # Реальный HUP с закрытого tty / закрытый pipe: sleep в PATH заглушен, ждём kill или run-release ≤10 с.
    if [ "${FAKE_RUN_WAIT_HUP:-}" = 1 ]; then
      touch "$F/run-started"
      i=0
      while [ "$i" -lt 100 ] && [ ! -f "$F/run-release" ]; do
        /bin/sleep 0.1
        i=$((i + 1))
      done
    fi
    [ "${FAKE_RUN_RC:-0}" = 0 ] || { echo "docker: Error response from daemon" >&2; exit "$FAKE_RUN_RC"; }
    touch "$F/exists"; echo new > "$F/who"; echo cid; exit 0 ;;
  rename)
    case "$3" in
      "$NAME"-pre-*) [ -n "${FAKE_FAIL_RENAME_PRE:-}" ] && { echo "rename failed" >&2; exit 125; } ;;
      # rename нового NAME → -failed- внутри restore (who=new). Откат текущего (who=old) не трогаем.
      "$NAME"-failed-*)
        if [ -n "${FAKE_FAIL_RENAME_NEW:-}" ] && [ "$(cat "$F/who" 2>/dev/null || true)" = new ]; then
          echo "rename failed" >&2; exit 125
        fi
        ;;
    esac
    # bare inspect видит не-NAME только после успешного rename (have-<имя>).
    rm -f "$F/have-$2"
    [ "$2" = "$NAME" ] && rm -f "$F/exists"
    touch "$F/have-$3"
    [ "$3" = "$NAME" ] && { touch "$F/exists"; echo old > "$F/who"; }
    exit 0 ;;
  exec) echo "${FAKE_SHA:-unknown}"; exit 0 ;;
  start) [ -n "${FAKE_FAIL_START:-}" ] && { echo "start failed" >&2; exit 125; }; exit 0 ;;
  update)
    # update --restart=no падает только если под NAME уже новый контейнер (who=new); первый update swap — старый.
    if [ -n "${FAKE_FAIL_UPDATE_NEW:-}" ] && [ "$2" = "--restart=no" ] && [ "${3:-}" = "$NAME" ] && [ "$(cat "$F/who")" = new ]; then
      echo "update failed" >&2; exit 125
    fi
    # update --restart=no текущего (who=old): первый шаг restore в rollback.
    if [ -n "${FAKE_FAIL_UPDATE_CUR:-}" ] && [ "$2" = "--restart=no" ] && [ "${3:-}" = "$NAME" ] && [ "$(cat "$F/who")" = old ]; then
      echo "update failed" >&2; exit 125
    fi
    exit 0 ;;
  stop)
    # stop NAME при who=new — шаг restore; при who=old — первый stop swap, прежний контейнер ещё на месте.
    if [ "$2" = "$NAME" ] && [ "$(cat "$F/who")" = new ] && [ -n "${FAKE_FAIL_STOP_NEW:-}" ]; then
      echo "stop failed" >&2; exit 125
    fi
    if [ "$2" = "$NAME" ] && [ "$(cat "$F/who")" = old ] && [ -n "${FAKE_SIGNAL_ON_STOP:-}" ]; then
      kill -s "$FAKE_SIGNAL_ON_STOP" "$PPID"
    fi
    if [ "$2" = "$NAME" ] && [ "$(cat "$F/who")" = old ] && [ -n "${FAKE_FAIL_STOP_OLD:-}" ]; then
      echo "stop failed" >&2; exit 125
    fi
    exit 0 ;;
esac
exit 0
"""


def _fake_stand_env(tmp_path: Path, **fake: str) -> tuple[dict[str, str], Path]:
    """Каталог фейкового docker, bin (docker/flock/sleep) и env — общие для subprocess и pty."""
    fdir = tmp_path / "fake"
    bindir = tmp_path / "bin"
    for d in (fdir, bindir):
        d.mkdir(exist_ok=True)
    (fdir / "exists").touch()
    (fdir / "who").write_text("old")
    (fdir / "log").write_text("")
    docker = bindir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(0o755)
    flock_bin = shutil.which("flock")
    assert flock_bin, "flock нужен для тестов общего lock"
    (bindir / "flock").write_text(
        "#!/bin/sh\n"
        'echo "flock $*" >> "$FAKE/flock.log"\n'
        f'exec {flock_bin} "$@"\n'
    )
    (bindir / "flock").chmod(0o755)
    sleep = bindir / "sleep"
    sleep.write_text("#!/bin/sh\nexit 0\n")
    sleep.chmod(0o755)
    env = dict(
        os.environ,
        PATH=f"{bindir}:{os.environ['PATH']}",
        FAKE=str(fdir),
        DTS_DRY_RUN="0",
        DTS_IMPLEMENTATION_SHA=FULL_SHA,
        DTS_STAND_BACKUPS=str(tmp_path / "backups"),
        DTS_STAND_HEALTH_TRIES="2",
        DTS_STAND_LOCK_WAIT="0",
        DTS_STAND_LOCK=str(tmp_path / "haklo-stand.lock"),
        DTS_STAND_LOCK_HELD="0",
    )
    env.update({"FAKE_SHA": FULL_SHA, **fake})
    return env, fdir


def _fake_stand(tmp_path: Path, mode: str, *extra: str, **fake: str) -> tuple[subprocess.CompletedProcess, list[str]]:
    env, fdir = _fake_stand_env(tmp_path, **fake)
    result = subprocess.run(
        ["bash", str(STAND_SCRIPT), mode, *extra],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False, timeout=60,
    )
    return result, (fdir / "log").read_text().splitlines()


SIG_RC = {"HUP": 129, "INT": 130, "PIPE": 141, "TERM": 143}  # успешный откат по сигналу — 128+N


def _hup_signal_log(tmp_path: Path) -> str:
    logs = list((tmp_path / "backups").glob(f"stand-runner-signal-{FULL_SHA[:7]}-*.log"))
    assert len(logs) == 1, [p.name for p in logs]
    return logs[0].read_text(encoding="utf-8")


def _restored(log: list[str]) -> bool:
    """Прежний контейнер возвращён: новый ушёл в -failed- (если был), -pre- снова NAME и запущен."""
    back = [i for i, c in enumerate(log) if c.startswith("docker rename haklolarp-ml-stand-runner-pre-") and c.endswith(" haklolarp-ml-stand-runner")]
    return bool(back) and any(c == "docker start haklolarp-ml-stand-runner" for c in log[back[-1]:])


def test_fake_swap_ok_keeps_old(tmp_path: Path) -> None:
    result, log = _fake_stand(tmp_path, "swap")
    assert result.returncode == 0, result.stderr
    assert any(c.startswith("docker rename haklolarp-ml-stand-runner haklolarp-ml-stand-runner-pre-") for c in log)
    assert any(c.startswith("docker run ") for c in log)
    assert not _restored(log)
    assert list((tmp_path / "backups").glob("stand-runner-pre-454ba59-*.inspect.json"))


def test_fake_swap_refuses_unlabeled_container(tmp_path: Path) -> None:
    result, log = _fake_stand(tmp_path, "swap", FAKE_ROLE="")
    assert result.returncode == 2
    assert not any(c.startswith(("docker stop", "docker run", "docker rename", "docker update")) for c in log), log


def test_fake_swap_docker_run_fails_restores_old(tmp_path: Path) -> None:
    # must из ревью #271: раньше set -e выходил с rc=125 и стенд оставался без runner'а.
    result, log = _fake_stand(tmp_path, "swap", FAKE_RUN_RC="125")
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "docker run" in result.stderr
    assert _restored(log), log
    assert "автооткат выполнен" in result.stderr


def test_fake_swap_unhealthy_new_restores_old(tmp_path: Path) -> None:
    result, log = _fake_stand(tmp_path, "swap", FAKE_NEW_HEALTH="unhealthy")
    assert result.returncode == 1
    assert any(c.startswith("docker rename haklolarp-ml-stand-runner haklolarp-ml-stand-runner-failed-") for c in log)
    assert _restored(log), log


def test_fake_swap_sha_mismatch_restores_and_reports_sha(tmp_path: Path) -> None:
    result, log = _fake_stand(tmp_path, "swap", FAKE_SHA="unknown")
    assert result.returncode == 1
    assert "'unknown'" in result.stderr
    assert _restored(log), log


def test_fake_swap_restored_container_unhealthy_is_loud(tmp_path: Path) -> None:
    result, log = _fake_stand(tmp_path, "swap", FAKE_NEW_HEALTH="unhealthy", FAKE_OLD_HEALTH="unhealthy")
    assert result.returncode == 3
    assert "АВАРИЯ" in result.stderr
    assert _restored(log)


@pytest.mark.parametrize("name", ["haklolarp-ml-stand-runner", "haklolarp-ml-ml-runner-1", "other"])
def test_fake_rollback_rejects_current_or_foreign_name(tmp_path: Path, name: str) -> None:
    result, log = _fake_stand(tmp_path, "rollback", name)
    assert result.returncode == 2
    assert not any(c.startswith(("docker stop", "docker rename", "docker update")) for c in log), log


def test_fake_rollback_pre_container(tmp_path: Path) -> None:
    result, log = _fake_stand(tmp_path, "rollback", "haklolarp-ml-stand-runner-pre-20261024T033410Z")
    assert result.returncode == 0, result.stderr
    assert "docker rename haklolarp-ml-stand-runner-pre-20261024T033410Z haklolarp-ml-stand-runner" in log


def test_fake_swap_respects_runner_lock(tmp_path: Path) -> None:
    import fcntl

    backups = tmp_path / "backups"
    backups.mkdir()
    with open(backups / ".stand-ml-runner.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        result, log = _fake_stand(tmp_path, "swap")
    assert result.returncode == 2
    assert "занят" in result.stderr
    assert not any(c.startswith(("docker stop", "docker run", "docker rename")) for c in log), log


def test_ml_runner_dependencies_are_pinned() -> None:
    # DevOps T-RUNNER: без пинов пересборка того же SHA тянула fastapi 0.162 / pandas 3.1 / dateutil 3.0.
    text = (ROOT / "Dockerfile.ml-runner").read_text(encoding="utf-8")
    assert text.count("-c constraints-ml-runner.txt") == 2
    assert "constraints-ml-runner.txt ./" in text
    pins = {}
    for line in (ROOT / "constraints-ml-runner.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            name, sep, ver = line.partition("==")
            assert sep and ver, line
            pins[name.lower().replace("_", "-")] = ver
    for pkg in ("fastapi", "uvicorn", "pandas", "python-dateutil", "numpy", "scipy", "scikit-learn", "lightgbm", "torch", "pydantic"):
        assert pkg in pins, pkg
    assert pins["torch"].endswith("+cpu")


def test_fake_swap_rename_failure_returns_old_container(tmp_path: Path) -> None:
    # Ревью R1: сбой rename NAME → -pre- раньше давал rc=125 и оставлял остановленный runner с restart=no.
    result, log = _fake_stand(tmp_path, "swap", FAKE_FAIL_RENAME_PRE="1")
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "docker update --restart=unless-stopped haklolarp-ml-stand-runner" in log
    assert "docker start haklolarp-ml-stand-runner" in log
    assert not any(c.startswith("docker run ") for c in log)
    assert "прежний runner haklolarp-ml-stand-runner снова healthy; новый образ haklolarp-ml-runner:stand-454ba59 не принят" in result.stderr


def test_fake_auto_restore_docker_error_is_loud_rc3(tmp_path: Path) -> None:
    # Ревью R2: ошибка docker start внутри автоотката раньше давала rc=125 без «АВАРИЯ».
    result, log = _fake_stand(tmp_path, "swap", FAKE_NEW_HEALTH="unhealthy", FAKE_OLD_HEALTH="unhealthy", FAKE_FAIL_START="1")
    assert result.returncode == 3, (result.stdout, result.stderr)
    assert "АВАРИЯ" in result.stderr


@pytest.mark.parametrize("flag", ["FAKE_FAIL_UPDATE_NEW", "FAKE_FAIL_STOP_NEW", "FAKE_FAIL_RENAME_NEW"])
def test_fake_auto_restore_restore_failure_is_loud_rc3(tmp_path: Path, flag: str) -> None:
    # Ревью R2: новый healthy, но sha чужой; сбой update/stop нового внутри restore — не «автооткат выполнен».
    result, _log = _fake_stand(tmp_path, "swap", FAKE_SHA="unknown", **{flag: "1"})
    assert result.returncode == 3, (flag, result.stdout, result.stderr)
    assert "АВАРИЯ" in result.stderr
    assert "автооткат выполнен" not in result.stderr


@pytest.mark.parametrize("sig", ["TERM", "HUP", "INT", "PIPE"])
def test_fake_swap_signal_during_run_restores_old(tmp_path: Path, sig: str) -> None:
    # Сигнал во время docker run (rename уже был): автооткат, код 128+N, общий .info затёрт.
    result, log = _fake_stand(tmp_path, "swap", FAKE_SIGNAL_ON_RUN=sig)
    assert result.returncode == SIG_RC[sig], (sig, result.stdout, result.stderr)
    assert _restored(log), log
    if sig in ("HUP", "PIPE"):
        # Терминал/pipe закрыт: строки отката в файле сигнала, не в stderr.
        text = _hup_signal_log(tmp_path)
        assert f"прервано сигналом {sig}" in text
        assert "автооткат выполнен" in text
    else:
        assert f"прервано сигналом {sig}" in result.stderr
        assert "автооткат выполнен" in result.stderr
    assert "ok:" not in result.stdout and "ok:" not in result.stderr
    info = tmp_path / "haklo-stand.lock.info"
    assert info.is_file()
    assert info.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("flag", ["FAKE_FAIL_START", "FAKE_FAIL_RENAME_NEW"])
def test_fake_swap_signal_restore_failure_is_rc3(tmp_path: Path, flag: str) -> None:
    result, _log = _fake_stand(tmp_path, "swap", FAKE_SIGNAL_ON_RUN="TERM", **{flag: "1"})
    assert result.returncode == 3, (flag, result.stdout, result.stderr)
    assert "АВАРИЯ" in result.stderr
    assert "прервано сигналом TERM" in result.stderr


@pytest.mark.parametrize("sig", ["TERM", "HUP", "INT", "PIPE"])
def test_fake_swap_signal_before_rename_restarts_old(tmp_path: Path, sig: str) -> None:
    # Сигнал во время stop: rename в -pre- не выполняется, прежний контейнер запускается обратно.
    result, log = _fake_stand(tmp_path, "swap", FAKE_SIGNAL_ON_STOP=sig)
    assert result.returncode == SIG_RC[sig], (sig, result.stdout, result.stderr)
    assert not any(c.startswith("docker rename ") and "-pre-" in c for c in log), log
    assert "docker start haklolarp-ml-stand-runner" in log
    if sig in ("HUP", "PIPE"):
        assert f"прервано сигналом {sig}" in _hup_signal_log(tmp_path)
    else:
        assert f"прервано сигналом {sig}" in result.stderr
    assert "ok:" not in result.stdout


@pytest.mark.skipif(not hasattr(os, "fork"), reason="нет os.fork")
def test_stand_runner_hup_on_closed_tty_restores_old(tmp_path: Path) -> None:
    # Закрытый pty: ядро шлёт SIGHUP, запись в терминал — EIO. Откат должен дойти до restore.
    import pty
    import select
    import signal
    import time

    env, fdir = _fake_stand_env(tmp_path, FAKE_RUN_WAIT_HUP="1")
    pid, fd = pty.fork()
    if pid == 0:
        try:
            os.chdir(ROOT)
            os.execvpe("bash", ["bash", str(STAND_SCRIPT), "swap"], env)
        finally:
            os._exit(127)

    status = None
    try:
        started = fdir / "run-started"
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not started.is_file():
            readable, _, _ = select.select([fd], [], [], 0.1)
            if not readable:
                continue
            try:
                chunk = os.read(fd, 65536)
            except OSError:
                break
            if not chunk:
                break
        assert started.is_file(), "docker run не стартовал за 10 с"
        os.close(fd)
        fd = -1
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            wpid, status = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                break
            time.sleep(0.05)
        else:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            status = None
            pytest.fail("swap не завершился за 30 с после закрытия tty")
    finally:
        if fd >= 0:
            os.close(fd)
        if status is None:
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass

    assert status is not None and os.WIFEXITED(status), status
    assert os.WEXITSTATUS(status) == SIG_RC["HUP"], os.WEXITSTATUS(status)
    log = (fdir / "log").read_text(encoding="utf-8").splitlines()
    assert _restored(log), log
    text = _hup_signal_log(tmp_path)
    assert "прервано сигналом HUP" in text
    assert "автооткат выполнен" in text


@pytest.mark.parametrize("trigger", ["run_fails", "TERM"])
def test_stand_runner_closed_pipe_during_restore_completes(tmp_path: Path, trigger: str) -> None:
    # TL #330: stdout/stderr в pipe, читатель закрыт до отката. Первая же запись в auto_restore даёт
    # SIGPIPE/EPIPE — откат должен дойти до start прежнего, вывод — в файл сигнала.
    import signal
    import time

    fake = {"FAKE_RUN_WAIT_HUP": "1"}
    if trigger == "run_fails":
        fake["FAKE_RUN_RC"] = "125"
    env, fdir = _fake_stand_env(tmp_path, **fake)
    proc = subprocess.Popen(
        ["bash", str(STAND_SCRIPT), "swap"], cwd=ROOT, env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not (fdir / "run-started").is_file():
            time.sleep(0.05)
        assert (fdir / "run-started").is_file(), "docker run не стартовал за 10 с"
        proc.stdout.close()  # читатель ушёл: дальше любая запись в pipe — EPIPE
        if trigger == "TERM":
            proc.send_signal(signal.SIGTERM)  # trap сработает после docker run
        (fdir / "run-release").touch()
        rc = proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert rc == (SIG_RC["TERM"] if trigger == "TERM" else 1), rc
    log = (fdir / "log").read_text(encoding="utf-8").splitlines()
    assert _restored(log), log
    assert "автооткат выполнен" in _hup_signal_log(tmp_path)


def test_fake_swap_first_stop_failure_returns_old_container(tmp_path: Path) -> None:
    # Ревью R1: сбой первого docker stop (под NAME ещё старый) возвращает его в работу, run не начинается.
    result, log = _fake_stand(tmp_path, "swap", FAKE_FAIL_STOP_OLD="1")
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert "docker start haklolarp-ml-stand-runner" in log
    assert not any(c.startswith("docker run ") for c in log)
    assert "прежний runner haklolarp-ml-stand-runner снова healthy; новый образ haklolarp-ml-runner:stand-454ba59 не принят" in result.stderr


def test_fake_swap_custom_weights_dir_is_checked_and_mounted(tmp_path: Path) -> None:
    src = tmp_path / "stand" / "unet_rcnn@463c700b549a"
    result, log = _fake_stand(tmp_path, "swap", DTS_STAND_UNET_RCNN_SRC=str(src), DTS_STAND_UNET_RCNN="463c700b549a")
    assert result.returncode == 2 and "нет manifest.json или unet_rcnn.pt" in result.stderr
    assert not any(c.startswith(("docker stop", "docker run")) for c in log)
    src.mkdir(parents=True)
    (src / "manifest.json").write_text("{}")
    (src / "unet_rcnn.pt").write_bytes(b"x")
    result, log = _fake_stand(tmp_path, "swap", DTS_STAND_UNET_RCNN_SRC=str(src), DTS_STAND_UNET_RCNN="463c700b549a")
    assert result.returncode == 0, result.stderr
    run = next(c for c in log if c.startswith("docker run "))
    assert f"{src}:/opt/haklolarp-models-extra/unet_rcnn:ro" in run
    assert "dts.unet_rcnn=463c700b549a" in run


_PRE = "haklolarp-ml-stand-runner-pre-20261024T033410Z"


def _hold_ex(path: Path):
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    fh = path.open("a+")
    fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    return fh


@pytest.mark.parametrize("flag", ["FAKE_FAIL_UPDATE_CUR", "FAKE_FAIL_STOP_OLD", "FAKE_FAIL_START"])
def test_fake_rollback_restore_docker_failure_is_rc3(tmp_path: Path, flag: str) -> None:
    result, _log = _fake_stand(tmp_path, "rollback", _PRE, **{flag: "1"})
    assert result.returncode == 3, (flag, result.stdout, result.stderr)
    assert "АВАРИЯ" in result.stderr
    assert "не завершён" in result.stderr


def test_fake_rollback_unhealthy_is_rc3(tmp_path: Path) -> None:
    result, log = _fake_stand(tmp_path, "rollback", _PRE, FAKE_OLD_HEALTH="unhealthy")
    assert result.returncode == 3, result.stderr
    assert "АВАРИЯ" in result.stderr
    assert "не healthy" in result.stderr
    assert "docker start haklolarp-ml-stand-runner" in log


@pytest.mark.parametrize("extra", [{"FAKE_PRE_ROLE": "prod"}, {"FAKE_PRE_INSPECT_FAIL": "1"}])
def test_fake_auto_restore_pre_label_failure_is_rc3(tmp_path: Path, extra: dict[str, str]) -> None:
    # Метка прежнего внутри restore: раньше die давал rc=2, хотя новый контейнер уже стоял.
    result, _log = _fake_stand(tmp_path, "swap", FAKE_SHA="unknown", **extra)
    assert result.returncode == 3, (extra, result.stdout, result.stderr)
    assert "АВАРИЯ" in result.stderr


def test_fake_rollback_bad_pre_label_is_rc2(tmp_path: Path) -> None:
    result, log = _fake_stand(tmp_path, "rollback", _PRE, FAKE_PRE_ROLE="prod")
    assert result.returncode == 2, result.stderr
    assert "АВАРИЯ" not in result.stderr
    assert not any(c.startswith(("docker stop", "docker update", "docker rename", "docker start")) for c in log)


def test_fake_swap_src_requires_explicit_unet(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DTS_STAND_UNET_RCNN", raising=False)
    src = tmp_path / "stand" / "unet"
    src.mkdir(parents=True)
    (src / "manifest.json").write_text("{}\n", encoding="utf-8")
    (src / "unet_rcnn.pt").write_bytes(b"x")
    result, log = _fake_stand(tmp_path, "swap", DTS_STAND_UNET_RCNN_SRC=str(src))
    assert result.returncode == 2, result.stderr
    assert "явный DTS_STAND_UNET_RCNN" in result.stderr
    assert not any(c.startswith(("docker stop", "docker run", "docker rename", "docker update")) for c in log)


def test_fake_swap_unet_manifest_version_must_match(tmp_path: Path) -> None:
    src = tmp_path / "stand" / "unet"
    src.mkdir(parents=True)
    (src / "unet_rcnn.pt").write_bytes(b"x")
    bad = "aa" * 32
    (src / "manifest.json").write_text(
        '{"artifacts_sha256":{"unet_rcnn.pt":"%s"}}\n' % bad, encoding="utf-8",
    )
    result, log = _fake_stand(
        tmp_path, "swap", DTS_STAND_UNET_RCNN_SRC=str(src), DTS_STAND_UNET_RCNN="463c700b549a",
    )
    assert result.returncode == 2, result.stderr
    assert "не совпадает" in result.stderr
    assert not any(c.startswith(("docker stop", "docker run", "docker rename", "docker update")) for c in log)
    good = "463c700b549a" + "ab" * 26
    (src / "manifest.json").write_text(
        '{"artifacts_sha256":{"unet_rcnn.pt":"%s"}}\n' % good, encoding="utf-8",
    )
    result, log = _fake_stand(
        tmp_path, "swap", DTS_STAND_UNET_RCNN_SRC=str(src), DTS_STAND_UNET_RCNN="463c700b549a",
    )
    assert result.returncode == 0, result.stderr
    run = next(c for c in log if c.startswith("docker run "))
    assert "dts.unet_rcnn=463c700b549a" in run
    # Наоборот: в manifest 12 hex, в env полный sha с этим префиксом.
    (src / "manifest.json").write_text('{"version":"463c700b549a"}\n', encoding="utf-8")
    result, log = _fake_stand(
        tmp_path, "swap", DTS_STAND_UNET_RCNN_SRC=str(src), DTS_STAND_UNET_RCNN=good,
    )
    assert result.returncode == 0, result.stderr
    run = next(c for c in log if c.startswith("docker run "))
    assert f"dts.unet_rcnn={good}" in run


def test_fake_swap_stand_lock_busy(tmp_path: Path) -> None:
    lock = tmp_path / "haklo-stand.lock"
    fh = _hold_ex(lock)
    Path(str(lock) + ".info").write_text("2026-10-24T00:00:00Z who=holder pid=1 what=deploy\n", encoding="utf-8")
    try:
        result, log = _fake_stand(tmp_path, "swap")
    finally:
        fh.close()
    assert result.returncode == 2, result.stderr
    assert "STAND-LOCK-BUSY" in result.stderr
    assert "who=holder" in result.stderr
    assert not any(c.startswith(("docker stop", "docker run", "docker rename", "docker update")) for c in log)
    assert not (tmp_path / "backups" / ".stand-ml-runner.lock").exists()


def test_fake_rollback_stand_lock_busy(tmp_path: Path) -> None:
    lock = tmp_path / "haklo-stand.lock"
    fh = _hold_ex(lock)
    Path(str(lock) + ".info").write_text("who=holder pid=9 what=hold\n", encoding="utf-8")
    try:
        result, log = _fake_stand(tmp_path, "rollback", _PRE)
    finally:
        fh.close()
    assert result.returncode == 2, result.stderr
    assert "STAND-LOCK-BUSY" in result.stderr
    assert "who=holder" in result.stderr
    assert not any(c.startswith(("docker stop", "docker run", "docker rename", "docker update")) for c in log)


def test_fake_swap_stand_lock_held_skips_busy(tmp_path: Path) -> None:
    lock = tmp_path / "haklo-stand.lock"
    fh = _hold_ex(lock)
    info = Path(str(lock) + ".info")
    info.write_text("parent-holder\n", encoding="utf-8")
    try:
        result, _log = _fake_stand(
            tmp_path, "swap", DTS_STAND_LOCK_HELD="1", DTS_STAND_LOCK_WAIT="5",
        )
    finally:
        fh.close()
    assert result.returncode == 0, result.stderr
    assert "STAND-LOCK-BUSY" not in result.stderr
    assert info.read_text(encoding="utf-8") == "parent-holder\n"


def test_fake_swap_stand_lock_info_cleared_on_exit(tmp_path: Path) -> None:
    result, log = _fake_stand(tmp_path, "swap")
    assert result.returncode == 0, result.stderr
    infos = [c.split("LOCKINFO:", 1)[1] for c in log if c.startswith("LOCKINFO:")]
    assert infos, log
    assert "what=stand-ml-runner swap" in infos[0]
    assert "454ba59" in infos[0]
    assert "pid=" in infos[0]
    info = tmp_path / "haklo-stand.lock.info"
    assert info.is_file()
    assert info.read_text(encoding="utf-8") == ""


def test_fake_build_does_not_take_locks(tmp_path: Path) -> None:
    lock = tmp_path / "haklo-stand.lock"
    fh = _hold_ex(lock)
    try:
        result, _log = _fake_stand(tmp_path, "build")
    finally:
        fh.close()
    assert result.returncode == 0, result.stderr
    assert "STAND-LOCK" not in result.stderr
    assert not (tmp_path / "fake" / "flock.log").exists()
    info = Path(str(lock) + ".info")
    assert not info.exists() or info.read_text(encoding="utf-8") == ""


@pytest.mark.parametrize("mode,extra", [("swap", ()), ("rollback", (_PRE,))])
def test_fake_internal_lock_after_stand_lock(tmp_path: Path, mode: str, extra: tuple[str, ...]) -> None:
    # Внутренний занят, общий свободен: отказ 2, общий после выхода свободен, порядок flock 7 затем 8.
    internal = tmp_path / "backups" / ".stand-ml-runner.lock"
    fh = _hold_ex(internal)
    try:
        result, log = _fake_stand(tmp_path, mode, *extra)
    finally:
        fh.close()
    assert result.returncode == 2, (mode, result.stderr)
    assert "занят" in result.stderr
    stand = tmp_path / "haklo-stand.lock"
    assert stand.resolve() != internal.resolve()
    rel = subprocess.run(["flock", "-n", str(stand), "true"], check=False)
    assert rel.returncode == 0
    info = Path(str(stand) + ".info")
    assert not info.exists() or info.read_text(encoding="utf-8") == ""
    flog = (tmp_path / "fake" / "flock.log").read_text(encoding="utf-8").splitlines()
    fds = [line.split()[-1] for line in flog]
    assert "7" in fds and "8" in fds
    assert fds.index("7") < fds.index("8")
    assert not any(c.startswith(("docker stop", "docker run")) for c in log)
