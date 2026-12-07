"""Собрать manifest.json с sha256 артефактов. Содержимое файлов не печатается.

Запуск из корня репозитория:
  python scripts/gen_weights_manifest.py --dir /opt/haklolarp-models/ens_gen2@d0e60b4c5277
  python scripts/gen_weights_manifest.py --dir <тот же каталог> --check
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from ml_common.service.weights import (  # noqa: E402
    PUBLISHED_MODEL_KEY,
    PUBLISHED_THRESHOLD,
    RELEASE_FILES,
    is_secret_name,
    probe_ens_gen2,
    reset_weights_cache,
    service_code_sha256,
    sha256_file,
)


def build_manifest(root: Path, model_key: str, threshold: float, purpose: str, code: str) -> dict:
    artifacts: dict[str, str] = {}
    skipped: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        relative = path.relative_to(root).as_posix()
        if is_secret_name(path):
            skipped.append(relative)
            continue
        artifacts[relative] = sha256_file(path)
    if not artifacts:
        raise SystemExit("no weight files to hash")
    missing = [name for name in RELEASE_FILES if name not in artifacts]
    return {
        "model_key": model_key,
        "purpose": purpose,
        "thresholds": {"ens_gen2": {"far_1e-3": threshold}},
        "scaling": {"center": 0.0, "scale": 1.0, "clip": 1.0},
        "decision_policies": {
            "status": "unknown_pending_review",
            "stage2_alarm_exclude": ["hvac_diurnal", "sensor_artifact"],
            "note": "ens_gen2 score is already in [0,1]; scaling is identity",
        },
        "artifacts_sha256": artifacts,
        "code_sha256": code,
        "skipped_secret_like": skipped,
        "missing_release": missing,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="write or check weights manifest.json")
    parser.add_argument("--dir", type=Path, required=True)
    parser.add_argument("--model-key", default=PUBLISHED_MODEL_KEY)
    parser.add_argument("--threshold", type=float, default=PUBLISHED_THRESHOLD)
    parser.add_argument("--purpose", default="ens_gen2 cpu inference")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true", help="verify sha256 and exit")
    parser.add_argument("--strict", action="store_true", help="exit 2 when a release file is absent")
    args = parser.parse_args(argv)
    if args.check:
        import os

        os.environ["DTS_MODELS_DIR"] = str(args.dir)
        reset_weights_cache()
        status = probe_ens_gen2()
        print(
            f"available={int(status.available)} verified={int(status.verified)} "
            f"reason={status.reason} model_key={status.model_key}"
        )
        return 0 if status.available else 1
    if not args.dir.is_dir():
        raise SystemExit(f"directory missing: {args.dir}")
    manifest = build_manifest(
        args.dir,
        args.model_key,
        args.threshold,
        args.purpose,
        service_code_sha256(),
    )
    missing = manifest.pop("missing_release")
    primary = manifest["artifacts_sha256"].get("models_release_gen2/s3_gen2_unet.pt")
    if isinstance(primary, str) and len(primary) == 64:
        manifest["model_key"] = "ens_gen2@" + primary[:12]
    destination = args.out or (args.dir / "manifest.json")
    destination.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"model_key={manifest['model_key']} files={len(manifest['artifacts_sha256'])} "
        f"skipped={len(manifest['skipped_secret_like'])} missing_release={len(missing)} out={destination}"
    )
    if args.strict and missing:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
