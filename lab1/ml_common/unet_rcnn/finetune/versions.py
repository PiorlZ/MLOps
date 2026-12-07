# ruff: noqa: E401, E702
"""Хранилище версий весов: ROOT/versions/<sha12>/{unet_rcnn.pt, manifest.json, metrics.json}; ROOT/current, ROOT/previous — симлинки.

python -m ml_common.unet_rcnn.finetune.versions add ROOT CAND_DIR   # сохранить (без активации)
python -m ml_common.unet_rcnn.finetune.versions promote ROOT SHA12  # current -> SHA12, previous -> старый current
python -m ml_common.unet_rcnn.finetune.versions rollback ROOT       # current <-> previous
python -m ml_common.unet_rcnn.finetune.versions list ROOT
Каталог ROOT/current пригоден как DTS_UNET_RCNN_DIR (manifest.json + unet_rcnn.pt, sha сверяет сервис).
"""
from __future__ import annotations

import hashlib, json, os, shutil, sys
from pathlib import Path


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def add(root: Path, cand: Path) -> str:
    sha = _sha(cand / "unet_rcnn.pt"); man = json.loads((cand / "manifest.json").read_text())
    if man.get("artifacts_sha256", {}).get("unet_rcnn.pt") != sha:
        raise SystemExit("sha весов не совпадает с manifest")
    d = root / "versions" / sha[:12]; d.mkdir(parents=True, exist_ok=True)
    for n in ("unet_rcnn.pt", "manifest.json", "metrics.json"):
        if (cand / n).exists():
            shutil.copy2(cand / n, d / n)
    return sha[:12]


def _link(root: Path, name: str, target: str | None):
    p = root / name; tmp = root / f".{name}.tmp"
    if tmp.is_symlink() or tmp.exists():
        tmp.unlink()
    if target is None:
        if p.is_symlink():
            p.unlink()
        return
    os.symlink(f"versions/{target}", tmp); os.replace(tmp, p)


def _cur(root: Path, name: str) -> str | None:
    p = root / name
    return os.readlink(p).split("/")[-1] if p.is_symlink() else None


def promote(root: Path, sha12: str):
    if not (root / "versions" / sha12 / "unet_rcnn.pt").exists():
        raise SystemExit(f"нет версии {sha12}")
    old = _cur(root, "current")
    if old == sha12:
        return
    _link(root, "previous", old); _link(root, "current", sha12)


def rollback(root: Path):
    cur, prev = _cur(root, "current"), _cur(root, "previous")
    if prev is None:
        raise SystemExit("нет предыдущей версии")
    _link(root, "current", prev); _link(root, "previous", cur)


def main(argv=None):
    a = argv or sys.argv[1:]
    cmd, root = a[0], Path(a[1])
    if cmd == "add":
        print(add(root, Path(a[2])))
    elif cmd == "promote":
        promote(root, a[2])
    elif cmd == "rollback":
        rollback(root)
    print(json.dumps({"current": _cur(root, "current"), "previous": _cur(root, "previous"),
                      "versions": sorted(p.name for p in (root / "versions").glob("*"))} if (root / "versions").exists() else {}))


if __name__ == "__main__":
    main()
