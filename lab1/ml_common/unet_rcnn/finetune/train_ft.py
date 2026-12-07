# ruff: noqa: E401, E702
"""Дообучение unet_rcnn от текущих весов (run2) на всех допущенных записях сразу.

python -m ml_common.unet_rcnn.finetune.train_ft --set SET --init CUR/unet_rcnn.pt --out OUT --minutes 20 --device cuda
* Записи и роли — из SET/set_manifest.json (build_set, белый список). Записи holdout сюда не загружаются вовсе.
* У каждой train-записи хвост делится на val и test по 10 % (rules.split_rows): чекпоинт — по val
  [cut+GAP, cut2). Test [cut2+GAP, end) в обучение не входит, его меряет gate. Отметки holdout вырезаны весом 0.
* Метки: pseudo_labels из данных + отметки операторов с весом MARK_WEIGHT. Предсказания модели не используются.
"""
from __future__ import annotations

import argparse, hashlib, json, time
from pathlib import Path

import numpy as np
import torch

from ml_common.unet_rcnn.features import make_inputs
from ml_common.unet_rcnn.finetune.labels import MARK_WEIGHT, record_labels
from ml_common.unet_rcnn.finetune.rules import BAND_FRAC, GAP, band_bounds
from ml_common.unet_rcnn.model import ARCH, UNet
from ml_common.unet_rcnn.train import TILE, Sampler, evaluate, loss_fn, mask_input


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def train_records(man: dict, extra_holdout=()) -> list[dict]:
    """Записи для обучения: role=train И sha не в holdout-списке набора/фолда. Чужой sha фолда — ошибка.

    Двойная защита к build_set: даже если роль записи осталась train, а её sha есть в
    marks.holdout_records_sha256 (фолд LORO) или в --holdout-record, запись в обучение не идёт."""
    shas = {r["sha256"] for r in man["records"]}
    bad = [h for h in extra_holdout if h not in shas]
    if bad:
        raise SystemExit(f"--holdout-record не из набора: {bad}")
    hold = set((man.get("marks") or {}).get("holdout_records_sha256") or []) | set(extra_holdout)
    return [r for r in man["records"] if r["role"] == "train" and r["sha256"] not in hold]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--holdout-record", action="append", default=[], help="sha256 записи фолда LORO: не обучаться на ней")
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); rng_t = torch.Generator().manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "train.log", "a")
    def say(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    man = json.loads((a.set / "set_manifest.json").read_text())
    # только отметки дообучаемой модели (build_set уже отфильтровал; повторяем на случай старого набора)
    marks = [m for m in json.loads((a.set / "marks.json").read_text()) if (m.get("model") or "unet_rcnn") == man.get("model", "unet_rcnn")]
    train, val, used = [], [], []
    allowed = {r["sha256"] for r in train_records(man, a.holdout_record)}
    for r in man["records"]:
        if r["sha256"] not in allowed:
            say(f"skip holdout {r['name']} {r['sha256'][:12]}"); continue
        with np.load(a.set / r["npz"]) as d:
            d = dict(d)
        mk = [m for m in marks if m["source_sha256"] == r["sha256"]]
        X = make_inputs(d["clean"], d["z"], d["bg"], d["av"])
        L, W, nm = record_labels(d, mk)
        b = band_bounds(L.shape[0]); cut = b["cut"]; va, vb = b["val"]
        train.append((X[:, :cut], L[:cut], W[:cut]))
        val.append((X[:, va:vb], L[va:vb], W[va:vb]))
        used.append({"name": r["name"], "sha256": r["sha256"], "rows_train": cut, "marks": nm,
                     "rows": b["rows"], "cut": b["cut"], "cut2": b["cut2"], "gap": GAP,
                     "val_rows": b["val"], "test_rows": b["test"]})
        say(f"record {r['name']} {r['sha256'][:12]} {L.shape} train {cut} val {b['val']} test {b['test']} marks {nm}")
    sampler = Sampler(train, rng)
    # чаще берём тайлы вокруг отметок операторов (ячейки с весом MARK_WEIGHT)
    for i, (_, _, W) in enumerate(train):
        ys, xs = np.nonzero(W[::4, ::4] >= MARK_WEIGHT)
        if len(ys):
            sampler.pos[i] = (np.concatenate([sampler.pos[i][0], np.repeat(ys * 4, 4)]), np.concatenate([sampler.pos[i][1], np.repeat(xs * 4, 4)]))
    net = UNet(ARCH["base"], ARCH["depth"]).to(a.device)
    net.load_state_dict(torch.load(a.init, map_location=a.device))
    init_sha = sha256(a.init)
    v0 = evaluate(net, val); say(f"VAL init {json.dumps(v0)}")
    # Кандидат — лучший по валидации чекпоинт дообучения (не сами исходные веса): сравнение с текущей
    # версией делает gate на отложенных данных, а не этот выбор.
    best = -1.0; best_it = None; hist = [{"it": 0, "t": 0, **v0}]
    ck = a.out / "unet_rcnn.pt"
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    t0 = time.time(); budget = a.minutes * 60; it = 0
    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        warm = min(1.0, (it + 1) / 200)
        for g in opt.param_groups:
            g["lr"] = warm * a.lr * (0.5 * (1 + np.cos(np.pi * frac))) + 1e-5
        x, lab, w = sampler.batch(a.batch)
        x, lab, w = x.to(a.device), lab.to(a.device), w.to(a.device)
        xm, m = mask_input(x, rng_t)
        seg, rec = net(xm)
        loss, parts = loss_fn(seg, rec, x, lab, w, m)
        opt.zero_grad(); loss.backward(); opt.step(); it += 1
        if it % 100 == 0:
            say(f"it {it} t {time.time()-t0:.0f}s loss {float(loss):.4f} ce {parts[0]:.4f} dice {parts[1]:.4f} rec {parts[2]:.4f}")
        if it % a.eval_every == 0:
            v = evaluate(net, val); hist.append({"it": it, "t": time.time() - t0, **v}); say(f"VAL it {it} {json.dumps(v)}")
            if v["miou"] > best:
                best = v["miou"]; best_it = it; torch.save({k: v.cpu() for k, v in net.state_dict().items()}, ck); say(f"saved best {best:.4f}")
    v = evaluate(net, val); hist.append({"it": it, "t": time.time() - t0, **v})
    if v["miou"] > best:
        best = v["miou"]; best_it = it; torch.save({k: v.cpu() for k, v in net.state_dict().items()}, ck)
    sha = sha256(ck)
    manifest = {"model": "unet_rcnn", "arch": ARCH, "tile": TILE, "iterations": it, "minutes": (time.time() - t0) / 60,
                "parent_sha256": init_sha, "set_whitelist_sha256": man["whitelist_sha256"], "train_records": used,
                "holdout_records": [r["name"] for r in man["records"] if r["role"] == "holdout"],
                "row_split": {"band_frac": BAND_FRAC, "gap": GAP, "train": "[0, cut)", "val": "[cut+GAP, cut2)", "test": "[cut2+GAP, end)"},
                "val_init_miou": v0["miou"], "val_best_miou": best, "best_iteration": best_it, "history": hist,
                "labels": "pseudo_labels из данных (median_x + spatial_z, гистерезис 5/2.5, dev>=0.3C) + отметки операторов (вес %.0f); предсказания модели не используются" % MARK_WEIGHT,
                "experimental": True, "artifacts_sha256": {"unet_rcnn.pt": sha}}
    (a.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    say(f"DONE it {it} best {best:.4f} (init {v0['miou']:.4f}) sha {sha[:12]}")


if __name__ == "__main__":
    main()
