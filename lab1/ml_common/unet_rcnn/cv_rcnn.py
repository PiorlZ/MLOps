# ruff: noqa: E401, E702
"""Leave-one-record-out кросс-валидация unet_rcnn_v2 и финальное обучение на всех записях.

python -m ml_common.unet_rcnn.cv_rcnn --whitelist finetune/whitelist.json --cache-sha DIR \
    --stationary workbench/stationary.py --out DIR [--folds 1,2,3,4,5,6] [--final] [--iters 3000]

* Записи — только из белого списка по sha256 (6 CSV МГТС). Метки — псевдорамки из данных
  (pseudo_boxes: компоненты меток Spatial Z, стационарность — фильтр записи); предсказания не используются.
* Фолд k: запись k отложена целиком. Сеть с нуля (случайная инициализация, без run2/rcnn2 —
  они видели записи 1,2,3,5,6). Обучение на первых 80 % строк остальных пяти записей,
  фиксированное число итераций, берётся последний чекпоинт (без выбора по данным).
  Порог уверенности — максимум F1@IoU0.5 (без класса) на последних 20 % строк этих же пяти записей.
* Финал: все 6 записей целиком, те же гиперпараметры и итерации, порог = среднее порогов фолдов.
* Готовый фолд (есть manifest.json) пропускается — запуск можно повторять после обрыва.
Данные и веса в git не попадают.
"""
from __future__ import annotations

import argparse, hashlib, importlib.util, json, os, time
from pathlib import Path

import numpy as np
import torch

from ml_common.unet_rcnn.infer_rcnn import predict_full
from ml_common.unet_rcnn.rcnn_head import RCNN_ARCH, UNetRCNN, box_iou
from ml_common.unet_rcnn.train import load, loss_fn, mask_input
from ml_common.unet_rcnn.train_rcnn import SHAPES, Sampler, crop_boxes, evaluate, gpu_temp, pseudo_boxes, to_xyxy, whitelisted

RECORDS = (1, 2, 3, 4, 5, 6)
THRS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def f1_by_thr(net, fields):
    """{thr: (f1, prec, rec)} без класса, IoU ≥ 0.5, по полным полям."""
    preds = [(predict_full(net, X)[1:], B) for X, _L, _W, B, _C in fields]
    out = {}
    for thr in THRS:
        tp = fp = fn = 0
        for (b, s, _l), gb in preds:
            pb = torch.from_numpy(b[s >= thr]).float().reshape(-1, 4)
            g = torch.from_numpy(gb).float().reshape(-1, 4)
            if len(pb) and len(g):
                iou = box_iou(pb, g).numpy() >= 0.5
                tp += int(iou.any(1).sum()); fp += int((~iou.any(1)).sum()); fn += int((~iou.any(0)).sum())
            else:
                fp += len(pb); fn += len(g)
        ng = sum(len(gb) for _x, gb in preds)
        p = tp / max(tp + fp, 1); r = (ng - fn) / max(ng, 1)
        out[thr] = (2 * p * r / max(p + r, 1e-9), p, r)
    return out


def run(a, name, holdout, thr_fixed=None):
    out = a.out / name
    if (out / "manifest.json").is_file():
        print(f"skip {name} (done)", flush=True); return json.loads((out / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train.log", "a")
    def say(s):
        line = f"{time.strftime('%H:%M:%S')} [{name}] {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); rng_t = torch.Generator().manual_seed(a.seed)
    src = whitelisted(a.whitelist, a.cache_sha)
    spec = importlib.util.spec_from_file_location("stationary", a.stationary)
    st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
    train, val = [], []
    for n in RECORDS:
        if n == holdout:
            continue
        path, _role = src[n]
        X, L, W = load(path.parent, path.stem)
        d = np.load(path)
        items = pseudo_boxes(d["clean"], d["z"], d["bg"], d["av"], d["x"], d["t"], st.split_stationary)
        items = [{**i, "cls": {"hot": 1, "cold": 2}[i["pol"]]} for i in items]  # конфиг rcnn2: без класса «стационарная»
        B, C = to_xyxy(items)
        if thr_fixed is None:
            cut = int(L.shape[0] * 0.8)
            bt, ct = crop_boxes(B, C, 0, 0, cut, L.shape[1])
            bv, cv = crop_boxes(B, C, cut + 8, 0, L.shape[0] - cut - 8, L.shape[1])
            train.append((X[:, :cut], L[:cut], W[:cut], bt, ct)); val.append((X[:, cut + 8:], L[cut + 8:], W[cut + 8:], bv, cv))
        else:
            train.append((X, L, W, B, C))
        say(f"record {n} sha {path.stem} boxes {len(B)}")
    net = UNetRCNN().to(a.device)  # с нуля
    up = list(net.unet.parameters()); ids = {id(p) for p in up}
    hp = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": up, "base": a.unet_lr}, {"params": hp, "base": a.lr}], weight_decay=1e-4)
    sampler = Sampler(train, rng)
    t0 = time.time(); slow = 0.0; hot_since = None; last_t = 0; it = 0; stopped = None
    while it < a.iters:
        if time.time() - last_t > 30:
            last_t = time.time(); temp = gpu_temp(a.gpu_log)
            if temp is not None and temp >= 87:
                stopped = f"gpu {temp}C"; say(f"STOP {stopped}"); break
            if temp is not None and temp >= 83:
                hot_since = hot_since or time.time(); slow = min(1.0, slow + 0.1)
                if time.time() - hot_since > 600:
                    stopped = f"gpu >83C 10 min ({temp})"; say(f"STOP {stopped}"); break
                say(f"gpu {temp}C: throttle {slow:.1f}s/it")
            else:
                hot_since = None; slow = max(0.0, slow - 0.05)
        frac = it / a.iters; warm = min(1.0, (it + 1) / 300)
        for g in opt.param_groups:
            g["lr"] = g["base"] * warm * 0.5 * (1 + np.cos(np.pi * frac)) + 1e-6
        x, lab, w, tg = sampler.batch(a.cells)
        x, lab, w = x.to(a.device), lab.to(a.device), w.to(a.device)
        tg = [{k: v.to(a.device) for k, v in t.items()} for t in tg]
        xm, m = mask_input(x, rng_t)
        seg, rec, L = net(xm, tg)
        l_seg, _ = loss_fn(seg, rec, x, lab, w, m)
        loss = L["rpn_obj"] + L["rpn_box"] + L["cls"] + L["box"] + a.seg_w * l_seg
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0); opt.step(); it += 1
        if slow:
            time.sleep(slow)
        if it % 100 == 0:
            say(f"it {it} t {time.time()-t0:.0f}s loss {float(loss.detach()):.4f} seg {float(l_seg.detach()):.4f}")
    torch.save({k: t.cpu() for k, t in net.state_dict().items()}, out / "unet_rcnn_v2.pt")
    net.eval()
    if thr_fixed is None:
        f1 = f1_by_thr(net, val)
        thr = max(THRS, key=lambda t: (round(f1[t][0], 4), -t))
        v = evaluate(net, val)
        say(f"val F1 by thr {json.dumps({k: [round(x, 3) for x in f] for k, f in f1.items()})} -> thr {thr}; val {json.dumps(v)}")
    else:
        thr, f1, v = thr_fixed, None, None
    sha = hashlib.sha256((out / "unet_rcnn_v2.pt").read_bytes()).hexdigest()
    man = {"model": "unet_rcnn_v2", "arch": RCNN_ARCH, "shapes": SHAPES, "cv": name, "holdout_record": holdout,
           "train_records": [n for n in RECORDS if n != holdout], "init": "scratch", "iterations": it, "stopped": stopped,
           "minutes": (time.time() - t0) / 60, "lr": a.lr, "unet_lr": a.unet_lr, "cells": a.cells, "seed": a.seed,
           "det_thr": thr, "val_f1_by_thr": f1, "val": v, "stationary_class": False,
           "whitelist_sha256": hashlib.sha256(a.whitelist.read_bytes()).hexdigest(),
           "records_sha256": {n: src[n][0].stem for n in RECORDS if n != holdout},
           "labels": "pseudo boxes from data (spatial_z hysteresis components); no model predictions",
           "artifacts_sha256": {"unet_rcnn_v2.pt": sha}}
    (out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    say(f"DONE it {it} thr {thr} sha {sha[:12]} {man['minutes']:.1f} min")
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--whitelist", type=Path, required=True)
    ap.add_argument("--cache-sha", type=Path, required=True)
    ap.add_argument("--stationary", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds", default="1,2,3,4,5,6")
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--cells", type=int, default=16 * 256 * 256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--unet-lr", type=float, default=1e-3)
    ap.add_argument("--seg-w", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-log", type=Path, default=Path(os.path.expanduser("~/dts_train/logs/gpu.log")))
    a = ap.parse_args()
    thrs = []
    for k in [int(s) for s in a.folds.split(",") if s]:
        thrs.append(run(a, f"fold{k}", k)["det_thr"])
    if a.final:
        if len(thrs) != len(RECORDS):
            raise SystemExit("финал только после всех 6 фолдов")
        run(a, "final", None, thr_fixed=round(float(np.mean(thrs)), 3))


if __name__ == "__main__":
    main()
