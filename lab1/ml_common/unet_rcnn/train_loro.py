# ruff: noqa: E401, E702
"""LORO-переобучение U-Net в рецепте 463c (train.py@9aa68b6) — один фолд на запуск (T-LORO).

python -m ml_common.unet_rcnn.train_loro --cache DIR --holdout K --out DIR [--iters 23456] [--device cuda]

* Отличия от train.py: (1) отложена запись K, а не 4; (2) запись K НЕ загружается вовсе — ни признаки,
  ни псевдометки, ни статистики (признаки/метки считаются по каждой записи отдельно из неё самой);
  (3) фиксированное число итераций (по умолчанию 23456 = run2/463c) и косинус по доле итераций вместо
  бюджета времени — чтобы результат не зависел от скорости GPU и параллельных фолдов.
* Остальное как в 463c: тайл 128, batch 16, AdamW lr 2e-3 wd 1e-4, seed 0, val — последние 20 % строк
  обучающих записей (зазор 8), чекпоинт — лучший val mIoU каждые 400 итераций, Noise2Self-маска 3 %.
* GPU: температура из gpu.log монитора; ≥83 °C — пауза-троттлинг, ≥87 °C или >83 °C 10 мин — стоп.
Веса и данные в git не попадают.
"""
from __future__ import annotations

import argparse, hashlib, json, os, time
from pathlib import Path

import numpy as np
import torch

from ml_common.unet_rcnn.model import ARCH, UNet
from ml_common.unet_rcnn.train import TILE, Sampler, evaluate, load, loss_fn, mask_input

RECORDS = (1, 2, 3, 4, 5, 6)
RECIPE = {"source": "ml_common/unet_rcnn/train.py@9aa68b6 (unet_rcnn@463c700b549a)", "tile": TILE, "batch": 16,
          "lr": 2e-3, "weight_decay": 1e-4, "seed": 0, "iters": 23456, "val_frac": 0.2, "val_gap": 8, "val_every": 400}


def fold_records(holdout: int) -> tuple[int, ...]:
    if holdout not in RECORDS:
        raise SystemExit(f"holdout {holdout} не из {RECORDS}")
    return tuple(n for n in RECORDS if n != holdout)


def gpu_temp(path: Path) -> float | None:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 400))
            line = f.read().decode(errors="ignore").strip().splitlines()[-1]
        return float(line.split()[-2])
    except Exception:  # noqa: BLE001
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--holdout", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--iters", type=int, default=RECIPE["iters"])
    ap.add_argument("--batch", type=int, default=RECIPE["batch"])
    ap.add_argument("--lr", type=float, default=RECIPE["lr"])
    ap.add_argument("--seed", type=int, default=RECIPE["seed"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-log", type=Path, default=Path(os.path.expanduser("~/dts_train/logs/gpu.log")))
    a = ap.parse_args(argv)
    train_recs = fold_records(a.holdout)
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed); rng_t = torch.Generator().manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "train.log", "a")

    def say(s):
        line = f"{time.strftime('%H:%M:%S')} [fold{a.holdout}] {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()

    train, val, data_sha = [], [], {}
    for n in train_recs:  # отложенная запись не открывается
        p = a.cache / f"{n}.npz"
        data_sha[n] = hashlib.sha256(p.read_bytes()).hexdigest()
        X, L, W = load(a.cache, n)
        cut = int(L.shape[0] * 0.8)
        train.append((X[:, :cut], L[:cut], W[:cut])); val.append((X[:, cut + 8:], L[cut + 8:], W[cut + 8:]))
        say(f"record {n} {L.shape} train rows {cut} sha {data_sha[n][:12]}")
    sampler = Sampler(train, rng)
    net = UNet(ARCH["base"], ARCH["depth"]).to(a.device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    t0 = time.time(); started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    it = 0; best = -1.0; hist = []; slow = 0.0; hot_since = None; last_t = 0.0; stopped = None
    while it < a.iters:
        if a.device != "cpu" and time.time() - last_t > 30:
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
        frac = it / a.iters
        for g in opt.param_groups:
            g["lr"] = a.lr * (0.5 * (1 + np.cos(np.pi * frac))) + 5e-5
        x, lab, w = sampler.batch(a.batch)
        x, lab, w = x.to(a.device), lab.to(a.device), w.to(a.device)
        xm, m = mask_input(x, rng_t)
        seg, rec = net(xm)
        loss, parts = loss_fn(seg, rec, x, lab, w, m)
        if not torch.isfinite(loss):
            stopped = f"non-finite loss at it {it}"; say(f"STOP {stopped}"); break
        opt.zero_grad(); loss.backward(); opt.step(); it += 1
        if slow:
            time.sleep(slow)
        if it % 200 == 0:
            say(f"it {it} t {time.time()-t0:.0f}s loss {float(loss.detach()):.4f} ce {parts[0]:.4f} dice {parts[1]:.4f} rec {parts[2]:.4f}")
        if it % RECIPE["val_every"] == 0 or it == a.iters:
            v = evaluate(net, val); hist.append({"it": it, "t": time.time() - t0, **v})
            if v["miou"] > best:
                best = v["miou"]; torch.save({k: t.cpu() for k, t in net.state_dict().items()}, a.out / "unet_rcnn.pt")
                say(f"VAL it {it} {json.dumps(v)} saved best")
    sha = hashlib.sha256((a.out / "unet_rcnn.pt").read_bytes()).hexdigest() if (a.out / "unet_rcnn.pt").is_file() else None
    man = {"model": "unet_rcnn", "recipe": "463c-LORO", "recipe_params": {**RECIPE, "iters": a.iters, "batch": a.batch, "lr": a.lr, "seed": a.seed},
           "arch": ARCH, "cv": f"fold{a.holdout}", "holdout_record": a.holdout, "train_records": list(train_recs),
           "init": "scratch", "iterations": it, "stopped": stopped, "minutes": (time.time() - t0) / 60,
           "started_utc": started, "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "val_best_miou": best, "history": hist, "data_sha256": {str(k): v for k, v in data_sha.items()},
           "labels": "pseudo: median_x + spatial_z hysteresis 5/2.5, dev>=0.3C, morphology, min 24 cells",
           "device": a.device, "torch": torch.__version__, "artifacts_sha256": {"unet_rcnn.pt": sha}}
    (a.out / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1))
    say(f"DONE it {it} best {best:.4f} sha {(sha or '-')[:12]} stopped {stopped}")


if __name__ == "__main__":
    main()
