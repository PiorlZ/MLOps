# ruff: noqa: E401, E702
"""Обучение unet_rcnn на реальных трассах без ручной разметки (CPU).

python -m ml_common.unet_rcnn.train --cache DIR --out DIR --minutes 100
Кэш: DIR/<n>.npz с raw, valid, clean (median_x), z, bg, av, x, t (scripts: build_cache).
Сплит: запись 4 целиком отложена (тест); у остальных последние 20 % профилей по времени — валидация.
Данные и веса в git не попадают.
"""
from __future__ import annotations

import argparse, hashlib, json, time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ml_common.unet_rcnn.features import make_inputs, pseudo_labels
from ml_common.unet_rcnn.model import ARCH, UNet

TILE = 128
TRAIN_RECORDS = (1, 2, 3, 5, 6)
HOLDOUT = (4,)


def load(cache: Path, n: int):
    d = np.load(cache / f"{n}.npz")
    X = make_inputs(d["clean"], d["z"], d["bg"], d["av"])
    L, W = pseudo_labels(d["clean"], d["z"], d["bg"], d["av"])
    return X, L, W


class Sampler:
    def __init__(self, fields, rng):
        self.fields, self.rng = fields, rng
        self.pos = []
        for i, (_, L, _) in enumerate(fields):
            ys, xs = np.nonzero(L[::8, ::8])
            self.pos.append((ys * 8, xs * 8))
        sizes = np.array([L.size for _, L, _ in fields], float)
        self.p = sizes / sizes.sum()

    def tile(self):
        i = self.rng.choice(len(self.fields), p=self.p)
        X, L, W = self.fields[i]
        H, Wd = L.shape
        if self.rng.random() < 0.6 and len(self.pos[i][0]):
            k = self.rng.integers(len(self.pos[i][0]))
            cy, cx = self.pos[i][0][k], self.pos[i][1][k]
            y = int(np.clip(cy - self.rng.integers(TILE), 0, H - TILE))
            x = int(np.clip(cx - self.rng.integers(TILE), 0, Wd - TILE))
        else:
            y = int(self.rng.integers(0, H - TILE + 1)); x = int(self.rng.integers(0, Wd - TILE + 1))
        xt, lt, wt = X[:, y:y+TILE, x:x+TILE].copy(), L[y:y+TILE, x:x+TILE].copy(), W[y:y+TILE, x:x+TILE].copy()
        if self.rng.random() < .5:
            xt, lt, wt = xt[:, :, ::-1], lt[:, ::-1], wt[:, ::-1]
        if self.rng.random() < .5:
            xt, lt, wt = xt[:, ::-1], lt[::-1], wt[::-1]
        if self.rng.random() < .5:  # смена знака: нагрев <-> охлаждение
            xt = xt.copy(); xt[:3] *= -1
            lt = np.where(lt == 1, 2, np.where(lt == 2, 1, lt))
        g = self.rng.uniform(.7, 1.4)
        xt = xt.copy(); xt[:3] *= g
        xt[0] += self.rng.normal(0, .05, xt[0].shape)
        return np.ascontiguousarray(xt), np.ascontiguousarray(lt), np.ascontiguousarray(wt)

    def batch(self, b):
        xs, ls, ws = zip(*(self.tile() for _ in range(b)))
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ls)), torch.from_numpy(np.stack(ws))


def mask_input(x, rng_t, frac=0.03):
    """Noise2Self: прячем долю ячеек канала dev, сеть восстанавливает их по соседям."""
    m = (torch.rand(x.shape[0], 1, *x.shape[2:], generator=rng_t) < frac).to(x.device)
    xm = x.clone()
    xm[:, :1][m] = 0.0
    return xm, m


def loss_fn(seg, rec, x, lab, w, m):
    cw = torch.tensor([1.0, 3.0, 3.0], device=seg.device)
    ce = (F.cross_entropy(seg, lab, weight=cw, reduction="none") * w).sum() / w.sum().clamp_min(1)
    p = seg.softmax(1)
    dice = 0.0
    for c in (1, 2):
        pc, tc = p[:, c] * w, (lab == c).float() * w
        dice = dice + 1 - (2 * (pc * tc).sum() + 1) / (pc.sum() + tc.sum() + 1)
    mm = m[:, 0] & (x[:, 3] > 0)
    rl = (rec[:, 0][mm] - x[:, 0][mm]).abs().mean() if mm.any() else torch.zeros((), device=seg.device)
    return ce + 0.5 * dice + 0.2 * rl, (float(ce.detach()), float(dice.detach()), float(rl.detach()))


@torch.no_grad()
def evaluate(net, fields):
    net.eval()
    inter = np.zeros(3); union = np.zeros(3)
    for X, L, W in fields:
        prob = predict_prob(net, X)
        pred = prob.argmax(0)
        ok = W > 0
        for c in (1, 2):
            a, b = (pred == c) & ok, (L == c) & ok
            inter[c] += (a & b).sum(); union[c] += (a | b).sum()
    net.train()
    iou = inter[1:] / np.maximum(union[1:], 1)
    return {"iou_hot": float(iou[0]), "iou_cold": float(iou[1]), "miou": float(iou.mean())}


@torch.no_grad()
def predict_prob(net, X: np.ndarray) -> np.ndarray:
    m = net.multiple
    _, H, W = X.shape
    ph, pw = (-H) % m, (-W) % m
    dev = next(net.parameters()).device
    t = torch.from_numpy(X)[None].to(dev)
    t = F.pad(t, (0, pw, 0, ph), mode="replicate")
    seg, _ = net(t)
    return seg.softmax(1)[0, :, :H, :W].float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads); torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed); rng_t = torch.Generator().manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "train.log", "a")
    def say(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    train, val = [], []
    for n in TRAIN_RECORDS:
        X, L, W = load(a.cache, n)
        cut = int(L.shape[0] * 0.8)
        train.append((X[:, :cut], L[:cut], W[:cut]))
        val.append((X[:, cut + 8:], L[cut + 8:], W[cut + 8:]))
        say(f"record {n} {L.shape} train rows {cut}")
    hold = [load(a.cache, n) for n in HOLDOUT]
    sampler = Sampler(train, rng)
    net = UNet(ARCH["base"], ARCH["depth"]).to(a.device)
    say(f"params {sum(p.numel() for p in net.parameters())}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    t0 = time.time(); budget = a.minutes * 60; it = 0; best = -1; hist = []
    while time.time() - t0 < budget:
        frac = (time.time() - t0) / budget
        for gparam in opt.param_groups:
            gparam["lr"] = a.lr * (0.5 * (1 + np.cos(np.pi * frac))) + 5e-5
        x, lab, w = sampler.batch(a.batch)
        x, lab, w = x.to(a.device), lab.to(a.device), w.to(a.device)
        xm, m = mask_input(x, rng_t)
        seg, rec = net(xm)
        loss, parts = loss_fn(seg, rec, x, lab, w, m)
        opt.zero_grad(); loss.backward(); opt.step(); it += 1
        if it % 50 == 0:
            say(f"it {it} t {time.time()-t0:.0f}s loss {float(loss):.4f} ce {parts[0]:.4f} dice {parts[1]:.4f} rec {parts[2]:.4f}")
        if it % 400 == 0:
            v = evaluate(net, val)
            hist.append({"it": it, "t": time.time() - t0, **v})
            say(f"VAL it {it} {json.dumps(v)}")
            if v["miou"] > best:
                best = v["miou"]; torch.save({k: v.cpu() for k, v in net.state_dict().items()}, a.out / "unet_rcnn.pt")
                say(f"saved best miou {best:.4f}")
    v = evaluate(net, val); hist.append({"it": it, "t": time.time() - t0, **v})
    if v["miou"] > best:
        best = v["miou"]; torch.save({k: v.cpu() for k, v in net.state_dict().items()}, a.out / "unet_rcnn.pt")
    net.load_state_dict(torch.load(a.out / "unet_rcnn.pt", map_location=a.device))
    h = evaluate(net, hold)
    sha = hashlib.sha256((a.out / "unet_rcnn.pt").read_bytes()).hexdigest()
    manifest = {"model": "unet_rcnn", "arch": ARCH, "tile": TILE, "iterations": it, "minutes": (time.time()-t0)/60,
                "train_records": TRAIN_RECORDS, "holdout_records": HOLDOUT, "val_best_miou": best,
                "holdout_vs_pseudo": h, "history": hist, "labels": "pseudo: median_x + spatial_z hysteresis 5/2.5, dev>=0.3C, morphology, min 24 cells",
                "artifacts_sha256": {"unet_rcnn.pt": sha}}
    (a.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    say(f"DONE it {it} best {best:.4f} holdout {json.dumps(h)} sha {sha[:12]}")


if __name__ == "__main__":
    main()
