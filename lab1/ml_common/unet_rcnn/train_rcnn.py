# ruff: noqa: E401, E702
"""Обучение unet_rcnn_v2 (U-Net + Faster R-CNN) на реальных трассах без ручной разметки.

python -m ml_common.unet_rcnn.train_rcnn --cache DIR --boxes pseudo_boxes.json --init run2/unet_rcnn.pt --out DIR
Псевдобоксы: связные компоненты псевдометок (Spatial Z, гистерезис) → бокс; компоненты,
которые фильтр стационарных полос (workbench/stationary.py) признал полосой, получают
класс 3 «стационарная». См. pseudo_boxes(). Запись 4 целиком отложена; у остальных
последние 20 % профилей — валидация. Данные и веса в git не попадают.
"""
from __future__ import annotations

import argparse, hashlib, json, os, time
from pathlib import Path

import numpy as np
import torch

from ml_common.unet_rcnn.features import pseudo_labels
from ml_common.unet_rcnn.infer_rcnn import predict_full, select
from ml_common.unet_rcnn.rcnn_head import RCNN_ARCH, UNetRCNN
from ml_common.unet_rcnn.train import load, loss_fn, mask_input

TRAIN_RECORDS = (1, 2, 3, 5, 6)
HOLDOUT = (4,)
SHAPES = ((256, 256, 1.0), (96, 640, 1.0), (512, 128, 1.0))  # строки x столбцы, доля батча


def pseudo_boxes(clean, z, bg, av, x, t, split_stationary):
    """[(r0, c0, r1, c1), класс] из псевдометок; split_stationary(zones, field, valid, x, t)."""
    from scipy import ndimage as ndi
    L, _ = pseudo_labels(clean, z, bg, av)
    zones = []
    for cls, pol in ((1, "hot"), (2, "cold")):
        lab, _n = ndi.label(L == cls, structure=np.ones((3, 3)))
        for sl in ndi.find_objects(lab):
            r0, r1, c0, c1 = sl[0].start, sl[0].stop - 1, sl[1].start, sl[1].stop - 1
            zones.append({"polarity": pol, "start_m": float(x[c0]), "end_m": float(x[c1]),
                          "t_start_s": float(t[r0]), "t_end_s": float(t[r1]), "box": [r0, c0, r1 + 1, c1 + 1]})
    kept, hid = split_stationary(zones, clean, np.asarray(av, bool), x, t)
    pol = {"hot": 1, "cold": 2}
    return ([{"box": zz["box"], "cls": pol[zz["polarity"]], "pol": zz["polarity"]} for zz in kept]
            + [{"box": zz["box"], "cls": 3, "pol": zz["polarity"]} for zz in hid])


def whitelisted(whitelist: Path, cache_sha: Path) -> dict[int, tuple[Path, str]]:
    """n -> (npz по sha256 CSV из белого списка, роль). Чужие файлы не берутся."""
    wl = json.loads(Path(whitelist).read_text())
    out = {}
    for r in wl["records"]:
        n = int(r["name"].split(".")[0])
        p = Path(cache_sha) / f"{r['sha256'][:16]}.npz"
        if not p.is_file():
            raise SystemExit(f"нет кэша для {r['name']} ({r['sha256'][:16]})")
        out[n] = (p, r["role"])
    if out.get(4, (None, ""))[1] != "holdout":
        raise SystemExit("запись 4 должна быть holdout в белом списке")
    return out


def window_rows(n_rows: int, n_cols: int, budget: int = 1_000_000) -> int:
    """Высота окна, которое веб/eval отдают в detect_field (бюджет 1M ячеек)."""
    return max(16, min(n_rows, budget // max(n_cols, 1)))


def to_xyxy(items):
    if not items:
        return np.zeros((0, 4), np.float32), np.zeros(0, np.int64)
    b = np.array([[i["box"][1], i["box"][0], i["box"][3], i["box"][2]] for i in items], np.float32)
    return b, np.array([i["cls"] for i in items], np.int64)


def crop_boxes(boxes, labels, r0, c0, h, w, partial=False):
    """Обрезать боксы окном; оставить, если видно ≥30 % площади или ≥24 строк и ≥50 % ширины.

    partial=True (окна инференса): оставить любой видимый кусок от 6 строк и 50 % ширины —
    detect_field получает такие же обрезанные окна и должен отдать кусок события.
    """
    if not len(boxes):
        return boxes, labels
    b = boxes.copy(); b[:, [0, 2]] -= c0; b[:, [1, 3]] -= r0
    cb = b.copy(); cb[:, [0, 2]] = cb[:, [0, 2]].clip(0, w); cb[:, [1, 3]] = cb[:, [1, 3]].clip(0, h)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    ch, cw = cb[:, 3] - cb[:, 1], cb[:, 2] - cb[:, 0]
    ok = (ch >= 2) & (cw >= 2) & ((ch * cw >= 0.3 * area) | ((ch >= 24) & (cw >= 0.5 * (b[:, 2] - b[:, 0]))))
    if partial:
        ok |= (ch >= 6) & (cw >= 2) & (cw >= 0.5 * (b[:, 2] - b[:, 0]))
    return cb[ok], labels[ok]


class Sampler:
    def __init__(self, fields, rng, win=None, partial=False):
        self.fields, self.rng, self.win, self.partial = fields, rng, win, partial
        sizes = np.array([f[1].size for f in fields], float)
        self.p = sizes / sizes.sum()

    def tile(self, th, tw, i=None):
        rng = self.rng
        if i is None:
            i = rng.choice(len(self.fields), p=self.p)
        X, L, W, B, C = self.fields[i]
        H, Wd = L.shape
        th, tw = min(th, H // 16 * 16), min(tw, Wd // 16 * 16)
        if rng.random() < 0.7 and len(B):
            k = rng.integers(len(B)); bx = B[k]
            cy = rng.uniform(bx[1], bx[3]); cx = rng.uniform(bx[0], bx[2])
            y = int(np.clip(cy - rng.integers(th), 0, H - th)); x = int(np.clip(cx - rng.integers(tw), 0, Wd - tw))
        else:
            y = int(rng.integers(0, H - th + 1)); x = int(rng.integers(0, Wd - tw + 1))
        xt, lt, wt = X[:, y:y + th, x:x + tw].copy(), L[y:y + th, x:x + tw].copy(), W[y:y + th, x:x + tw].copy()
        bb, cc = crop_boxes(B, C, y, x, th, tw, self.partial)
        if rng.random() < .5:  # зеркально по расстоянию
            xt, lt, wt = xt[:, :, ::-1], lt[:, ::-1], wt[:, ::-1]
            bb = bb.copy(); bb[:, [0, 2]] = tw - bb[:, [2, 0]]
        if rng.random() < .5:  # обратное время
            xt, lt, wt = xt[:, ::-1], lt[::-1], wt[::-1]
            bb = bb.copy(); bb[:, [1, 3]] = th - bb[:, [3, 1]]
        if rng.random() < .5:  # нагрев <-> охлаждение
            xt = xt.copy(); xt[:3] *= -1
            lt = np.where(lt == 1, 2, np.where(lt == 2, 1, lt))
            cc = np.where(cc == 1, 2, np.where(cc == 2, 1, cc))
        g = rng.uniform(.7, 1.4)
        xt = xt.copy(); xt[:3] *= g
        xt[0] += rng.normal(0, .05, xt[0].shape)
        return np.ascontiguousarray(xt), np.ascontiguousarray(lt), np.ascontiguousarray(wt), bb, cc

    def batch(self, cells):
        rec = None
        if self.win is not None and self.rng.random() < self.win[0]:
            # окно во всю высоту окна инференса этой записи
            rec = int(self.rng.choice(len(self.fields), p=self.p))
            th = self.win[1][rec] // 16 * 16
            tw = max(128, min(1024, cells // (2 * th)) // 16 * 16)
        else:
            k = self.rng.integers(len(SHAPES)); th, tw, _ = SHAPES[k]
        n = max(1, cells // (th * tw))
        tiles = [self.tile(th, tw, rec) for _ in range(n)]
        hh = min(t[1].shape[0] for t in tiles); ww = min(t[1].shape[1] for t in tiles)
        xs = torch.from_numpy(np.stack([t[0][:, :hh, :ww] for t in tiles]))
        ls = torch.from_numpy(np.stack([t[1][:hh, :ww] for t in tiles]))
        ws = torch.from_numpy(np.stack([t[2][:hh, :ww] for t in tiles]))
        tg = [{"boxes": torch.from_numpy(t[3]).float(), "labels": torch.from_numpy(t[4]).long()} for t in tiles]
        return xs, ls, ws, tg


def ap50(preds, gts, classes=(1, 2, 3), thr=0.5):
    """VOC AP (все точки) по классам. preds/gts: [(boxes, scores, labels)], [(boxes, labels)]."""
    out = {}
    for c in classes:
        recs = []; npos = 0
        for (pb, ps, pl), (gb, gl) in zip(preds, gts):
            g = gb[gl == c]; npos += len(g); used = np.zeros(len(g), bool)
            p = pb[pl == c]; s = ps[pl == c]
            for j in np.argsort(-s):
                ok = False
                if len(g):
                    lt = np.maximum(p[j, :2], g[:, :2]); rb = np.minimum(p[j, 2:], g[:, 2:])
                    inter = np.prod(np.clip(rb - lt, 0, None), 1)
                    iou = inter / ((p[j, 2] - p[j, 0]) * (p[j, 3] - p[j, 1]) + (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1]) - inter)
                    iou[used] = -1
                    m = int(np.argmax(iou))
                    if iou[m] >= thr:
                        used[m] = True; ok = True
                recs.append((s[j], ok))
        if npos == 0:
            continue
        recs.sort(key=lambda r: -r[0])
        tp = np.cumsum([r[1] for r in recs]); fp = np.cumsum([not r[1] for r in recs])
        rec = tp / npos if len(recs) else np.zeros(0); prec = tp / np.maximum(tp + fp, 1) if len(recs) else np.zeros(0)
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]
        out[c] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return out


def summarize_ap(ap):
    names = {1: "hot", 2: "cold", 3: "stationary"}
    res = {f"ap50_{names[c]}": v for c, v in ap.items()}
    ev = [ap[c] for c in (1, 2) if c in ap]
    res["ap50_events"] = float(np.mean(ev)) if ev else None
    res["ap50_mean"] = float(np.mean(list(ap.values()))) if ap else None
    return res


@torch.no_grad()
def evaluate(net, fields):
    preds, gts = [], []
    inter = np.zeros(3); union = np.zeros(3)
    for X, L, W, B, C in fields:
        prob, b, s, lab = predict_full(net, X)
        preds.append((b, s, lab)); gts.append((B, C))
        pred = prob.argmax(0); ok = W > 0
        for c in (1, 2):
            a, g = (pred == c) & ok, (L == c) & ok
            inter[c] += (a & g).sum(); union[c] += (a | g).sum()
    iou = inter[1:] / np.maximum(union[1:], 1)
    out = {"miou": float(iou.mean()), "iou_hot": float(iou[0]), "iou_cold": float(iou[1]), **summarize_ap(ap50(preds, gts))}
    # число зон при рабочем пороге (контроль переразметки)
    out["n_det"] = int(sum(len(select(*p)[0]) for p in preds)); out["n_gt"] = int(sum(len(g[0]) for g in gts))
    return out


def gpu_temp(path: Path) -> float | None:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 400))
            line = f.read().decode(errors="ignore").strip().splitlines()[-1]
        return float(line.split()[-2])
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, help="каталог <n>.npz (без --whitelist)")
    ap.add_argument("--boxes", type=Path, help="готовые псевдобоксы (json); иначе считаются тут из данных")
    ap.add_argument("--stationary", type=Path, help="workbench/stationary.py для псевдобоксов из данных")
    ap.add_argument("--init", type=Path, required=True, help="веса U-Net run2 (state_dict UNet) или UNetRCNN при --init-full")
    ap.add_argument("--init-full", action="store_true", help="--init — полный state_dict UNetRCNN (дообучение)")
    ap.add_argument("--whitelist", type=Path, help="finetune/whitelist.json: записи по sha256")
    ap.add_argument("--cache-sha", type=Path, help="каталог <sha256[:16]>.npz для --whitelist")
    ap.add_argument("--win-frac", type=float, default=0.0, help="доля батчей окнами высоты окна инференса")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--cells", type=int, default=16 * 256 * 256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--unet-lr", type=float, default=2e-4)
    ap.add_argument("--seg-w", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-stationary-class", action="store_true",
                    help="полосы учить как нагрев/охлаждение; стационарность решает фильтр записи")
    ap.add_argument("--gpu-log", type=Path, default=Path(os.path.expanduser("~/dts_train/logs/gpu.log")))
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); rng_t = torch.Generator().manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    log = open(a.out / "train.log", "a")
    def say(s):
        line = f"{time.strftime('%H:%M:%S')} {s}"; print(line, flush=True); log.write(line + "\n"); log.flush()
    if a.boxes:
        allboxes = json.loads(a.boxes.read_text())
    else:
        import importlib.util
        spec = importlib.util.spec_from_file_location("stationary", a.stationary)
        st = importlib.util.module_from_spec(spec); spec.loader.exec_module(st)
        allboxes = {}
        for n in TRAIN_RECORDS + HOLDOUT:
            p = (whitelisted(a.whitelist, a.cache_sha)[n][0] if a.whitelist else a.cache / f"{n}.npz")
            d = np.load(p)
            allboxes[str(n)] = pseudo_boxes(d["clean"], d["z"], d["bg"], d["av"], d["x"], d["t"], st.split_stationary)
        (a.out / "pseudo_boxes.json").write_text(json.dumps(allboxes))
        say("pseudo boxes from data: " + " ".join(f"{k}:{len(v)}" for k, v in allboxes.items()))
    if a.no_stationary_class:
        allboxes = {k: [{**i, "cls": {"hot": 1, "cold": 2}[i["pol"]]} for i in v] for k, v in allboxes.items()}
    train, val, hold = [], [], []; wins = []
    src = whitelisted(a.whitelist, a.cache_sha) if a.whitelist else None
    if src:
        say(f"whitelist {a.whitelist.name}: " + ", ".join(f"{n}:{r}" for n, (_p, r) in sorted(src.items())))
    for n in TRAIN_RECORDS + HOLDOUT:
        if src:
            path, role = src[n]
            if (role == "holdout") != (n in HOLDOUT):
                raise SystemExit(f"роль записи {n} в белом списке: {role}")
            X, L, W = load(path.parent, path.stem)
        else:
            X, L, W = load(a.cache, n)
        B, C = to_xyxy(allboxes[str(n)])
        if n in HOLDOUT:
            hold.append((X, L, W, B, C)); continue
        cut = int(L.shape[0] * 0.8)
        bt, ct = crop_boxes(B, C, 0, 0, cut, L.shape[1])
        bv, cv = crop_boxes(B, C, cut + 8, 0, L.shape[0] - cut - 8, L.shape[1])
        train.append((X[:, :cut], L[:cut], W[:cut], bt, ct)); wins.append(min(cut, window_rows(L.shape[0], L.shape[1])))
        val.append((X[:, cut + 8:], L[cut + 8:], W[cut + 8:], bv, cv))
        say(f"record {n} {L.shape} boxes train {len(bt)} {np.bincount(ct, minlength=4)[1:].tolist()} val {len(bv)}")
    say(f"holdout boxes {len(hold[0][3])} {np.bincount(hold[0][4], minlength=4)[1:].tolist()}")
    net = UNetRCNN().to(a.device)
    sd = torch.load(a.init, map_location="cpu", weights_only=True)
    (net if a.init_full else net.unet).load_state_dict(sd)
    say(f"init unet from {a.init.name}; params {sum(p.numel() for p in net.parameters())}")
    up = list(net.unet.parameters()); ids = {id(p) for p in up}
    hp = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": up, "lr": a.unet_lr, "base": a.unet_lr}, {"params": hp, "lr": a.lr, "base": a.lr}], weight_decay=1e-4)
    sampler = Sampler(train, rng, (a.win_frac, wins) if a.win_frac > 0 else None, partial=a.win_frac > 0)
    if a.win_frac > 0:
        say(f"window tiles frac {a.win_frac}, rows {wins}")
    t0 = time.time(); budget = a.minutes * 60; it = 0; best = -1.0; hist = []; slow = 0.0; hot_since = None; last_temp_t = 0
    v0 = evaluate(net, val); say(f"VAL it 0 {json.dumps(v0)}"); net.train()
    if a.init_full:  # дообучение: старт — уже кандидат
        best = (v0["ap50_mean"] or 0) + 0.5 * v0["miou"]
        torch.save({k: t.cpu() for k, t in net.state_dict().items()}, a.out / "unet_rcnn_v2.pt")
    while time.time() - t0 < budget:
        if time.time() - last_temp_t > 30:
            last_temp_t = time.time(); temp = gpu_temp(a.gpu_log)
            if temp is not None and temp >= 87:
                say(f"STOP gpu temp {temp}"); break
            if temp is not None and temp >= 83:
                hot_since = hot_since or time.time(); slow = min(1.0, slow + 0.1)
                if time.time() - hot_since > 600:
                    say(f"STOP gpu >83C for 10 min ({temp})"); break
                say(f"gpu temp {temp}: throttle sleep {slow:.1f}s/it")
            else:
                hot_since = None; slow = max(0.0, slow - 0.05)
        frac = (time.time() - t0) / budget
        warm = min(1.0, (it + 1) / 300)
        for g in opt.param_groups:
            g["lr"] = g["base"] * warm * (0.5 * (1 + np.cos(np.pi * frac))) + 1e-6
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
        if it % 50 == 0:
            say(f"it {it} t {time.time()-t0:.0f}s loss {float(loss):.4f} " + " ".join(f"{k} {float(v):.4f}" for k, v in L.items()) + f" seg {float(l_seg):.4f}")
        if it % a.eval_every == 0:
            v = evaluate(net, val); net.train()
            hist.append({"it": it, "t": time.time() - t0, **v}); say(f"VAL it {it} {json.dumps(v)}")
            score = (v["ap50_mean"] or 0) + 0.5 * v["miou"]
            if score > best:
                best = score; torch.save({k: t.cpu() for k, t in net.state_dict().items()}, a.out / "unet_rcnn_v2.pt"); say(f"saved best {best:.4f}")
    v = evaluate(net, val); hist.append({"it": it, "t": time.time() - t0, **v}); say(f"VAL final {json.dumps(v)}")
    score = (v["ap50_mean"] or 0) + 0.5 * v["miou"]
    if score > best:
        best = score; torch.save({k: t.cpu() for k, t in net.state_dict().items()}, a.out / "unet_rcnn_v2.pt")
    net.load_state_dict(torch.load(a.out / "unet_rcnn_v2.pt", map_location=a.device, weights_only=True))
    h = evaluate(net, hold)
    sha = hashlib.sha256((a.out / "unet_rcnn_v2.pt").read_bytes()).hexdigest()
    manifest = {"model": "unet_rcnn_v2", "arch": RCNN_ARCH, "shapes": SHAPES, "iterations": it, "minutes": (time.time() - t0) / 60,
                "init": a.init.name, "init_full": a.init_full, "win_frac": a.win_frac,
                "whitelist_sha256": hashlib.sha256(a.whitelist.read_bytes()).hexdigest() if a.whitelist else None, "init_sha256": hashlib.sha256(a.init.read_bytes()).hexdigest(),
                "train_records": TRAIN_RECORDS, "holdout_records": HOLDOUT, "val_best_score": best, "holdout_vs_pseudo": h, "history": hist,
                "stationary_class": not a.no_stationary_class, "labels": "pseudo boxes: connected components of spatial_z hysteresis pseudolabels; stationary filter → class 3",
                "artifacts_sha256": {"unet_rcnn_v2.pt": sha}}
    (a.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    say(f"DONE it {it} best {best:.4f} holdout {json.dumps(h)} sha {sha[:12]}")


if __name__ == "__main__":
    main()
