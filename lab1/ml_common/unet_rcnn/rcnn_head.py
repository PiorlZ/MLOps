"""Faster R-CNN-голова поверх энкодера U-Net (unet_rcnn_v2), чистый torch.

FPN строится из признаков энкодера (страйды 2, 4, 8, 16). RPN предлагает
регионы по якорям, вытянутым по времени и по расстоянию: полосы на тепловой
карте узкие и длинные. RoIAlign — билинейная выборка (grid_sample) в центрах
под-ячеек 2x2 на бин 7x7. Голова: два FC, классы 0 фон, 1 нагрев,
2 охлаждение, 3 стационарная полоса, регрессия бокса по классу. Маска зоны
берётся из декодера U-Net внутри бокса (головы маски отдельно нет).
torchvision не нужен: в ml-runner его нет.

Боксы — (x1, y1, x2, y2) в ячейках: x — столбец (метры), y — строка (время).
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from ml_common.unet_rcnn.model import ARCH, UNet

N_DET_CLASSES = 4  # 0 фон, 1 нагрев, 2 охлаждение, 3 стационарная
CLASS_NAMES = ("background", "hot", "cold", "stationary")
STRIDES = (2, 4, 8, 16)
ANCHOR_SIZES = (8, 16, 32, 64)  # sqrt(площади) на уровне
ANCHOR_RATIOS = (0.25, 1.0, 4.0, 16.0)  # высота / ширина: длинные по времени полосы
FPN_CH = 64
POOL = 7
GEO = 4  # h/H, w/W, касается верха, касается низа
BBOX_CLIP = math.log(1000.0 / 16)
RCNN_ARCH = {"name": "unet_rcnn_v2", "unet": ARCH, "fpn": FPN_CH, "strides": STRIDES,
             "anchor_sizes": ANCHOR_SIZES, "anchor_ratios": ANCHOR_RATIOS, "pool": POOL, "classes": N_DET_CLASSES}


# ---------- боксы ----------

def box_area(b: torch.Tensor) -> torch.Tensor:
    return (b[:, 2] - b[:, 0]).clamp_min(0) * (b[:, 3] - b[:, 1]).clamp_min(0)


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.numel() == 0 or b.numel() == 0:
        return a.new_zeros((a.shape[0], b.shape[0]))
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    return inter / (box_area(a)[:, None] + box_area(b)[None, :] - inter).clamp_min(1e-6)


def encode(ref: torch.Tensor, gt: torch.Tensor, w=(1.0, 1.0, 1.0, 1.0)) -> torch.Tensor:
    rw, rh = ref[:, 2] - ref[:, 0], ref[:, 3] - ref[:, 1]
    rx, ry = ref[:, 0] + 0.5 * rw, ref[:, 1] + 0.5 * rh
    gw, gh = gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1]
    gx, gy = gt[:, 0] + 0.5 * gw, gt[:, 1] + 0.5 * gh
    return torch.stack([w[0] * (gx - rx) / rw, w[1] * (gy - ry) / rh,
                        w[2] * torch.log(gw / rw), w[3] * torch.log(gh / rh)], 1)


def decode(ref: torch.Tensor, d: torch.Tensor, w=(1.0, 1.0, 1.0, 1.0)) -> torch.Tensor:
    rw, rh = ref[:, 2] - ref[:, 0], ref[:, 3] - ref[:, 1]
    rx, ry = ref[:, 0] + 0.5 * rw, ref[:, 1] + 0.5 * rh
    dx, dy = d[:, 0] / w[0], d[:, 1] / w[1]
    dw, dh = (d[:, 2] / w[2]).clamp(max=BBOX_CLIP), (d[:, 3] / w[3]).clamp(max=BBOX_CLIP)
    cx, cy = dx * rw + rx, dy * rh + ry
    pw, ph = torch.exp(dw) * rw, torch.exp(dh) * rh
    return torch.stack([cx - 0.5 * pw, cy - 0.5 * ph, cx + 0.5 * pw, cy + 0.5 * ph], 1)


def clip_boxes(b: torch.Tensor, h: int, w: int) -> torch.Tensor:
    return torch.stack([b[:, 0].clamp(0, w), b[:, 1].clamp(0, h), b[:, 2].clamp(0, w), b[:, 3].clamp(0, h)], 1)


try:  # на GPU-обучении быстрее; в ml-runner torchvision нет, там чистый torch
    from torchvision.ops import nms as _tv_nms
except Exception:  # noqa: BLE001
    _tv_nms = None


def nms(boxes: torch.Tensor, scores: torch.Tensor, thr: float) -> torch.Tensor:
    """Жадный NMS по матрице IoU (до нескольких тысяч боксов)."""
    if _tv_nms is not None and boxes.numel():
        return _tv_nms(boxes.float(), scores.float(), thr)
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    sup = (box_iou(boxes[order], boxes[order]) > thr).cpu().numpy()
    n = order.numel()
    removed = np.zeros(n, dtype=bool)
    keep = []
    for i in range(n):
        if removed[i]:
            continue
        keep.append(i)
        removed |= sup[i]
    return order[torch.tensor(keep, dtype=torch.long, device=boxes.device)]


def batched_nms(boxes, scores, idxs, thr):
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    off = idxs.to(boxes) * (boxes.max() + 1)
    return nms(boxes + off[:, None], scores, thr)


def roi_align(feat: torch.Tensor, rois: torch.Tensor, bidx: torch.Tensor, stride: int, out: int = POOL, s: int = 2) -> torch.Tensor:
    """RoIAlign (aligned=True): средняя из s x s билинейных выборок на бин."""
    if rois.numel() == 0:
        return feat.new_zeros((0, feat.shape[1], out, out))
    B, C, H, W = feat.shape
    n = out * s
    r = rois / stride - 0.5
    steps = (torch.arange(n, device=feat.device, dtype=feat.dtype) + 0.5) / n
    xs = r[:, 0:1] + (r[:, 2:3] - r[:, 0:1]) * steps[None]
    ys = r[:, 1:2] + (r[:, 3:4] - r[:, 1:2]) * steps[None]
    gx = (xs + 0.5) / W * 2 - 1  # align_corners=False
    gy = (ys + 0.5) / H * 2 - 1
    grid = torch.stack([gx[:, None, :].expand(-1, n, -1), gy[:, :, None].expand(-1, -1, n)], -1)  # R,n,n,2
    res = feat.new_zeros((rois.shape[0], C, n, n))
    for b in range(B):
        sel = (bidx == b).nonzero().flatten()
        if sel.numel() == 0:
            continue
        g = grid[sel].reshape(1, -1, n, 2)
        v = F.grid_sample(feat[b:b + 1], g, mode="bilinear", padding_mode="zeros", align_corners=False)
        res[sel] = v.reshape(C, sel.numel(), n, n).permute(1, 0, 2, 3)
    return F.avg_pool2d(res, s)


def smooth_l1(x, y, beta):
    d = (x - y).abs()
    return torch.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta).sum()


# ---------- сеть ----------

def unet_features(net: UNet, x: torch.Tensor):
    """Проход U-Net, как UNet.forward, но ещё и признаки энкодера (страйды 1, 2, 4, 8, 16)."""
    skips = []
    h = x
    for blk in net.down:
        h = blk(h)
        skips.append(h)
        h = F.max_pool2d(h, 2)
    h = net.mid(h)
    enc = skips[1:] + [h]
    for up, dec, skip in zip(net.up, net.dec, reversed(skips)):
        h = dec(torch.cat([up(h), skip], 1))
    return net.seg(h), net.rec(h), enc


class FPN(nn.Module):
    def __init__(self, chans, out=FPN_CH):
        super().__init__()
        self.lat = nn.ModuleList(nn.Conv2d(c, out, 1) for c in chans)
        self.smooth = nn.ModuleList(nn.Conv2d(out, out, 3, padding=1) for _ in chans)

    def forward(self, feats):
        lat = [lat_conv(f) for lat_conv, f in zip(self.lat, feats)]
        outs = [lat[-1]]
        for f in reversed(lat[:-1]):
            outs.insert(0, f + F.interpolate(outs[0], size=f.shape[-2:], mode="nearest"))
        return [s(o) for s, o in zip(self.smooth, outs)]


def make_anchors(stride: int, size: int, h: int, w: int, device) -> torch.Tensor:
    base = []
    for r in ANCHOR_RATIOS:
        ah, aw = size * math.sqrt(r), size / math.sqrt(r)
        base.append([-aw / 2, -ah / 2, aw / 2, ah / 2])
    base = torch.tensor(base, device=device, dtype=torch.float32)
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * stride
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * stride
    cy, cx = torch.meshgrid(ys, xs, indexing="ij")
    ctr = torch.stack([cx, cy, cx, cy], -1).reshape(-1, 1, 4)
    return (ctr + base[None]).reshape(-1, 4)  # (h*w*A, 4), порядок как у выхода RPN


class RPN(nn.Module):
    def __init__(self, ch=FPN_CH, na=len(ANCHOR_RATIOS)):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, 3, padding=1)
        self.obj = nn.Conv2d(ch, na, 1)
        self.delta = nn.Conv2d(ch, na * 4, 1)
        for m in (self.obj, self.delta):
            nn.init.normal_(m.weight, std=0.01); nn.init.zeros_(m.bias)

    def forward(self, feats):
        objs, deltas = [], []
        for f in feats:
            t = F.relu(self.conv(f))
            B, _, H, W = t.shape
            objs.append(self.obj(t).permute(0, 2, 3, 1).reshape(B, -1))
            deltas.append(self.delta(t).permute(0, 2, 3, 1).reshape(B, -1, 4))
        return objs, deltas


class BoxHead(nn.Module):
    def __init__(self, ch=FPN_CH, hidden=256, classes=N_DET_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(ch * POOL * POOL + GEO, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.cls = nn.Linear(hidden, classes)
        self.box = nn.Linear(hidden, classes * 4)
        nn.init.normal_(self.cls.weight, std=0.01); nn.init.normal_(self.box.weight, std=0.001)
        nn.init.zeros_(self.cls.bias); nn.init.zeros_(self.box.bias)

    def forward(self, pooled, geo):
        h = F.relu(self.fc1(torch.cat([pooled.flatten(1), geo], 1)))
        h = F.relu(self.fc2(h))
        return self.cls(h), self.box(h)


class UNetRCNN(nn.Module):
    """U-Net (сегментация, маски) + FPN + RPN + RoIAlign + бокс-голова."""

    RPN_POS, RPN_NEG, RPN_BATCH = 0.6, 0.3, 256
    ROI_POS, ROI_BATCH, ROI_FRAC = 0.5, 256, 0.25
    BOX_W = (10.0, 10.0, 5.0, 5.0)

    def __init__(self):
        super().__init__()
        self.unet = UNet(ARCH["base"], ARCH["depth"])
        b = ARCH["base"]
        self.fpn = FPN([b * 2, b * 4, b * 8, b * 16])
        self.rpn = RPN()
        self.head = BoxHead()
        self.multiple = self.unet.multiple
        self.pre_nms = (1000, 500)  # train, eval (на уровень)
        self.post_nms = (600, 400)
        self.score_thr = 0.05
        self.det_nms = 0.5
        self.max_det = 200

    def _anchors(self, feats):
        return [make_anchors(s, a, f.shape[-2], f.shape[-1], f.device) for s, a, f in zip(STRIDES, ANCHOR_SIZES, feats)]

    def _proposals(self, objs, deltas, anchors, h, w):
        k_pre = self.pre_nms[0 if self.training else 1]
        k_post = self.post_nms[0 if self.training else 1]
        out = []
        for b in range(objs[0].shape[0]):
            boxes, scores, lv = [], [], []
            for li, (o, d, a) in enumerate(zip(objs, deltas, anchors)):
                s = o[b].detach()
                k = min(k_pre, s.numel())
                top = s.topk(k).indices
                bx = clip_boxes(decode(a[top], d[b][top].detach()), h, w)
                boxes.append(bx); scores.append(s[top]); lv.append(torch.full((k,), li, device=s.device))
            boxes, scores, lv = torch.cat(boxes), torch.cat(scores), torch.cat(lv)
            ok = ((boxes[:, 2] - boxes[:, 0]) >= 1) & ((boxes[:, 3] - boxes[:, 1]) >= 1)
            boxes, scores, lv = boxes[ok], scores[ok], lv[ok]
            keep = batched_nms(boxes, scores, lv, 0.7)[:k_post]
            out.append(boxes[keep])
        return out

    def _rpn_loss(self, objs, deltas, anchors, targets):
        A = torch.cat(anchors)
        O = torch.cat(objs, 1)
        D = torch.cat(deltas, 1)
        lo, lb, n = O.new_zeros(()), O.new_zeros(()), 0
        for b, t in enumerate(targets):
            gt = t["boxes"]
            lab = torch.zeros(A.shape[0], device=A.device)
            if gt.numel():
                iou = box_iou(A, gt)
                best, idx = iou.max(1)
                lab[best < self.RPN_NEG] = 0
                lab[(best >= self.RPN_NEG) & (best < self.RPN_POS)] = -1
                lab[best >= self.RPN_POS] = 1
                gbest = iou.max(0).values
                hit = ((iou == gbest[None]) & (gbest[None] > 0.1)).any(1)
                lab[hit] = 1
            else:
                idx = torch.zeros(A.shape[0], dtype=torch.long, device=A.device)
            pos = (lab == 1).nonzero().flatten()
            neg = (lab == 0).nonzero().flatten()
            npos = min(pos.numel(), self.RPN_BATCH // 2)
            pos = pos[torch.randperm(pos.numel(), device=A.device)[:npos]]
            neg = neg[torch.randperm(neg.numel(), device=A.device)[:self.RPN_BATCH - npos]]
            sel = torch.cat([pos, neg])
            lo = lo + F.binary_cross_entropy_with_logits(O[b][sel], (lab[sel] == 1).float(), reduction="sum")
            if npos:
                tgt = encode(A[pos], gt[idx[pos]])
                lb = lb + smooth_l1(D[b][pos], tgt, 1 / 9)
            n += sel.numel()
        n = max(n, 1)
        return lo / n, lb / n

    def _levels(self, boxes):
        s = torch.sqrt(box_area(boxes).clamp_min(1))
        return torch.clamp(torch.floor(torch.log2(s / 16.0 + 1e-6)) + 1, 0, len(STRIDES) - 1).long()

    def _pool(self, feats, rois, bidx, h, w):
        lv = self._levels(rois)
        pooled = feats[0].new_zeros((rois.shape[0], FPN_CH, POOL, POOL))
        for li, (f, s) in enumerate(zip(feats, STRIDES)):
            sel = (lv == li).nonzero().flatten()
            if sel.numel():
                pooled[sel] = roi_align(f, rois[sel], bidx[sel], s)
        geo = torch.stack([(rois[:, 3] - rois[:, 1]) / h, (rois[:, 2] - rois[:, 0]) / w,
                           (rois[:, 1] <= 2).float(), (rois[:, 3] >= h - 2).float()], 1)
        return pooled, geo

    def forward(self, x, targets=None):
        B, _, H, W = x.shape
        seg, rec, enc = unet_features(self.unet, x)
        feats = self.fpn(enc)
        objs, deltas = self.rpn(feats)
        anchors = self._anchors(feats)
        props = self._proposals(objs, deltas, anchors, H, W)
        if self.training:
            l_obj, l_rpn = self._rpn_loss(objs, deltas, anchors, targets)
            rois, bidx, labels, tg = [], [], [], []
            for b, (p, t) in enumerate(zip(props, targets)):
                gt, gl = t["boxes"], t["labels"]
                p = torch.cat([p, gt]) if gt.numel() else p
                if gt.numel():
                    iou = box_iou(p, gt)
                    best, idx = iou.max(1)
                    lab = gl[idx].clone()
                    lab[best < self.ROI_POS] = 0
                    g = gt[idx]
                else:
                    lab = torch.zeros(p.shape[0], dtype=torch.long, device=x.device)
                    g = p
                pos = (lab > 0).nonzero().flatten()
                neg = (lab == 0).nonzero().flatten()
                npos = min(pos.numel(), int(self.ROI_BATCH * self.ROI_FRAC))
                pos = pos[torch.randperm(pos.numel(), device=x.device)[:npos]]
                neg = neg[torch.randperm(neg.numel(), device=x.device)[:self.ROI_BATCH - npos]]
                sel = torch.cat([pos, neg])
                rois.append(p[sel]); labels.append(lab[sel]); tg.append(g[sel])
                bidx.append(torch.full((sel.numel(),), b, device=x.device, dtype=torch.long))
            rois, bidx, labels, tg = torch.cat(rois), torch.cat(bidx), torch.cat(labels), torch.cat(tg)
            pooled, geo = self._pool(feats, rois, bidx, H, W)
            cls, box = self.head(pooled, geo)
            l_cls = F.cross_entropy(cls, labels)
            pos = (labels > 0).nonzero().flatten()
            if pos.numel():
                bp = box.reshape(-1, N_DET_CLASSES, 4)[pos, labels[pos]]
                l_box = smooth_l1(bp, encode(rois[pos], tg[pos], self.BOX_W), 1.0) / labels.numel()
            else:
                l_box = box.sum() * 0
            return seg, rec, {"rpn_obj": l_obj, "rpn_box": l_rpn, "cls": l_cls, "box": l_box}
        dets = []
        for b, p in enumerate(props):
            bidx = torch.full((p.shape[0],), b, device=x.device, dtype=torch.long)
            pooled, geo = self._pool(feats, p, bidx, H, W)
            cls, box = self.head(pooled, geo)
            prob = cls.softmax(1)
            box = box.reshape(-1, N_DET_CLASSES, 4)
            bxs, scs, lbs = [], [], []
            for c in range(1, N_DET_CLASSES):
                bb = clip_boxes(decode(p, box[:, c], self.BOX_W), H, W)
                sc = prob[:, c]
                ok = (sc > self.score_thr) & ((bb[:, 2] - bb[:, 0]) >= 1) & ((bb[:, 3] - bb[:, 1]) >= 1)
                bxs.append(bb[ok]); scs.append(sc[ok]); lbs.append(torch.full((int(ok.sum()),), c, device=x.device))
            bxs, scs, lbs = torch.cat(bxs), torch.cat(scs), torch.cat(lbs)
            keep = batched_nms(bxs, scs, lbs, self.det_nms)[: self.max_det]
            dets.append({"boxes": bxs[keep], "scores": scs[keep], "labels": lbs[keep]})
        return seg, rec, dets
