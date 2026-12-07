# ruff: noqa: E701, E702
"""События как боксы x×t, матчинг 1:1, метрики уровня событий и bootstrap-интервалы.

Событие — dict: x0, x1 (м), t0, t1 (с, абсолютная ось записи), polarity (hot|cold), score (необяз.).
Матчинг жадный по убыванию IoU (детерминированно, ничьи — по индексам), каждое событие
участвует не больше одного раза. Режимы: `iou` (IoU боксов ≥ iou_thr) или `tolerance`
(боксы пересекаются после расширения эталона на ±tol_x_m и ±tol_t_s).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def event(x0, x1, t0, t1, polarity="hot", **extra) -> dict:
    x0, x1 = sorted((float(x0), float(x1)))
    t0, t1 = sorted((float(t0), float(t1)))
    pol = str(polarity or "hot").lower()
    if pol not in ("hot", "cold"):
        raise ValueError(f"polarity {polarity!r}")
    return {"x0": x0, "x1": x1, "t0": t0, "t1": t1, "polarity": pol, **extra}


def from_zone(zone: dict) -> dict | None:
    """Зона сервиса/eval_real (start_m/end_m/t_start_s/t_end_s) → событие; None если не конечна."""
    try:
        vals = [float(zone.get(k, zone.get(alt))) for k, alt in
                (("start_m", "x0"), ("end_m", "x1"), ("t_start_s", "t0"), ("t_end_s", "t1"))]
    except (TypeError, ValueError):
        return None
    if not all(np.isfinite(vals)):
        return None
    return event(*vals, polarity=zone.get("polarity") or "hot", score=float(zone.get("score") or 0.0))


@dataclass(frozen=True)
class MatchConfig:
    mode: str = "iou"          # iou | tolerance
    iou_thr: float = 0.1
    tol_x_m: float = 2.0
    tol_t_s: float = 600.0
    polarity_aware: bool = True
    min_dx_m: float = 0.25     # минимальная ширина бокса (шаг сетки), чтобы IoU тонких событий не был 0
    min_dt_s: float = 120.0


def _padded(e: dict, cfg: MatchConfig) -> tuple[float, float, float, float]:
    """Бокс, расширенный симметрично до минимальной ширины/длительности (шаг сетки)."""
    x0, x1, t0, t1 = e["x0"], e["x1"], e["t0"], e["t1"]
    if x1 - x0 < cfg.min_dx_m:
        c = (x0 + x1) / 2; x0, x1 = c - cfg.min_dx_m / 2, c + cfg.min_dx_m / 2
    if t1 - t0 < cfg.min_dt_s:
        c = (t0 + t1) / 2; t0, t1 = c - cfg.min_dt_s / 2, c + cfg.min_dt_s / 2
    return x0, x1, t0, t1


def iou(a: dict, b: dict, cfg: MatchConfig = MatchConfig()) -> float:
    ax0, ax1, at0, at1 = _padded(a, cfg); bx0, bx1, bt0, bt1 = _padded(b, cfg)
    w = max(0.0, min(ax1, bx1) - max(ax0, bx0)); h = max(0.0, min(at1, bt1) - max(at0, bt0))
    inter = w * h
    union = (ax1 - ax0) * (at1 - at0) + (bx1 - bx0) * (bt1 - bt0) - inter
    return float(inter / union) if union > 0 else 0.0


def _dilate(e: dict, cfg: MatchConfig) -> dict:
    return {**e, "x0": e["x0"] - cfg.tol_x_m, "x1": e["x1"] + cfg.tol_x_m,
            "t0": e["t0"] - cfg.tol_t_s, "t1": e["t1"] + cfg.tol_t_s}


def overlaps(a: dict, b: dict) -> bool:
    return min(a["x1"], b["x1"]) >= max(a["x0"], b["x0"]) and min(a["t1"], b["t1"]) >= max(a["t0"], b["t0"])


def pair_score(pred: dict, gold: dict, cfg: MatchConfig) -> float:
    """> 0 — пара допустима; значение — приоритет жадного матчинга."""
    if cfg.polarity_aware and pred["polarity"] != gold["polarity"]:
        return 0.0
    if cfg.mode == "iou":
        v = iou(pred, gold, cfg)
        return v if v >= cfg.iou_thr else 0.0
    if cfg.mode == "tolerance":
        g = _dilate(gold, cfg)
        return max(iou(pred, g, cfg), 1e-9) if overlaps(pred, g) else 0.0
    raise ValueError(f"mode {cfg.mode!r}")


@dataclass
class Match:
    pairs: list[tuple[int, int, float]] = field(default_factory=list)  # (pred_i, gold_j, score)
    pred_hit: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    gold_hit: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))


def match(preds: list[dict], golds: list[dict], cfg: MatchConfig = MatchConfig()) -> Match:
    cand = []
    for i, p in enumerate(preds):
        for j, g in enumerate(golds):
            s = pair_score(p, g, cfg)
            if s > 0:
                cand.append((-s, i, j))
    cand.sort()
    used_p, used_g, pairs = set(), set(), []
    for neg, i, j in cand:
        if i in used_p or j in used_g:
            continue
        used_p.add(i); used_g.add(j); pairs.append((i, j, -neg))
    ph = np.zeros(len(preds), bool); gh = np.zeros(len(golds), bool)
    for i, j, _ in pairs:
        ph[i] = True; gh[j] = True
    return Match(pairs=pairs, pred_hit=ph, gold_hit=gh)


def _ratio(a: float, b: float):
    return None if b <= 0 else float(a / b)


def prf(tp: int, n_pred: int, n_gold: int) -> dict:
    p = _ratio(tp, n_pred); r = _ratio(tp, n_gold)
    f1 = None if p is None or r is None else (0.0 if p + r == 0 else 2 * p * r / (p + r))
    return {"precision": p, "recall": r, "f1": f1}


def event_metrics(preds: list[dict], golds: list[dict], *, hours: float, km: float,
                  cfg: MatchConfig = MatchConfig()) -> dict:
    """TP/FP/FN, P/R/F1, FAR (ложные на час·км), задержка обнаружения (t0 предсказания − t0 эталона)."""
    m = match(preds, golds, cfg)
    tp = int(m.gold_hit.sum()); fp = int((~m.pred_hit).sum()); fn = int((~m.gold_hit).sum())
    delays = [preds[i]["t0"] - golds[j]["t0"] for i, j, _ in m.pairs]
    exposure = max(hours, 0.0) * max(km, 0.0)
    out = {"n_pred": len(preds), "n_gold": len(golds), "tp": tp, "fp": fp, "fn": fn,
           **prf(tp, len(preds), len(golds)),
           "far_per_h_km": None if exposure <= 0 else fp / exposure,
           "delay_s_median": float(np.median(delays)) if delays else None,
           "delay_s_mean": float(np.mean(delays)) if delays else None,
           "exposure_h_km": exposure}
    out["_pred_hit"] = m.pred_hit.tolist(); out["_gold_hit"] = m.gold_hit.tolist()
    return out


def bootstrap_ci(pred_hit, gold_hit, *, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Перцентильный bootstrap по событиям: эталонные события → recall, предсказанные → precision,
    F1 — из независимых пересэмплов обеих выборок. Пусто → None."""
    ph = np.asarray(pred_hit, float); gh = np.asarray(gold_hit, float)
    rng = np.random.default_rng(seed)
    out = {}
    rs = ps = None
    if gh.size:
        rs = gh[rng.integers(0, gh.size, (n_boot, gh.size))].mean(1)
    if ph.size:
        ps = ph[rng.integers(0, ph.size, (n_boot, ph.size))].mean(1)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    out["recall_ci"] = None if rs is None else [float(v) for v in np.percentile(rs, q)]
    out["precision_ci"] = None if ps is None else [float(v) for v in np.percentile(ps, q)]
    if rs is not None and ps is not None:
        with np.errstate(invalid="ignore", divide="ignore"):
            f = np.where(rs + ps > 0, 2 * rs * ps / (rs + ps), 0.0)
        out["f1_ci"] = [float(v) for v in np.percentile(f, q)]
    else:
        out["f1_ci"] = None
    out["n_boot"] = n_boot; out["seed"] = seed
    return out


def hits_any(preds: list[dict], regions: list[dict]) -> int:
    """Сколько предсказаний пересекает хотя бы одну область (для отметок «ложная зона»)."""
    return sum(any(overlaps(p, r) for r in regions) for p in preds)
