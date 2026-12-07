# ruff: noqa: E401, E702
"""Gate: кандидат заменяет текущую версию, только если не хуже на отложенных данных.

python -m ml_common.unet_rcnn.finetune.gate --set SET --current CUR.pt --candidate CAND.pt --out metrics.json [--allow-no-marks]
Отложено (никогда не идёт в обучение): запись 4 целиком + отметки операторов со split=holdout.
Метрики (метки — только из данных, features.pseudo_labels; области holdout-отметок исключены):
  holdout_recall      — доля аномальных ячеек записи 4, найденных с правильным классом (argmax);
  holdout_ap          — средний по классам (нагрев/охлаждение) average precision по вероятности класса;
  precision_rec1/6    — точность аномальных ячеек на test-полосе записей 1 и 6
                        ([cut2+GAP, end), последние 10 % после GAP). Val-полоса выбирает чекпоинт и сюда не входит;
  marks_missed_recall — доля holdout-отметок «пропущено»/«реальная», где модель выделила ≥ 20 % ячеек нужного знака;
  marks_false_rate    — доля holdout-отметок «ложная зона», где модель всё ещё выделяет ≥ 20 % ячеек.
Проверка: pass / fail / n/a. Метрика None — n/a, не pass.
ACCEPTED — все применимые проверки pass и есть хотя бы одна проверка по отметкам аналитиков.
Без таких отметок: `REJECTED: no analyst marks applicable` (exit 10), если не передан --allow-no-marks.
С флагом и без отметок, при прочих pass: строка `ACCEPTED (marks n/a)`, в json marks_checks="n/a".
Exit 0 — принят, 10 — отклонён.
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import torch

from ml_common.unet_rcnn.features import make_inputs
from ml_common.unet_rcnn.finetune.labels import mark_box, missed_polarity, record_labels
from ml_common.unet_rcnn.finetune.rules import THRESHOLDS, band_bounds, decide, reject_same_sha, row_split_spec, stdout_lines
from ml_common.unet_rcnn.model import ARCH, UNet
from ml_common.unet_rcnn.train import predict_prob

MARK_HIT_FRAC = 0.2
PRECISION_RECORDS = {"precision_rec1": "1.csv", "precision_rec6": "6.csv"}


def average_precision(score: np.ndarray, y: np.ndarray) -> float:
    n = int(y.sum())
    if n == 0:
        return float("nan")
    o = np.argsort(-score, kind="stable"); yy = y[o]
    tp = np.cumsum(yy); prec = tp / np.arange(1, len(yy) + 1)
    return float((prec * yy).sum() / n)


def seg_metrics(prob, L, W):
    pred = prob.argmax(0); ok = W > 0
    tp = fp = pos = 0; aps = []
    for c in (1, 2):
        pc, lc = (pred == c) & ok, (L == c) & ok
        tp += int((pc & lc).sum()); fp += int((pc & ~lc).sum()); pos += int(lc.sum())
        ap = average_precision(prob[c][ok], lc[ok])
        if not np.isnan(ap):
            aps.append(ap)
    return {"recall": tp / max(pos, 1), "precision": tp / max(tp + fp, 1), "ap": float(np.mean(aps)) if aps else float("nan"),
            "positives": pos, "predicted": tp + fp}


def mark_metrics(prob, d, marks):
    pred = prob.argmax(0); av = np.asarray(d["av"], bool)
    dev = np.where(av, d["clean"] - d["bg"], 0.0)
    out = {"missed_n": 0, "missed_hit": 0, "false_n": 0, "false_hit": 0}
    for m in marks:
        box = mark_box(m, np.asarray(d["x"]), np.asarray(d["t"]))
        if box is None:
            continue
        ok = av[box]
        if not ok.any():
            continue
        if m["kind"] in ("missed", "real"):
            c = missed_polarity(m, dev[box][ok]); out["missed_n"] += 1
            out["missed_hit"] += int(((pred[box] == c) & ok).sum() / ok.sum() >= MARK_HIT_FRAC)
        else:
            out["false_n"] += 1
            out["false_hit"] += int(((pred[box] > 0) & ok).sum() / ok.sum() >= MARK_HIT_FRAC)
    return out


def load_net(p: Path, device: str):
    net = UNet(ARCH["base"], ARCH["depth"]).to(device)
    net.load_state_dict(torch.load(p, map_location=device)); net.eval()
    return net


def evaluate_model(net, set_dir: Path, man: dict, marks: list) -> dict:
    res = {}; mk = {"missed_n": 0, "missed_hit": 0, "false_n": 0, "false_hit": 0}
    agg = {"tp": 0.0, "pos": 0}
    aps = []; bands = {}
    for r in man["records"]:
        rm = [m for m in marks if m["source_sha256"] == r["sha256"] and m["split"] == "holdout"]
        prec_key = next((k for k, n in PRECISION_RECORDS.items() if r["name"] == n), None)
        if r["role"] != "holdout" and not rm and not prec_key:
            continue
        with np.load(set_dir / r["npz"]) as d:
            d = dict(d)
        X = make_inputs(d["clean"], d["z"], d["bg"], d["av"])
        L, W, _ = record_labels(d, rm, holdout_zero=True)
        if r["role"] == "holdout":
            prob = predict_prob(net, X); s = seg_metrics(prob, L, W)
            res[f"holdout_{r['name']}"] = s; agg["tp"] += s["recall"] * s["positives"]; agg["pos"] += s["positives"]; aps.append(s["ap"])
        else:
            b = band_bounds(L.shape[0]); bands[r["name"]] = b
            prob = predict_prob(net, X)
            if prec_key:
                lo, hi = b["test"]
                # пустая test-полоса — метрики нет (n/a), а не нулевая точность
                if hi > lo:
                    s = seg_metrics(prob[:, lo:hi], L[lo:hi], W[lo:hi])
                    res[prec_key] = s["precision"]; res[f"tail_{r['name']}"] = s
        for k, v in mark_metrics(prob, d, rm).items():
            mk[k] += v
    res["holdout_recall"] = agg["tp"] / max(agg["pos"], 1)
    res["holdout_ap"] = float(np.nanmean(aps)) if aps else float("nan")
    res["marks"] = mk
    res["marks_missed_recall"] = mk["missed_hit"] / mk["missed_n"] if mk["missed_n"] else None
    res["marks_false_rate"] = mk["false_hit"] / mk["false_n"] if mk["false_n"] else None
    res["bands"] = bands
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", type=Path, required=True)
    ap.add_argument("--current", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--allow-no-marks", action="store_true",
                    help="принять кандидата без применимых отметок аналитиков, если остальные проверки pass")
    a = ap.parse_args(argv)
    man = json.loads((a.set / "set_manifest.json").read_text())
    marks = [m for m in json.loads((a.set / "marks.json").read_text()) if (m.get("model") or "unet_rcnn") == man.get("model", "unet_rcnn")]
    sha = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in (("current", a.current), ("candidate", a.candidate))}
    with torch.no_grad():
        cur = evaluate_model(load_net(a.current, a.device), a.set, man, marks)
        cand = evaluate_model(load_net(a.candidate, a.device), a.set, man, marks)
    bands = cur.pop("bands", {})
    cand.pop("bands", None)
    report = decide(cur, cand, allow_no_marks=a.allow_no_marks)
    if sha["current"] == sha["candidate"]:
        report = reject_same_sha(report)
    out = {"accepted": report["accepted"], "verdict": report["verdict"], "verdict_line": report["line"],
           "marks_checks": report["marks_checks"], "not_applied": report["not_applied"],
           "allow_no_marks": a.allow_no_marks,
           "sha256": sha, "thresholds": THRESHOLDS, "mark_hit_frac": MARK_HIT_FRAC, "checks": report["checks"],
           "row_split": {**row_split_spec(), "records": bands},
           "current": cur, "candidate": cand, "whitelist_sha256": man["whitelist_sha256"],
           "holdout": {"records": [r["name"] for r in man["records"] if r["role"] == "holdout"], "marks": sum(m["split"] == "holdout" for m in marks)}}
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print("\n".join(stdout_lines(report)))
    return 0 if report["accepted"] else 10


if __name__ == "__main__":
    sys.exit(main())
