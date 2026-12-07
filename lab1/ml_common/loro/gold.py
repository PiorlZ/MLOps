# ruff: noqa: E701, E702
"""Источники эталона на записи. Ни один из них не является независимой ручной разметкой.

- spatial_z  — псевдорамки из самих данных (гистерезис Spatial Z, `train_rcnn.pseudo_boxes`), без
  стационарных полос. Это то же правило, по которому учились все unet_rcnn: метрика = СОГЛАСИЕ
  С ПРАВИЛОМ Spatial Z, не точность относительно реальности.
- fiber_nn_ref — зоны fiber_nn после фильтра стационарности (справочно, согласие двух моделей;
  так считалось recall 0,26 ± 0,18 у LORO-CV v2).
- analyst   — отметки аналитиков МГТС (marks.py), только eval.
- synth     — маски событий синтетики dts_synth (только отдельный блок, вне критериев).
"""
from __future__ import annotations

import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np

from ml_common.loro.matching import event, from_zone

REPO = Path(__file__).resolve().parents[2]
STATIONARY_PY = REPO / "services" / "web-api" / "workbench" / "stationary.py"


@lru_cache(maxsize=1)
def stationary():
    spec = importlib.util.spec_from_file_location("dts_stationary", STATIONARY_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def split_transient(zones: list[dict], clean, valid, x, t) -> tuple[list[dict], list[dict]]:
    kept, hid = stationary().split_stationary(zones, np.asarray(clean), np.asarray(valid, bool), x, t)
    return kept, hid


def box_to_event(box, x, t, polarity: str) -> dict:
    """box = [r0, c0, r1, c1) в ячейках → событие в м и с."""
    r0, c0, r1, c1 = (int(v) for v in box)
    return event(x[c0], x[max(c1 - 1, c0)], t[r0], t[max(r1 - 1, r0)], polarity=polarity)


def spatial_z_gold(d) -> list[dict]:
    from ml_common.unet_rcnn.train_rcnn import pseudo_boxes

    items = pseudo_boxes(d["clean"], d["z"], d["bg"], d["av"], d["x"], d["t"], stationary().split_stationary)
    return [box_to_event(i["box"], d["x"], d["t"], i["pol"]) for i in items if i["cls"] in (1, 2)]


def zones_gold(zones: list[dict], d) -> list[dict]:
    kept, _ = split_transient(zones, d["clean"], d["valid"], d["x"], d["t"])
    return [e for z in kept if (e := from_zone(z)) is not None]


HOT = (1, 2, 3, 4)
COLD = (5, 6)


def synth_gold(ev: np.ndarray, x, t, *, min_cells: int = 8) -> list[dict]:
    from scipy import ndimage as ndi

    out = []
    for pol, codes in (("hot", HOT), ("cold", COLD)):
        lab, _ = ndi.label(np.isin(ev, codes), structure=np.ones((3, 3)))
        for k, sl in enumerate(ndi.find_objects(lab), start=1):
            if sl is None or int((lab[sl] == k).sum()) < min_cells:
                continue
            out.append(box_to_event([sl[0].start, sl[1].start, sl[0].stop, sl[1].stop], x, t, pol))
    return out
