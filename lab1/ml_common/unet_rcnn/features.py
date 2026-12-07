"""Входные каналы и псевдометки из медианной очистки и Spatial Z (без ручной разметки)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

DEV_SCALE_C = 2.0
Z_CLIP = 8.0
# Псевдометки: зерно |z|>=5, рост |z|>=2.5, контраст >=0.3 °C, минимум 24 ячейки.
SEED_Z, GROW_Z, MIN_DEV_C, MIN_CELLS = 5.0, 2.5, 0.3, 24
IGNORE_LO_Z = 2.0


def make_inputs(clean: np.ndarray, z: np.ndarray, bg: np.ndarray, av: np.ndarray) -> np.ndarray:
    """[4,H,W] float32: dev, z, локальный контраст T (медиана по окну), маска."""
    av = np.asarray(av, bool) & np.isfinite(clean) & np.isfinite(z) & np.isfinite(bg)
    dev = np.where(av, clean - bg, 0.0)
    zc = np.where(av, z, 0.0)
    c = np.where(np.isfinite(clean), clean, np.nanmedian(clean) if np.isfinite(clean).any() else 0.0)
    loc = c - ndi.median_filter(c, size=(1, 63), mode="nearest")
    out = np.stack([
        np.clip(dev / DEV_SCALE_C, -4, 4),
        np.clip(zc, -Z_CLIP, Z_CLIP) / 4.0,
        np.clip(np.where(av, loc, 0.0) / DEV_SCALE_C, -4, 4),
        av.astype(np.float32),
    ]).astype(np.float32)
    return out


def _hyst(strong: np.ndarray, weak: np.ndarray) -> np.ndarray:
    lab, n = ndi.label(weak, structure=np.ones((3, 3)))
    if n == 0:
        return np.zeros_like(weak)
    keep = np.zeros(n + 1, bool)
    keep[np.unique(lab[strong & weak])] = True
    keep[0] = False
    return keep[lab]


def _clean_mask(m: np.ndarray) -> np.ndarray:
    m = ndi.binary_closing(m, structure=np.ones((3, 3)))
    m = ndi.binary_opening(m, structure=np.ones((2, 2)))
    lab, n = ndi.label(m)
    if n == 0:
        return m
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    keep = np.concatenate([[False], sizes >= MIN_CELLS])
    return keep[lab]


def pseudo_labels(clean, z, bg, av) -> tuple[np.ndarray, np.ndarray]:
    """labels [H,W] int64 (0/1/2) и weight [H,W] float32 (0 = игнор: неуверенная полоса, нет данных)."""
    av = np.asarray(av, bool) & np.isfinite(z) & np.isfinite(clean) & np.isfinite(bg)
    zz = np.where(av, z, 0.0)
    dev = np.where(av, clean - bg, 0.0)
    hot = _clean_mask(_hyst(zz >= SEED_Z, (zz >= GROW_Z) & (dev >= MIN_DEV_C)))
    cold = _clean_mask(_hyst(zz <= -SEED_Z, (zz <= -GROW_Z) & (dev <= -MIN_DEV_C)))
    cold &= ~hot
    lab = np.zeros(z.shape, np.int64)
    lab[hot] = 1
    lab[cold] = 2
    w = np.ones(z.shape, np.float32)
    unsure = (np.abs(zz) >= IGNORE_LO_Z) & (lab == 0)
    w[unsure] = 0.0
    w[~av] = 0.0
    return lab, w
