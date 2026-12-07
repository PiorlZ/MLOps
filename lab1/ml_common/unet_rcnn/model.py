"""Маленький U-Net (4 уровня, GroupNorm) с двумя головами: сегментация 3 класса и восстановление."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

IN_CHANNELS = 4  # dev (T-фон после медианы), spatial z, локальный контраст T, маска доступности
N_CLASSES = 3  # 0 фон, 1 нагрев, 2 охлаждение
ARCH = {"name": "unet_rcnn", "base": 24, "depth": 4, "in": IN_CHANNELS, "classes": N_CLASSES}


def _block(cin: int, cout: int) -> nn.Sequential:
    g = max(1, cout // 8)
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.GroupNorm(g, cout), nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.GroupNorm(g, cout), nn.SiLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, base: int = 24, depth: int = 4, cin: int = IN_CHANNELS, classes: int = N_CLASSES):
        super().__init__()
        chans = [base * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList()
        prev = cin
        for c in chans:
            self.down.append(_block(prev, c))
            prev = c
        self.mid = _block(chans[-1], chans[-1] * 2)
        prev = chans[-1] * 2
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for c in reversed(chans):
            self.up.append(nn.ConvTranspose2d(prev, c, 2, stride=2))
            self.dec.append(_block(c * 2, c))
            prev = c
        self.seg = nn.Conv2d(base, classes, 1)
        self.rec = nn.Conv2d(base, 1, 1)
        self.multiple = 2 ** depth

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        skips = []
        for blk in self.down:
            x = blk(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.mid(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = dec(torch.cat([up(x), skip], 1))
        return self.seg(x), self.rec(x)
