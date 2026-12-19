"""Small U-Net denoiser for Level 2 pixel DDPM/DDIM on 28x28 single-channel images.

Employs time embeddings (sinusoidal) injected as scale/bias per residual block —
the standard way to condition the denoiser on the current noise level t.
Deliberately compact so it trains in ~minutes on a laptop.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_embedding(t, dim: int):
    half = dim // 2
    freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, device=t.device) / half)
    args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.shortcut = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.temb = nn.Linear(tdim, cout * 2)
        self.bn1 = nn.BatchNorm2d(cout)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x, temb):
        h = F.relu(self.bn1(self.c1(x)))
        # time conditioning: scale + shift channels
        gamma, beta = self.temb(F.relu(temb)).chunk(2, dim=1)
        h = h * gamma[..., None, None] + beta[..., None, None]
        h = F.relu(self.bn2(self.c2(h)))
        return h + self.shortcut(x)


class UNet(nn.Module):
    def __init__(self, channels=(16, 32, 64), tdim: int = 64):
        super().__init__()
        self.tdim = tdim
        self.time_mlp = nn.Sequential(nn.Linear(tdim, tdim), nn.ReLU(), nn.Linear(tdim, tdim))
        self.inc = nn.Conv2d(1, channels[0], 3, padding=1)
        self.down1 = ResBlock(channels[0], channels[1], tdim)
        self.down2 = ResBlock(channels[1], channels[2], tdim)
        self.bridge = ResBlock(channels[2], channels[2], tdim)
        self.up1 = ResBlock(channels[2] + channels[2], channels[1], tdim)
        self.up2 = ResBlock(channels[1] + channels[1], channels[0], tdim)
        self.outc = nn.Conv2d(channels[0], 1, 3, padding=1)

    def forward(self, x, t):
        temb = sinusoidal_embedding(t, self.tdim)
        temb = self.time_mlp(temb)
        x0 = self.inc(x)
        s1 = self.down1(x0, temb)
        d1 = F.max_pool2d(s1, 2)          # 28->14
        s2 = self.down2(d1, temb)
        d2 = F.max_pool2d(s2, 2)          # 14->7
        b = self.bridge(d2, temb)
        u1 = F.interpolate(b, scale_factor=2, mode="nearest")  # 7->14
        u1 = self.up1(torch.cat([u1, s2], dim=1), temb)
        u2 = F.interpolate(u1, scale_factor=2, mode="nearest")  # 14->28
        u2 = self.up2(torch.cat([u2, s1], dim=1), temb)
        return self.outc(u2)


def train_unet(x: torch.Tensor, scheduler, epochs: int = 40, batch: int = 128, lr: float = 2e-4):
    """Train pixel DDPM denoiser; return (unet, history). x in [-1,1], [N,1,28,28]."""
    from .diffusion import ddpm_loss  # local import to avoid cycles
    torch.manual_seed(13)
    model = UNet().to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            loss, _ = ddpm_loss(model, xb, scheduler)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        hist.append(tot / len(x))
    model.eval()
    return model, hist
