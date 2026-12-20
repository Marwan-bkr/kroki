"""Small U-Net denoiser for Level 2 pixel DDPM/DDIM on 28x28 single-channel images.

The architecture is a direct port of the ECE diffusion lab, Part II
("Digits on demand: conditioning and guidance", the *done* notebook):
a compact U-Net whose residual ``Block`` runs GroupNorm -> SiLU -> conv and
injects the noise-level embedding as an additive bias in the middle, with
stride-2 convolutions for the down path and transposed convolutions for the up
path (skip connections concatenated across the ladder).

  forward(x, t) -> predicted noise eps_theta(x_t, t)

Only the label-conditioning table of the lab's network is removed: Level 2 is
the *unconditional* pixel diffusion, and the conditional variant returns at
Level 3 (latent diffusion), exactly as in the lab sequence. Deliberately compact
so it trains in ~minutes on a laptop.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _group_norm(channels: int) -> nn.GroupNorm:
    """GroupNorm with a valid number of groups (lab: GroupNorm(8, c))."""
    groups = min(8, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def sinusoidal_embedding(t, dim: int):
    """Describe the noise level to the network with sine and cosine waves
    (the DDPM / lab `noise_level_features` positional encoding)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device) / half
    )
    angles = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class Block(nn.Module):
    """Two convolutions; the noise level is added to the features in the
    middle (the lab's residual ``Block``, additive bias injection).

    GroupNorm -> SiLU -> conv -> (+ info) -> GroupNorm -> SiLU -> conv
    followed by a residual skip (1x1 conv when the channel count changes).
    """
    def __init__(self, c_in: int, c_out: int, info_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.norm1 = _group_norm(c_in)
        self.info = nn.Linear(info_dim, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.norm2 = _group_norm(c_out)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, info):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.info(info)[:, :, None, None]      # inject the noise level
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    """Small U-Net. Inputs: noisy image, noise level. Output: guessed noise.

    The down path uses stride-2 convolutions (learned pooling), the up path
    transposed convolutions, and every decoder stage concats the matching
    encoder features through the skip connections — all as in the lab.
    """
    def __init__(self, channels=(32, 64, 128), tdim: int = 128):
        super().__init__()
        self.tdim = tdim
        c0, c1, c2 = channels
        self.time_mlp = nn.Sequential(
            nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inp = nn.Conv2d(1, c0, 3, padding=1)
        self.down1 = Block(c0, c1, tdim)                               # 28 x 28
        self.pool1 = nn.Conv2d(c1, c1, 4, stride=2, padding=1)         # 28 -> 14
        self.down2 = Block(c1, c2, tdim)                               # 14 x 14
        self.pool2 = nn.Conv2d(c2, c2, 4, stride=2, padding=1)         # 14 -> 7
        self.middle = Block(c2, c2, tdim)                              # 7 x 7
        self.up2 = nn.ConvTranspose2d(c2, c2, 4, stride=2, padding=1)  # 7 -> 14
        self.dec2 = Block(c2 + c2, c1, tdim)                           # skip connect
        self.up1 = nn.ConvTranspose2d(c1, c1, 4, stride=2, padding=1)  # 14 -> 28
        self.dec1 = Block(c1 + c1, c0, tdim)                           # skip connect
        self.out = nn.Sequential(
            _group_norm(c0), nn.SiLU(), nn.Conv2d(c0, 1, 3, padding=1))

    def forward(self, x, t):
        info = self.time_mlp(sinusoidal_embedding(t, self.tdim))
        h0 = self.inp(x)
        h1 = self.down1(h0, info)
        h2 = self.down2(self.pool1(h1), info)
        m = self.middle(self.pool2(h2), info)
        u2 = self.dec2(torch.cat([self.up2(m), h2], dim=1), info)
        u1 = self.dec1(torch.cat([self.up1(u2), h1], dim=1), info)
        return self.out(u1)


def train_unet(x: torch.Tensor, scheduler, epochs: int = 100, batch: int = 128, lr: float = 2e-4):
    """Train pixel DDPM denoiser; return (unet, history). x in [-1,1], [N,1,28,28]."""
    from .diffusion import ddpm_loss  # local import to avoid cycles
    torch.manual_seed(13)
    model = UNet().to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        perm = torch.randperm(len(x), device=x.device)
        for i in range(0, len(x), batch):
            xb = x[perm[i:i + batch]]
            loss, _ = ddpm_loss(model, xb, scheduler)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        hist.append(tot / len(x))
    model.eval()
    return model, hist
