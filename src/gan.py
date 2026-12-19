"""Level 1 — DCGAN (Deep Convolutional GAN), same data & size as the VAE.

Generator maps a fixed-size noise vector z ~ N(0,I) to a 28x28 image in [-1,1]
via transposed convolutions. Discriminator is a plain CNN returning P(real).
Adversarial losses are standard binary cross-entropy on labels real(1)/fake(0).

Pitfalls the subject flags: training instability and mode collapse. We monitor
both — the notebook shows the real-vs-fake balance and the number of distinct
labels the classifier recovers — because reporting *when a level helps or fails
to help* is part of the assignment.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Generator(nn.Module):
    def __init__(self, z_dim: int = 100, g: int = 64):
        super().__init__()
        # h = (in-1)*stride - 2*pad + kernel  →  7 -> 14 -> 28
        self.net = nn.Sequential(
            nn.ConvTranspose2d(z_dim, g * 8, 7, 1, 0), nn.BatchNorm2d(g * 8), nn.ReLU(),  # 1 -> 7
            nn.ConvTranspose2d(g * 8, g * 4, 4, 2, 1), nn.BatchNorm2d(g * 4), nn.ReLU(),  # 7 -> 14
            nn.ConvTranspose2d(g * 4, g * 2, 4, 2, 1), nn.BatchNorm2d(g * 2), nn.ReLU(),  # 14 -> 28
            nn.ConvTranspose2d(g * 2, 1, 3, 1, 1), nn.Tanh(),                             # 28
        )

    def forward(self, z):
        return self.net(z.view(*z.shape, 1, 1))


class Discriminator(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, d, 4, 2, 1), nn.LeakyReLU(0.2), nn.Dropout(0.3),   # 28->14
            nn.Conv2d(d, d * 2, 4, 2, 1), nn.BatchNorm2d(d * 2), nn.LeakyReLU(0.2), nn.Dropout(0.3),  # ->7
            nn.Flatten(),
            nn.Linear(d * 2 * 7 * 7, 1),
        )

    def forward(self, x):
        return self.net(x)   # logits (no sigmoid here: we use BCEWithLogits)


def train_dcgan(x: torch.Tensor, z_dim: int = 100, epochs: int = 30, batch: int = 128,
                lr: float = 2e-4, betas=(0.5, 0.999), gp: bool = False,
                lr_d: float | None = None):
    """Train DCGAN with a slower, loss-gated discriminator; x is [N,1,28,28] in [0,1].

    ``lr`` is G's learning rate; D defaults to one quarter of it. D updates
    pause when its averaged real/fake loss is below 0.5, then resume as G catches up.
    """
    torch.manual_seed(11)
    G = Generator(z_dim).to(x.device)
    D = Discriminator().to(x.device)
    if lr_d is None:
        lr_d = lr * 0.25
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=betas)
    optD = torch.optim.Adam(D.parameters(), lr=lr_d, betas=betas)
    lossf = nn.BCEWithLogitsLoss()
    x = (x - 0.5) * 2  # GAN training is smoother in [-1,1]
    hist = {"d": [], "d_real": [], "d_fake": [], "d_updated": [], "g": []}

    for ep in range(epochs):
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            n = xb.shape[0]

            # ---- train D ----
            optD.zero_grad(set_to_none=True)
            real = torch.ones(n, 1, device=xb.device)
            fake = torch.zeros(n, 1, device=xb.device)
            z = torch.randn(n, z_dim, device=xb.device)
            with torch.no_grad():
                x_fake = G(z)
            d_real_loss = lossf(D(xb), real)
            d_fake_loss = lossf(D(x_fake), fake)
            d_loss = 0.5 * (d_real_loss + d_fake_loss)
            d_updated = d_loss.detach().item() >= 0.5
            if d_updated:
                d_loss.backward()
                optD.step()

            # ---- train G ----
            optG.zero_grad(set_to_none=True)
            z = torch.randn(n, z_dim, device=xb.device)
            D.requires_grad_(False)
            g_loss = lossf(D(G(z)), real)  # non-saturating
            g_loss.backward(); optG.step()
            D.requires_grad_(True)

            hist["d"].append(d_loss.item())
            hist["d_real"].append(d_real_loss.item())
            hist["d_fake"].append(d_fake_loss.item())
            hist["d_updated"].append(d_updated)
            hist["g"].append(g_loss.item())
    # remember normalization for sampling
    G.eval()
    return G, D, hist
