"""Level 1 — DCGAN (Deep Convolutional GAN), same data & size as the VAE.

Generator maps a fixed-size noise vector z ~ N(0,I) to a 28x28 image in [-1,1]
using nearest-neighbor upsampling and convolutions. The convolutional
discriminator also receives a minibatch-standard-deviation feature, making
low-diversity fake batches easier to detect. Adversarial losses are
binary cross-entropy on labels real(1)/fake(0).

The training recipe is lifted from the ECE GAN lab (TP_GAN "done" + extras):
  * ``BCEWithLogitsLoss`` on raw logits — numerically stable (sigmoid+BCE);
  * Adam betas (0.5, 0.999) and a small LR for both players;
  * **label smoothing** on the real label (1 -> 0.9, the lab's E3/E4 variant)
    keeps the discriminator calibrations soft and prevents "confidently wrong"
    gradients from destabilizing G;
  * the same random z is re-used each epoch is left to the notebook (fixed noise
    grid), as in the lab;
  * per-batch sigmoid probabilities D(x) and D(G(z)) are recorded (the lab's
    balance probe) so divergence/collapse is visible in the notebook.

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
        self.base_channels = g * 4
        self.fc = nn.Linear(z_dim, g * 4 * 7 * 7)
        self.net = nn.Sequential(
            nn.Conv2d(g * 4, g * 4, 3, padding=1), nn.BatchNorm2d(g * 4), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),                                  # 7 -> 14
            nn.Conv2d(g * 4, g * 2, 3, padding=1), nn.BatchNorm2d(g * 2), nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),                                  # 14 -> 28
            nn.Conv2d(g * 2, g, 3, padding=1), nn.BatchNorm2d(g), nn.ReLU(),
            nn.Conv2d(g, 1, 3, padding=1), nn.Tanh(),
        )

    def forward(self, z):
        h = self.fc(z).view(-1, self.base_channels, 7, 7)
        return self.net(h)


class Discriminator(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, d, 4, 2, 1), nn.LeakyReLU(0.2),                    # 28->14
            nn.Conv2d(d, d * 2, 4, 2, 1), nn.BatchNorm2d(d * 2), nn.LeakyReLU(0.2),  # ->7
        )
        self.head = nn.Linear(d * 2 * 7 * 7 + 1, 1)

    def forward(self, x):
        h = self.features(x)
        batch_std = h.var(dim=0, unbiased=False).add(1e-8).sqrt().mean()
        batch_std = batch_std.expand(h.shape[0], 1)
        h = torch.cat((h.flatten(1), batch_std), dim=1)
        return self.head(h)   # logits (no sigmoid here: we use BCEWithLogits)


def _dcgan_init(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def train_dcgan(x: torch.Tensor, z_dim: int = 100, epochs: int = 30, batch: int = 128,
                lr: float = 2e-4, betas=(0.5, 0.999), gp: bool = False,
                lr_d: float | None = None, label_smoothing: float = 0.1):
    """Train DCGAN with minibatch diversity feedback and a loss-gated discriminator.

    x is [N,1,28,28] in [0,1]. ``lr`` is G's learning rate; D defaults to one
    quarter of it. D sees a minibatch-standard-deviation feature to identify
    low-diversity generated batches. Training examples are reshuffled each epoch.
    D updates pause when its averaged real/fake loss is below 0.5.
    ``label_smoothing`` softens the real label: target = 1 - label_smoothing
    (0.1 -> real label 0.9, the lab's E3/E4 variant).
    """
    torch.manual_seed(11)
    G = Generator(z_dim).to(x.device)
    D = Discriminator().to(x.device)
    G.apply(_dcgan_init)
    D.apply(_dcgan_init)
    if lr_d is None:
        lr_d = lr * 0.25
    optG = torch.optim.Adam(G.parameters(), lr=lr, betas=betas)
    optD = torch.optim.Adam(D.parameters(), lr=lr_d, betas=betas)
    lossf = nn.BCEWithLogitsLoss()
    x = (x - 0.5) * 2  # GAN training is smoother in [-1,1]
    hist = {"d": [], "d_p": [], "g": [], "d_real": [], "d_fake": [], "d_updated": []}
    real_label = 1.0 - max(0.0, min(1.0, label_smoothing))

    for ep in range(epochs):
        order = torch.randperm(len(x), device=x.device)
        for i in range(0, len(x), batch):
            xb = x[order[i:i + batch]]
            n = xb.shape[0]

            # ---- train D ----
            optD.zero_grad(set_to_none=True)
            real = torch.full((n, 1), real_label, device=xb.device)   # lab: 1 -> 0.9
            fake = torch.zeros(n, 1, device=xb.device)
            z = torch.randn(n, z_dim, device=xb.device)
            with torch.no_grad():
                x_fake = G(z)
            logit_real = D(xb)
            logit_fake = D(x_fake)
            d_real_loss = lossf(logit_real, real)
            d_fake_loss = lossf(logit_fake, fake)
            d_loss = 0.5 * (d_real_loss + d_fake_loss)
            d_updated = d_loss.detach().item() >= 0.5
            if d_updated:
                d_loss.backward()
                optD.step()
            with torch.no_grad():
                d_real_p = torch.sigmoid(logit_real).mean().item()   # lab's balance probe
                d_fake_p = torch.sigmoid(logit_fake).mean().item()

            # ---- train G ----
            optG.zero_grad(set_to_none=True)
            z = torch.randn(n, z_dim, device=xb.device)
            D.requires_grad_(False)
            g_loss = lossf(D(G(z)), torch.ones(n, 1, device=xb.device))  # non-saturating
            g_loss.backward(); optG.step()
            D.requires_grad_(True)

            hist["d"].append(d_loss.item())
            hist["d_real"].append(d_real_p)
            hist["d_fake"].append(d_fake_p)
            hist["d_p"].append(0.5 * (d_real_p + d_fake_p))
            hist["d_updated"].append(d_updated)
            hist["g"].append(g_loss.item())
    # remember normalization for sampling
    G.eval()
    return G, D, hist
