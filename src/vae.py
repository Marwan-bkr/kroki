"""Level 0 — Variational Auto-Encoder (VAE), the reference generator.

The subject asks for a VAE trained by us, with the VAE loss written by hand
(no-framework component). This module first implements the vanilla VAE, then
(optional weighting) improves fidelity on sparse doodles.

Architecture follows the ECE generative-modeling lab ("Variational AutoEncoder"):
a stride-2 convolutional encoder (28→14→7, channels base→2·base — 32→64 by
default, the same capacity as the lab), a dense Gaussian head, and a
transposed-convolutional decoder (7→14→28) with a sigmoid output.

  encoder  : x -> mu, logvar            (diagonal Gaussian posterior q(z|x))
  decoder  : z -> p(x|z)                (Bernoulli likelihood -> binary cross-entropy)
  loss     : BCE + KL (three tracked components, like the lab's metrics)

Foreground weighting is an optional modification for sparse doodle images.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

Z_DIM = 32


class Encoder(nn.Module):
    """Convolutional encoder: 28x28 -> 14x14 -> 7x7 (stride-2 convs, no pooling)."""

    def __init__(self, z_dim: int = Z_DIM, base: int = 32):
        super().__init__()
        self.base = base
        self.convs = nn.Sequential(
            nn.Conv2d(1, base, 3, stride=2, padding=1), nn.ReLU(),           # 28 -> 14
            nn.Conv2d(base, base * 2, 3, stride=2, padding=1), nn.ReLU(),    # 14 -> 7
        )
        self.head = nn.Sequential(nn.Linear(base * 2 * 7 * 7, 128), nn.ReLU())
        self.fc_mu = nn.Linear(128, z_dim)
        self.fc_logvar = nn.Linear(128, z_dim)

    def forward(self, x):
        h = self.head(self.convs(x).flatten(1))
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    """Transposed-convolutional decoder: z -> 7x7 -> 14x14 -> 28x28 (sigmoid)."""

    def __init__(self, z_dim: int = Z_DIM, base: int = 32):
        super().__init__()
        self.base = base
        self.fc = nn.Sequential(nn.Linear(z_dim, base * 2 * 7 * 7), nn.ReLU())
        self.convs = nn.Sequential(
            nn.ConvTranspose2d(base * 2, base * 2, 3, stride=2, padding=1,
                               output_padding=1), nn.ReLU(),                 # 7 -> 14
            nn.ConvTranspose2d(base * 2, base, 3, stride=2, padding=1,
                               output_padding=1), nn.ReLU(),                 # 14 -> 28
            nn.ConvTranspose2d(base, 1, 3, padding=1),                       # 28
        )

    def forward(self, z):
        h = self.fc(z).view(-1, self.base * 2, 7, 7)
        return torch.sigmoid(self.convs(h))


class VAE(nn.Module):
    def __init__(self, z_dim: int = Z_DIM, base: int = 32):
        super().__init__()
        self.enc = Encoder(z_dim, base)
        self.dec = Decoder(z_dim, base)

    def reparametrize(self, mu, logvar):
        """Reparameterization trick: z = mu + eps*sigma, eps ~ N(0,I).

        STDOUT-free, differentiable: randomness lives in eps (lab: E + STD*epsilon).
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.enc(x)
        z = self.reparametrize(mu, logvar)
        recon = self.dec(z)
        return recon, mu, logvar


def vae_loss(recon, x, mu, logvar, beta: float = 1.0,
             foreground_weight: float = 1.0):
    """Hand-written ELBO; returns (total, recon, kl) — the lab's three metrics.

    KL(q||p) = 0.5 * sum( mu^2 + sigma^2 - 1 - log sigma^2 ).
    A foreground_weight of 1.0 gives the standard ELBO reconstruction term;
    weights>1 upweight ink pixels so the decoder does not "cheat" with faint
    near-empty outputs on sparse doodles.

    recon: per-image BCE sum, averaged over batch.
    kl   : per-vector closed-form KL, averaged over batch.
    total: recon + beta*kl.
    """
    if foreground_weight <= 0:
        raise ValueError("foreground_weight must be positive")
    pixel_bce = F.binary_cross_entropy(recon, x, reduction="none")
    weights = 1.0 + (foreground_weight - 1.0) * x
    recon_loss = (pixel_bce * weights).sum(dim=(1, 2, 3)).mean()
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
    total = recon_loss + beta * kl
    return total, recon_loss, kl


def train_vae(x: torch.Tensor, z_dim: int = Z_DIM, epochs: int = 30, batch: int = 128,
              lr: float = 1e-3, beta: float = 1.0, base: int = 32,
              foreground_weight: float = 1.0):
    """Train the convolutional VAE; x is [N,1,28,28] in [0,1].

    Returns (model, history) where history is a list of (total, recon, kl)
    per epoch — letting notebooks/REPORT show the reconstruction-vs-prior
    trade-off exactly like the lab's three-metric tracking.
    """
    torch.manual_seed(7)
    model = VAE(z_dim, base).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        model.train()
        tot = rl = kl = 0.0
        order = torch.randperm(len(x), device=x.device)
        for i in range(0, len(x), batch):
            xb = x[order[i:i + batch]]
            recon, mu, lv = model(xb)
            t, r, k = vae_loss(recon, xb, mu, lv, beta, foreground_weight)
            opt.zero_grad(); t.backward(); opt.step()
            m = xb.shape[0]
            tot += t.item() * m; rl += r.item() * m; kl += k.item() * m
        hist.append((tot / len(x), rl / len(x), kl / len(x)))
    return model, hist
