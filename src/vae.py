"""Level 0 — Variational Auto-Encoder (VAE), the reference generator.

The subject asks for a VAE trained by us, with the VAE loss written by hand
(no-framework component). This module implements:

  encoder  : x -> mu, logvar            (diagonal Gaussian posterior q(z|x))
  decoder  : z -> p(x|z)                (Bernoulli likelihood -> binary cross-entropy)
  ELBO     : -E_q[log p(x|z)] + KL(q(z|x) || p(z)),  p(z)=N(0,I)

Reconstruction + KL is the "hand-written VAE loss" required by the assignment.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

Z_DIM = 16


class Encoder(nn.Module):
    def __init__(self, z_dim: int = Z_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),   # 28->14
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),  # 14->7
            nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU(),
        )
        self.fc_mu = nn.Linear(128, z_dim)
        self.fc_logvar = nn.Linear(128, z_dim)

    def forward(self, x):
        h = self.net(x)
        return self.fc_mu(h), self.fc_logvar(h)


class Decoder(nn.Module):
    def __init__(self, z_dim: int = Z_DIM):
        super().__init__()
        self.fc = nn.Linear(z_dim, 128)
        self.net = nn.Sequential(
            nn.Linear(128, 32 * 7 * 7), nn.ReLU(),
            nn.Unflatten(1, (32, 7, 7)),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),  # 7->14
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1),              # 14->28
        )

    def forward(self, z):
        return torch.sigmoid(self.net(self.fc(z)))


class VAE(nn.Module):
    def __init__(self, z_dim: int = Z_DIM):
        super().__init__()
        self.enc = Encoder(z_dim)
        self.dec = Decoder(z_dim)

    def reparametrize(self, mu, logvar):
        """Reparameterization trick: z = mu + eps*sigma, eps ~ N(0,I)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.enc(x)
        z = self.reparametrize(mu, logvar)
        recon = self.dec(z)
        return recon, mu, logvar


def vae_loss(recon, x, mu, logvar, beta: float = 1.0):
    """Hand-written ELBO. Recon = BCE (Bernoulli px). KL closed form for Gaussians.

    KL(q||p) = 0.5 * sum( mu^2 + sigma^2 - 1 - log sigma^2 ).
    """
    recon_loss = F.binary_cross_entropy(recon, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return (recon_loss + beta * kl) / x.shape[0]


def train_vae(x: torch.Tensor, z_dim: int = Z_DIM, epochs: int = 30, batch: int = 128,
              lr: float = 1e-3, beta: float = 1.0):
    """Train a VAE; return (model, history). x in [0,1] on DEVICE, [N,1,28,28]."""
    torch.manual_seed(7)
    model = VAE(z_dim).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for i in range(0, len(x), batch):
            xb = x[i:i + batch]
            recon, mu, lv = model(xb)
            loss = vae_loss(recon, xb, mu, lv, beta)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(xb)
        hist.append(tot / len(x))
    return model, hist
