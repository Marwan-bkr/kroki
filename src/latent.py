"""Level 3 — Latent diffusion in the VAE's latent space.

The fiche de thème proposes: "passage du modèle de diffusion du domaine pixel à
l'espace latent du VAE (niveau 0)… réduit la charge mémoire, accélère l'inférence".

Our VAE encodes a 28x28 image into a compact Gaussian latent z (a vector, not a
feature map). Diffusion in that space is therefore a diffusion over vectors, so
the denoiser is a small MLP instead of a U-Net. This is the honest, efficient
implementation of latent diffusion for our architecture and students can compare
its speed directly against the pixel DDPM of level 2 (the subject's suggested
level-3 speed comparison).

The training recipe and the sampling loop are the ECE diffusion-lab Part II
("Digits on demand: conditioning and guidance") applied to latent codes:

  * ``NO_LABEL`` — a reserved class used to **hide** the label during training
    (10 % of the batch, ``hide_label_probability``), so the network learns both
    the conditional and the unconditional denoiser; sampling then uses
    **classifier-free guidance** (guidance > 1 "exaggerates" the class, as in
    the lab's `generate_digits`).
  * DDIM-style deterministic sampling over a few steps (no noise added), which
    the level-2 notebook already established as the fast-sampling champion.

The unconditional variant (lab Part I, an MLP over (z, t)) remains available
through `MLPDenoiser` / `train_latent_diffusion` for a direct ablation.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .vae import Z_DIM


def _sinusoidal(t, dim: int, device):
    """Positional encoding of the noise level (DDPM / lab `noise_level_features`)."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=device) / half
    )
    angles = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class MLPDenoiser(nn.Module):
    """Unconditional denoiser: denoise(z_t, t) -> predicted noise, z_t in R^z_dim."""

    def __init__(self, z_dim: int = Z_DIM, hidden: int = 256, tdim: int = 64):
        super().__init__()
        self.tdim = tdim
        self.time_mlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.net = nn.Sequential(
            nn.Linear(z_dim + tdim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

    def embed(self, t):
        return _sinusoidal(t, self.tdim, t.device)

    def forward(self, z, t):
        temb = self.time_mlp(self.embed(t))
        return self.net(torch.cat([z, temb], dim=1))


class CondMLPDenoiser(nn.Module):
    """Conditional denoiser: denoise(z_t, t, label) -> predicted noise.

    Mirrors the lab Part II network *inside the latent space*: a label lookup
    table (the class labels, plus the reserved ``NO_LABEL`` row) is added to the
    noise-level embedding, and a small MLP returns the predicted noise.

    At sample time we query it twice — with the label and with NO_LABEL — and
    amplify the difference (classifier-free guidance).
    """
    def __init__(self, z_dim: int = Z_DIM, n_classes: int = 3,
                 hidden: int = 256, tdim: int = 128):
        super().__init__()
        self.z_dim = z_dim
        self.n_classes = n_classes
        self.tdim = tdim
        self.no_label = n_classes                       # reserved index (lab: NO_LABEL)
        self.level_mlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.label_table = nn.Embedding(n_classes + 1, tdim)   # classes + NO_LABEL
        self.net = nn.Sequential(
            nn.Linear(z_dim + tdim, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, z_dim),
        )

    def embed(self, t):
        return _sinusoidal(t, self.tdim, t.device)

    def forward(self, z, t, label):
        info = self.level_mlp(self.embed(t)) + self.label_table(label)
        return self.net(torch.cat([z, info], dim=1))


def train_latent_diffusion(z: torch.Tensor, scheduler, z_dim: int = Z_DIM,
                           epochs: int = 60, batch: int = 256, lr: float = 2e-3):
    """Train the *unconditional* MLP denoiser on latent vectors z (~N(0,I)).

    Returns (denoiser, history) ready for ddpm/ddim sampling over z.
    """
    torch.manual_seed(17)
    model = MLPDenoiser(z_dim).to(z.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        order = torch.randperm(len(z), device=z.device)
        for i in range(0, len(z), batch):
            zb = z[order[i:i + batch]]
            t = torch.randint(0, scheduler.T, (zb.shape[0],), device=zb.device)
            eps = torch.randn_like(zb)
            zt = scheduler.q_sample(zb, t, eps)
            eps_hat = model(zt, t)
            loss = F.mse_loss(eps, eps_hat)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(zb)
        hist.append(tot / len(z))
    model.eval()
    return model, hist


def train_latent_cond(z: torch.Tensor, labels: torch.Tensor, scheduler,
                      z_dim: int = Z_DIM, n_classes: int = 3,
                      epochs: int = 60, batch: int = 256, lr: float = 2e-3,
                      hide_label_probability: float = 0.1):
    """Train the *conditional* latent denoiser (lab Part II recipe).

    ``hide_label_probability`` of each batch has its label replaced by NO_LABEL
    so the same network learns conditional + unconditional denoising — this is
    what makes classifier-free guidance possible at sample time.

    Returns (denoiser, history) with history = list of mean squared errors.
    """
    torch.manual_seed(17)
    model = CondMLPDenoiser(z_dim, n_classes).to(z.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    no_label = torch.full_like(labels, n_classes)
    hist = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        order = torch.randperm(len(z), device=z.device)
        for i in range(0, len(z), batch):
            zb = z[order[i:i + batch]]
            yb = labels[order[i:i + batch]]
            t = torch.randint(0, scheduler.T, (zb.shape[0],), device=zb.device)
            eps = torch.randn_like(zb)
            zt = scheduler.q_sample(zb, t, eps)
            hide = torch.rand(yb.shape, device=yb.device) < hide_label_probability
            yb = torch.where(hide, no_label[: len(yb)], yb)   # sometimes hide the label
            eps_hat = model(zt, t, yb)
            loss = F.mse_loss(eps, eps_hat)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(zb)
        hist.append(tot / len(z))
    model.eval()
    return model, hist


@torch.no_grad()
def sample_latent_cond(model: CondMLPDenoiser, scheduler, labels,
                       z_dim: int = Z_DIM, n_steps: int = 30,
                       guidance: float = 3.0, seed: int = 0):
    """Generate one latent code per requested label, with classifier-free
    guidance (the lab Part II `generate_digits` loop over vectors).

    guidance=0 ignores the label, 1 follows it, >1 exaggerates it.
    Returns [n_labels, z_dim] latent codes in the same standardized space that
    was used for training (denormalize before decoding with the VAE).
    """
    model.eval()
    labels = torch.as_tensor(labels, dtype=torch.long, device=next(model.parameters()).device)
    n = len(labels)
    generator = torch.Generator(device=labels.device).manual_seed(seed)
    x = torch.randn(n, z_dim, generator=generator, device=labels.device)      # pure noise
    steps = torch.linspace(scheduler.T - 1, 0, n_steps).round().long().to(labels.device)
    no_label = torch.full_like(labels, model.no_label)
    for i, step in enumerate(steps):
        a_now = scheduler.alphabar[step].clamp_min(1e-12)
        a_next = (scheduler.alphabar[steps[i + 1]] if i + 1 < n_steps
                  else torch.ones_like(a_now)).clamp_min(1e-12)
        s = step.repeat(n)
        guess_with = model(x, s, labels)                                      # ask with the label...
        guess_without = model(x, s, no_label)                                 # ...and without it
        guess = guess_without + guidance * (guess_with - guess_without)       # amplify the difference
        clean_estimate = (x - (1 - a_now).sqrt() * guess) / a_now.sqrt()
        guess = (x - a_now.sqrt() * clean_estimate) / (1 - a_now).sqrt()
        x = a_next.sqrt() * clean_estimate + (1 - a_next).sqrt() * guess      # move and lower the noise
    return x
