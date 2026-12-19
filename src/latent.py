"""Level 3 — Latent diffusion in the VAE's latent space.

The fiche de thème proposes: "passage du modèle de diffusion du domaine pixel à
l'espace latent du VAE (niveau 0)… réduit la charge mémoire, accélère l'inférence".

Our VAE encodes a 28x28 image into a 16-dim Gaussian latent z (a vector, not a
feature map). Diffusion in that space is therefore a diffusion over vectors, so
the denoiser is a small MLP instead of a U-Net. This is the honest, efficient
implementation of latent diffusion for our architecture and students can compare
its speed directly against the pixel DDPM of level 2 (the subject's suggested
level-3 speed comparison).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPDenoiser(nn.Module):
    """denoise(z_t, t) -> predicted noise, for z_t in R^z_dim."""

    def __init__(self, z_dim: int = 16, hidden: int = 256, tdim: int = 64):
        super().__init__()
        self.tdim = tdim
        self.time_mlp = nn.Sequential(nn.Linear(tdim, tdim), nn.ReLU(), nn.Linear(tdim, tdim))
        self.net = nn.Sequential(
            nn.Linear(z_dim + tdim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, z_dim),
        )

    def embed(self, t):
        half = self.tdim // 2
        freqs = torch.exp(-torch.log(torch.tensor(10000.0)) * torch.arange(half, device=t.device) / half)
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=1)

    def forward(self, z, t):
        temb = self.time_mlp(self.embed(t))
        return self.net(torch.cat([z, temb], dim=1))


def train_latent_diffusion(z: torch.Tensor, scheduler, z_dim: int = 16,
                           epochs: int = 60, batch: int = 256, lr: float = 2e-3):
    """Train an MLP denoiser on latent vectors z (already standardized ~N(0,I)).

    Returns (denoiser, history) ready for ddpm/ddim sampling over z.
    """
    from .diffusion import ddpm_loss
    torch.manual_seed(17)
    model = MLPDenoiser(z_dim).to(z.device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for i in range(0, len(z), batch):
            zb = z[i:i + batch]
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
