"""Diffusion building blocks shared by Level 2 (pixel DDPM/DDIM) and
Level 3 (latent diffusion on the VAE code).

We write the **scheduler** and both **samplers** by hand, because the subject
requires at least one no-framework component and diffusion is a great candidate.
Nothing here uses torch's built-in diffusion helpers.
"""
from __future__ import annotations

import torch

# --------------------------------------------------------------------------- #
# Noise scheduler (hand-written). Linear variance schedule, as in Ho et al. 2020.
# --------------------------------------------------------------------------- #
class LinearNoiseScheduler:
    """beta_t grows linearly from beta_1 to beta_T.

    alpha_t = 1 - beta_t
    alphabar_t = prod_{s<=t} alpha_s

    q(x_t | x_0) = N(x_t ; sqrt(alphabar_t) x_0, (1 - alphabar_t) I)
    """

    def __init__(self, T: int = 1000, beta_1: float = 1e-4, beta_T: float = 0.02):
        self.T = T
        betas = torch.linspace(beta_1, beta_T, T)
        alphas = 1.0 - betas
        alphabar = torch.cumprod(alphas, dim=0)
        self.betas = betas
        self.alphas = alphas
        self.alphabar = alphabar

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None):
        """Forward/noising step: add the noise that matches level t. (Level-2 loss target.)"""
        noise = torch.randn_like(x0) if noise is None else noise
        ab = self.alphabar[t].view(-1, *([1] * (x0.ndim - 1)))
        return torch.sqrt(ab) * x0 + torch.sqrt(1 - ab) * noise


# --------------------------------------------------------------------------- #
# DDPM training loss  (Ho et al. 2020): simple L2 on predicted epsilon.
# --------------------------------------------------------------------------- #
def ddpm_loss(model, x0, scheduler, t=None):
    """NLL-free loss: E_t || eps - eps_theta(x_t, t) ||^2."""
    B = x0.shape[0]
    if t is None:
        t = torch.randint(0, scheduler.T, (B,), device=x0.device)
    eps = torch.randn_like(x0)
    xt = scheduler.q_sample(x0, t, eps)
    eps_hat = model(xt, t)
    return torch.mean((eps - eps_hat) ** 2), t


def _predict_x0_from_eps(x, eps, alphabar):
    return (x - torch.sqrt(1 - alphabar) * eps) / torch.sqrt(alphabar)


# --------------------------------------------------------------------------- #
# Hand-written DDPM ancestral sampler.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def ddpm_sample(model, scheduler, shape, n_steps=None, seed=None):
    """Reverse chain (Ho et al. Algorithm 2). n_steps lets you compare full vs. short chains.

    At each step we re-derive the predicted x0 from the predicted noise, then walk
    to the previous level by adding posterior noise (sigma_t * z, z=0 only at t=1).
    """
    if seed is not None:
        torch.manual_seed(seed)
    T = scheduler.T
    n_steps = T if n_steps is None else n_steps
    step = max(1, T // n_steps)
    model.eval()
    x = torch.randn(shape, device=next(model.parameters()).device)
    for t in range(T, 0, -step):
        t_t = torch.full((shape[0],), t - 1, dtype=torch.long, device=x.device)
        eps = model(x, t_t)
        beta = scheduler.betas[t - 1]
        ab_t = scheduler.alphabar[t - 1].clamp_min(1e-12)
        ab_prev = scheduler.alphabar[t - 2].clamp_min(1e-12) if t > 1 else torch.ones_like(ab_t)
        # x0 predicted from noise, then posterior mean (canonical form)
        x0_pred = _predict_x0_from_eps(x, eps, ab_t)
        x0_pred = x0_pred.clamp(-1, 1)
        # Posterior mean of q(x_{t-1} | x_t, x0_pred):
        #   coeff1 * x0_pred + coeff2 * x_t
        coeff1 = torch.sqrt(ab_prev) * beta / (1 - ab_t)
        coeff2 = torch.sqrt(1 - beta) * (1 - ab_prev) / (1 - ab_t)
        mean = coeff1 * x0_pred + coeff2 * x
        if t > 1:
            sigma = torch.sqrt(beta)
            x = mean + sigma * torch.randn_like(x)
        else:
            x = mean
    return x


# --------------------------------------------------------------------------- #
# Hand-written DDIM sampler (Song et al. 2021) — the no-framework highlight.
# --------------------------------------------------------------------------- #
@torch.no_grad()
def ddim_sample(model, scheduler, shape, n_steps=50, eta=0.0, seed=None):
    """Deterministic (eta=0) or stochastic (eta>0) fast sampling.

    x_{t-1} = sqrt(alphabar_{t-1}) * x0_pred + sqrt(1 - alphabar_{t-1} - sigma_t^2) * eps_pred
              + sigma_t * z
    with sigma_t^2 = eta^2 * (1 - alphabar_{t-1})/(1 - alphabar_t) * (1 - alphabar_t / alphabar_{t-1})
    """
    if seed is not None:
        torch.manual_seed(seed)
    T = scheduler.T
    model.eval()
    x = torch.randn(shape, device=next(model.parameters()).device)
    ts = torch.linspace(T - 1, 0, n_steps + 1, dtype=torch.long, device=x.device)
    for i in range(n_steps):
        t = ts[i].item()
        t_next = ts[i + 1].item()
        t_t = torch.full((shape[0],), t, dtype=torch.long, device=x.device)
        eps = model(x, t_t)
        ab_t = scheduler.alphabar[t].clamp_min(1e-12)
        ab_prev = scheduler.alphabar[max(t_next, 0)].clamp_min(1e-12)
        x0_pred = _predict_x0_from_eps(x, eps, ab_t)
        x0_pred = x0_pred.clamp(-1, 1)
        eps = (x - torch.sqrt(ab_t) * x0_pred) / torch.sqrt((1 - ab_t).clamp_min(1e-12))
        sigma = eta * torch.sqrt((1 - ab_prev) / (1 - ab_t).clamp_min(1e-12) * (1 - ab_t / ab_prev.clamp_min(1e-12)).clamp_min(0))
        c = torch.sqrt(1 - ab_prev - sigma ** 2).clamp_min(0)
        noise = torch.randn_like(x) if eta > 0 and t_next > 0 else 0.0
        x = torch.sqrt(ab_prev) * x0_pred + c * eps + sigma * noise
    return x
