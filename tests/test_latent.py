import unittest

import torch

from src.diffusion import LinearNoiseScheduler
from src.latent import sample_latent_cond


class ZeroConditionalDenoiser(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.no_label = 1

    def forward(self, z, t, labels):
        return torch.zeros_like(z)


class ConditionalLatentSamplingTests(unittest.TestCase):
    def test_standardized_latents_are_not_clipped_to_image_range(self):
        model = ZeroConditionalDenoiser()
        scheduler = LinearNoiseScheduler(T=2)

        samples = sample_latent_cond(
            model, scheduler, [0], z_dim=64, n_steps=1, guidance=1.0, seed=0
        )

        self.assertGreater(samples.max().item(), 1.0)
        self.assertLess(samples.min().item(), -1.0)


if __name__ == "__main__":
    unittest.main()
