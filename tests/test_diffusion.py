import unittest

import torch

from src.diffusion import (
    LinearNoiseScheduler,
    _predict_x0_from_eps,
    ddim_sample,
)


class ConstantNoiseModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, t):
        return torch.full_like(x, 10.0)


class PredictX0FromNoiseTests(unittest.TestCase):
    def test_recovers_clean_image_from_forward_noising_equation(self):
        x0 = torch.tensor([-1.0, -0.25, 0.4, 1.0])
        eps = torch.tensor([0.3, -0.7, 0.1, -0.2])
        alphabar = torch.tensor(0.36)
        xt = torch.sqrt(alphabar) * x0 + torch.sqrt(1 - alphabar) * eps

        recovered = _predict_x0_from_eps(xt, eps, alphabar)

        torch.testing.assert_close(recovered, x0)

    def test_ddim_recomputes_noise_after_clipping_predicted_image(self):
        seed = 123
        scheduler = LinearNoiseScheduler(T=2)
        model = ConstantNoiseModel()
        torch.manual_seed(seed)
        x = torch.randn((1, 1, 28, 28))
        eps = torch.full_like(x, 10.0)
        ab_t = scheduler.alphabar[1]
        ab_prev = scheduler.alphabar[0]
        x0 = ((x - torch.sqrt(1 - ab_t) * eps) / torch.sqrt(ab_t)).clamp(-1, 1)
        eps = (x - torch.sqrt(ab_t) * x0) / torch.sqrt(1 - ab_t)
        expected = torch.sqrt(ab_prev) * x0 + torch.sqrt(1 - ab_prev) * eps

        actual = ddim_sample(model, scheduler, x.shape, n_steps=1, seed=seed)

        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
