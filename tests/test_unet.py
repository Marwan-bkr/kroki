import unittest

import torch

from src.unet import UNet


class UNetTests(unittest.TestCase):
    def test_group_norm_supports_non_multiple_channel_widths(self):
        model = UNet(channels=(12, 24, 48))
        x = torch.randn(2, 1, 28, 28)
        t = torch.tensor([0, 999])

        output = model(x, t)

        self.assertEqual(output.shape, x.shape)
        self.assertTrue(torch.isfinite(output).all())


if __name__ == "__main__":
    unittest.main()
