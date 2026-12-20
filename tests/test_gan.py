import unittest

import torch

from src.gan import Discriminator, Generator


class DiscriminatorTests(unittest.TestCase):
    def test_minibatch_diversity_feature_handles_single_and_multiple_samples(self):
        torch.manual_seed(0)
        model = Discriminator(d=4)

        for batch_size in (1, 4):
            with self.subTest(batch_size=batch_size):
                logits = model(torch.randn(batch_size, 1, 28, 28))

                self.assertEqual(logits.shape, (batch_size, 1))
                self.assertTrue(torch.isfinite(logits).all())


class GeneratorTests(unittest.TestCase):
    def test_upsample_generator_returns_bounded_28px_images(self):
        torch.manual_seed(0)
        model = Generator(z_dim=8, g=4)

        images = model(torch.randn(3, 8))

        self.assertEqual(images.shape, (3, 1, 28, 28))
        self.assertTrue(torch.isfinite(images).all())
        self.assertGreaterEqual(images.min().item(), -1.0)
        self.assertLessEqual(images.max().item(), 1.0)


if __name__ == "__main__":
    unittest.main()
