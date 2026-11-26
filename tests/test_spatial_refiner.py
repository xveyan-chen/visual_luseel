import unittest

import torch

from models.spatial_refiner import PosteriorGuidedSpatialRefiner


class SpatialRefinerTest(unittest.TestCase):
    def test_identity_initialization_and_template_gradients(self):
        refiner = PosteriorGuidedSpatialRefiner(
            num_bins=12, channels=6, n_fft=64, hop_length=16
        )
        estimate = torch.randn(2, 2, 256, requires_grad=True)
        mixture = torch.randn(2, 2, 256)
        target = torch.randn(2, 2, 256)
        posterior = torch.zeros(2, 12)
        posterior[0, 2] = 1.0
        posterior[1, 8] = 1.0

        refined, _, template_loss = refiner(
            estimate, mixture, posterior, target=target
        )
        self.assertTrue(torch.allclose(refined, estimate, atol=2e-5, rtol=1e-5))
        (refined.square().mean() + template_loss).backward()
        self.assertGreater(refiner.angle_templates.grad.abs().sum().item(), 0.0)
        self.assertGreater(refiner.out.weight.grad.abs().sum().item(), 0.0)

    def test_wrong_posterior_changes_selected_template(self):
        refiner = PosteriorGuidedSpatialRefiner(
            num_bins=4, channels=6, n_fft=64, hop_length=16
        )
        with torch.no_grad():
            refiner.angle_templates[0].fill_(0.0)
            refiner.angle_templates[1].fill_(1.0)
        p0 = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        p1 = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
        t0 = torch.einsum("bk,kcf->bcf", p0, refiner.angle_templates)
        t1 = torch.einsum("bk,kcf->bcf", p1, refiner.angle_templates)
        self.assertFalse(torch.equal(t0, t1))


if __name__ == "__main__":
    unittest.main()
