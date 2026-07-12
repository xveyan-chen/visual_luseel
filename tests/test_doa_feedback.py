import unittest

import torch
import torch.nn as nn

from configs.config import Config
from models.luseel_binaural import DoAFeedbackAdapter, LUSEELBinaural


class DoAFeedbackTest(unittest.TestCase):
    @staticmethod
    def posterior_model(mode: str) -> LUSEELBinaural:
        model = object.__new__(LUSEELBinaural)
        nn.Module.__init__(model)
        model.config = Config()
        model.doa_feedback_mode = mode
        return model

    def test_gt_and_wrong_posteriors_are_normalized_and_distinct(self):
        angles = torch.tensor([10.0, 80.0, 80.0])
        logits = torch.zeros(3, 360)

        gt_model = self.posterior_model("gt")
        gt = gt_model._feedback_posterior(logits, angles)
        self.assertTrue(torch.allclose(gt.sum(-1), torch.ones(3), atol=1e-6))
        self.assertEqual(gt.argmax(-1).tolist(), [10, 80, 80])

        wrong_model = self.posterior_model("wrong")
        wrong = wrong_model._feedback_posterior(logits, angles)
        wrong_angles = wrong.argmax(-1)
        self.assertTrue(torch.allclose(wrong.sum(-1), torch.ones(3), atol=1e-6))
        circular_error = torch.remainder(
            wrong_angles.float() - angles + 180.0, 360.0
        ) - 180.0
        self.assertTrue(torch.all(circular_error.abs() > 5.0))

    def test_predicted_posterior_is_differentiable(self):
        model = self.posterior_model("predicted")
        logits = torch.randn(2, 360, requires_grad=True)
        posterior = model._feedback_posterior(logits, None)
        weights = torch.arange(360, dtype=posterior.dtype).unsqueeze(0)
        (posterior * weights).sum().backward()
        self.assertIsNotNone(logits.grad)
        self.assertGreater(logits.grad.abs().sum().item(), 0.0)

    def test_adapter_starts_as_identity_and_receives_gradients(self):
        adapter = DoAFeedbackAdapter(num_bins=360, feature_dim=16, hidden_dim=8)
        frequency = torch.randn(2, 20, 16, requires_grad=True)
        temporal = torch.randn(2, 12, 16, requires_grad=True)
        posterior = torch.softmax(torch.randn(2, 360), dim=-1)
        frequency_out, temporal_out = adapter(frequency, temporal, posterior)

        self.assertTrue(torch.equal(frequency_out, frequency))
        self.assertTrue(torch.equal(temporal_out, temporal))
        (frequency_out.square().mean() + temporal_out.square().mean()).backward()
        self.assertGreater(adapter.net[-1].weight.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
