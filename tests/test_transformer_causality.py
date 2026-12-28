import unittest

import torch

from diffusion_policy.model.diffusion.transformer_for_diffusion import TransformerForDiffusion


class TestTransformerCausality(unittest.TestCase):
    def test_future_observation_gradients(self):
        # Use more condition tokens (time + 3 observations) than action tokens.
        for causal, layers in [(True, 1), (True, 0), (False, 1)]:
            with self.subTest(causal=causal, layers=layers), torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                model = TransformerForDiffusion(
                    input_dim=2, output_dim=2, horizon=3, n_obs_steps=3,
                    cond_dim=4, n_layer=1, n_head=2, n_emb=16,
                    causal_attn=causal, n_cond_layers=layers
                ).eval()
                obs = torch.randn(2, 3, 4, requires_grad=True)
                output = model(torch.randn(2, 3, 2), 5, cond=obs)
                grad, = torch.autograd.grad(output[:, 0].sum(), obs)

                self.assertGreater(grad[:, 0].abs().sum().item(), 0)
                if causal:
                    self.assertEqual(torch.count_nonzero(grad[:, 1:]).item(), 0)
                else:
                    self.assertGreater(grad[:, 1:].abs().sum().item(), 0)
