import unittest

import torch

from diffusers.models.transformers.transformer_flux2 import Flux2Attention
from flux2_attention import Flux2AttentionRecorder
from flux2_attention import install_attention_recorder
from flux2_attention import manual_scaled_dot_product_attention
from train_flux2_lora import configure_lora


class AttentionCaptureTest(unittest.TestCase):
    def test_manual_attention_shapes_and_gradients(self):
        query = torch.randn(1, 2, 4, 8, requires_grad=True)
        key = torch.randn(1, 2, 5, 8, requires_grad=True)
        value = torch.randn(1, 2, 5, 8, requires_grad=True)
        output, weights = manual_scaled_dot_product_attention(query, key, value)
        self.assertEqual(output.shape, (1, 2, 4, 8))
        self.assertEqual(weights.shape, (1, 2, 4, 5))
        output.sum().backward()
        self.assertIsNotNone(query.grad)
        self.assertTrue(torch.isfinite(weights).all())

    def test_selected_columns_preserve_requested_tokens(self):
        weights = torch.arange(
            2 * 3 * 4 * 5, dtype=torch.float32
        ).reshape(2, 3, 4, 5)
        selected = weights[..., [1, 3]]
        self.assertEqual(selected.shape, (2, 3, 4, 2))
        self.assertTrue(torch.equal(selected[..., 0], weights[..., 1]))

    def test_boolean_attention_mask_removes_key(self):
        query = torch.ones(1, 1, 1, 2)
        key = torch.stack(
            [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])]
        ).reshape(1, 1, 2, 2)
        value = torch.tensor([[[[3.0], [7.0]]]])
        mask = torch.tensor([[[[True, False]]]])
        _, weights = manual_scaled_dot_product_attention(
            query,
            key,
            value,
            attention_mask=mask,
        )
        self.assertTrue(torch.allclose(weights[..., 1], torch.zeros(1)))

    def test_recorder_runs_with_real_flux2_attention(self):
        attention = Flux2Attention(
            query_dim=16,
            heads=2,
            dim_head=8,
            added_kv_proj_dim=16,
        )
        recorder = Flux2AttentionRecorder([1, 3])
        attention.set_processor(recorder)
        hidden_states = torch.randn(1, 3, 16)
        encoder_hidden_states = torch.randn(1, 4, 16)
        output = attention(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
        )
        self.assertEqual(len(output), 2)
        self.assertEqual(recorder.last_selected_attention.shape, (1, 2, 7, 2))

    def test_selected_attention_backpropagates_to_lora(self):
        from diffusers import Flux2Transformer2DModel

        transformer = Flux2Transformer2DModel(
            in_channels=8,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            timestep_guidance_channels=8,
            mlp_ratio=2.0,
            axes_dims_rope=(2, 2, 2, 2),
        )
        configure_lora(transformer, rank=2, alpha=2)
        recorder = install_attention_recorder(transformer, 0, [1])
        transformer(
            hidden_states=torch.randn(1, 4, 8),
            timestep=torch.tensor([0.5]),
            encoder_hidden_states=torch.randn(1, 3, 16),
            img_ids=torch.tensor(
                [[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0]],
                dtype=torch.float32,
            ),
            txt_ids=torch.tensor(
                [[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 0, 2]],
                dtype=torch.float32,
            ),
            guidance=torch.tensor([1.0]),
            return_dict=False,
        )
        recorder.last_selected_attention.square().mean().backward()
        self.assertTrue(
            any(
                parameter.grad is not None
                for parameter in transformer.parameters()
                if parameter.requires_grad
            )
        )


if __name__ == "__main__":
    unittest.main()
