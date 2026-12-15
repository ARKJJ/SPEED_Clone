import unittest
from types import SimpleNamespace

from train_flux2_lora import _guidance_for
from train_flux2_lora import configure_lora
from train_flux2_lora import build_lora_target_names

try:
    from diffusers import Flux2Transformer2DModel
except ImportError:
    Flux2Transformer2DModel = None


class LoraTargetTest(unittest.TestCase):
    def test_guidance_defaults_to_none_without_model_flag(self):
        transformer = SimpleNamespace(config=SimpleNamespace())
        self.assertIsNone(_guidance_for(transformer, {}, 1))

    def test_targets_all_double_blocks_only(self):
        targets = build_lora_target_names(double_block_count=5)
        self.assertEqual(len(targets), 10)
        self.assertEqual(targets[0], "transformer_blocks.0.attn.add_q_proj")
        self.assertEqual(targets[1], "transformer_blocks.0.attn.add_k_proj")
        self.assertEqual(targets[-1], "transformer_blocks.4.attn.add_k_proj")
        self.assertTrue(
            all("single_transformer_blocks" not in name for name in targets)
        )

    @unittest.skipUnless(Flux2Transformer2DModel is not None, "diffusers unavailable")
    def test_configure_lora_attaches_only_double_block_qk(self):
        transformer = Flux2Transformer2DModel(
            in_channels=8,
            num_layers=2,
            num_single_layers=1,
            attention_head_dim=4,
            num_attention_heads=2,
            joint_attention_dim=16,
            timestep_guidance_channels=8,
            mlp_ratio=2.0,
            axes_dims_rope=(2, 2, 2, 2),
        )
        targets = configure_lora(transformer, rank=2, alpha=2)
        trainable = {
            name
            for name, parameter in transformer.named_parameters()
            if parameter.requires_grad
        }
        self.assertEqual(len(targets), 4)
        self.assertTrue(
            all(
                any(name.startswith(f"{target}.lora_") for target in targets)
                for name in trainable
            )
        )
        self.assertEqual(
            {
                target
                for target in targets
                if any(name.startswith(f"{target}.lora_") for name in trainable)
            },
            set(targets),
        )
        self.assertFalse(
            any("single_transformer_blocks" in name for name in trainable)
        )


if __name__ == "__main__":
    unittest.main()
