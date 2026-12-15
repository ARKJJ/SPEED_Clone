import argparse
import importlib.machinery
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch


FLUX2_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLUX2_DIR))


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module


_stub("pandas", read_csv=None)
_stub("diffusers", Flux2KleinPipeline=object)


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "mlp_svd_dp", FLUX2_DIR / "mlp_svd_dp.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SequentialDPUpdateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_module()

    def test_gate_aware_update_uses_mlp_svd_nullspace(self):
        weight = torch.zeros(3, 4, dtype=torch.float32)
        target = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
        residual = torch.tensor([[2.0], [4.0], [0.0]])
        gate = torch.tensor([[1.0], [2.0], [0.0]])
        retain = torch.tensor([[0.0], [1.0], [0.0], [0.0]])

        delta, stats = self.module.target_svd_dp_update(
            weight=weight,
            target_inputs=target,
            residuals=residual,
            gates=gate,
            retain_inputs=retain,
            threshold=0.5,
            energy_fraction=1.0,
        )

        torch.testing.assert_close(gate * (delta @ target), residual)
        torch.testing.assert_close(delta @ retain, torch.zeros(3, 1))
        self.assertEqual(stats["selected_directions"], 1)
        self.assertEqual(stats["editable_dim"], 3)

    def test_target_svd_uses_float32(self):
        weight = torch.zeros(3, 4, dtype=torch.float32)
        target = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
        residual = torch.tensor([[2.0], [0.0], [0.0]])
        gate = torch.ones(3, 1)
        retain = torch.tensor([[0.0], [1.0], [0.0], [0.0]])
        svd_input_dtypes = []
        original_svd = torch.linalg.svd

        def record_svd(matrix, *args, **kwargs):
            svd_input_dtypes.append(matrix.dtype)
            return original_svd(matrix, *args, **kwargs)

        with patch.object(torch.linalg, "svd", side_effect=record_svd):
            self.module.target_svd_dp_update(
                weight=weight,
                target_inputs=target,
                residuals=residual,
                gates=gate,
                retain_inputs=retain,
                threshold=0.5,
                energy_fraction=1.0,
            )

        self.assertEqual(svd_input_dtypes[0], torch.float32)

    def test_retain_projection_uses_sample_gram_eigh(self):
        weight = torch.zeros(3, 4, dtype=torch.float32)
        target = torch.tensor([[1.0], [0.0], [0.0], [0.0]])
        residual = torch.tensor([[2.0], [0.0], [0.0]])
        gate = torch.ones(3, 1)
        retain = torch.tensor([[0.0], [1.0], [0.0], [0.0]])
        eigh_inputs = []
        original_eigh = torch.linalg.eigh

        def record_eigh(matrix, *args, **kwargs):
            eigh_inputs.append((matrix.dtype, tuple(matrix.shape)))
            return original_eigh(matrix, *args, **kwargs)

        with patch.object(torch.linalg, "eigh", side_effect=record_eigh):
            self.module.target_svd_dp_update(
                weight=weight,
                target_inputs=target,
                residuals=residual,
                gates=gate,
                retain_inputs=retain,
                threshold=0.5,
                energy_fraction=1.0,
            )

        self.assertEqual(eigh_inputs, [(torch.float32, (1, 1))])

    def test_no_retain_leaves_target_directions_editable(self):
        weight = torch.zeros(2, 2, dtype=torch.float32)
        target = torch.tensor([[1.0], [1.0]])
        residual = torch.tensor([[2.0], [4.0]])
        gate = torch.ones(2, 1)

        delta, stats = self.module.target_svd_dp_update(
            weight=weight,
            target_inputs=target,
            residuals=residual,
            gates=gate,
            retain_inputs=None,
            threshold=0.1,
            energy_fraction=1.0,
        )

        torch.testing.assert_close(gate * (delta @ target), residual)
        self.assertEqual(stats["editable_dim"], 2)
        self.assertEqual(stats["retain_samples"], 0)

    def test_multiple_guides_project_into_their_subspace(self):
        target = torch.tensor([1.0, 2.0, 0.0])
        guides = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])

        projected = self.module.guide_proxy(target, guides)

        torch.testing.assert_close(projected, torch.tensor([1.0, 1.0, 1.0]))

    def test_concept_trace_is_reordered_to_token_major_steps(self):
        trace = torch.tensor([[0.0, 1.0, 2.0, 3.0]])

        ordered = self.module.token_major_steps(trace, steps=2, tokens=2)

        torch.testing.assert_close(ordered, torch.tensor([[0.0, 2.0, 1.0, 3.0]]))

    def test_replace_indices_support_all_last_and_per_concept_values(self):
        self.assertEqual(
            self.module.parse_replace_indices("all", original_count=2, total_count=2),
            [None, None],
        )
        self.assertEqual(
            self.module.parse_replace_indices("last", original_count=2, total_count=2),
            ["last", "last"],
        )
        self.assertEqual(
            self.module.parse_replace_indices("0,1;2", original_count=2, total_count=2),
            [[0, 1], [2]],
        )

    def test_layer_samples_follow_token_major_step_order(self):
        name = "block"
        targets = ["target"]
        guides = ["guide"]
        target_positions = {"target": [0, 1]}
        guide_positions = {"guide": [0]}
        target_trace = {
            "target": {
                name: {
                    "input": torch.tensor([
                        [0.0, 1.0, 2.0, 3.0],
                        [10.0, 11.0, 12.0, 13.0],
                    ]),
                    "output": torch.tensor([
                        [0.0, 1.0, 2.0, 3.0],
                        [10.0, 11.0, 12.0, 13.0],
                    ]),
                    "gate": torch.ones(1, 4),
                }
            }
        }
        guide_trace = {
            "guide": {
                name: {
                    "output": torch.tensor([[10.0, 20.0], [20.0, 30.0]])
                }
            }
        }

        keys, residuals, gates = self.module.layer_samples(
            target_trace, guide_trace, targets, guides,
            target_positions, guide_positions, name, steps=2,
        )

        torch.testing.assert_close(
            keys, torch.tensor([[0.0, 2.0, 1.0, 3.0], [10.0, 12.0, 11.0, 13.0]])
        )
        torch.testing.assert_close(
            residuals,
            torch.tensor([[10.0, 18.0, 9.0, 17.0], [10.0, 18.0, 9.0, 17.0]]),
        )
        torch.testing.assert_close(gates, torch.ones(1, 4))

    def test_main_does_not_duplicate_dp_max_sequence_length(self):
        dp = types.ModuleType("DP")

        def edit_parser(_method):
            parser = argparse.ArgumentParser()
            parser.add_argument(
                "--edit_concepts", "--target_concepts", dest="edit_concepts",
                required=True,
            )
            parser.add_argument(
                "--guide_concepts", "--anchor_concepts", dest="guide_concepts",
            )
            parser.add_argument("--max_sequence_length", type=int, default=512)
            parser.add_argument(
                "--model_id", "--sd_ckpt", dest="model_id", default="model"
            )
            parser.add_argument("--device", default="cuda:0")
            parser.add_argument("--torch_dtype", default="bfloat16")
            parser.add_argument(
                "--save_dir", "--save_path", dest="save_dir", default="logs"
            )
            parser.add_argument(
                "--exp_name", "--file_name", dest="exp_name", default="edit"
            )
            return parser

        dp.edit_parser = edit_parser
        dp.concept_inputs = lambda args, _parser: (
            [args.edit_concepts], [args.guide_concepts], []
        )

        class Pipeline:
            @classmethod
            def from_pretrained(cls, *_args, **_kwargs):
                raise RuntimeError("pipeline reached")

        original_pipeline = self.module.Flux2KleinPipeline
        self.module.Flux2KleinPipeline = Pipeline
        try:
            with patch.dict(sys.modules, {"DP": dp}), patch.object(
                sys,
                "argv",
                [
                    "mlp_svd_dp.py",
                    "--target_concepts", "cat",
                    "--anchor_concepts", "dog",
                ],
            ):
                with self.assertRaisesRegex(RuntimeError, "pipeline reached"):
                    self.module.main()
        finally:
            self.module.Flux2KleinPipeline = original_pipeline

    def test_content_tokens_do_not_depend_on_dp_export(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **_kwargs):
                return f"<u>{messages[0]['content']}</u>"

            def __call__(self, text, **_kwargs):
                return {
                    "offset_mapping": [
                        (index, index + 1) for index in range(len(text))
                    ]
                }

        with patch.dict(sys.modules, {"DP": types.ModuleType("DP")}):
            indices = self.module.content_token_indices(
                Tokenizer(), "Cat", max_sequence_length=16
            )

        self.assertEqual(indices, [3, 4, 5])

    def test_reverse_sample_order_flips_all_dp_columns(self):
        keys = torch.tensor([[1.0, 2.0, 3.0]])
        residuals = torch.tensor([[10.0, 20.0, 30.0]])
        gates = torch.tensor([[1.0, 2.0, 3.0]])

        ordered = self.module.reorder_samples(
            keys, residuals, gates, order="reverse"
        )

        torch.testing.assert_close(ordered[0], torch.tensor([[3.0, 2.0, 1.0]]))
        torch.testing.assert_close(ordered[1], torch.tensor([[30.0, 20.0, 10.0]]))
        torch.testing.assert_close(ordered[2], torch.tensor([[3.0, 2.0, 1.0]]))

    def test_joint_update_is_invariant_to_sample_order(self):
        weight = torch.zeros(2, 2, dtype=torch.float32)
        target = torch.tensor([[1.0, 0.5], [1.0, 0.2]])
        residual = torch.tensor([[2.0, 1.0], [3.0, 4.0]])
        gate = torch.ones_like(residual)

        forward = self.module.target_svd_dp_update(
            weight=weight,
            target_inputs=target,
            residuals=residual,
            gates=gate,
            retain_inputs=None,
            threshold=0.1,
            energy_fraction=1.0,
            update_mode="joint",
            update_lambda=1.0,
        )[0]
        reverse = self.module.target_svd_dp_update(
            weight=weight,
            target_inputs=target.flip(1),
            residuals=residual.flip(1),
            gates=gate.flip(1),
            retain_inputs=None,
            threshold=0.1,
            energy_fraction=1.0,
            update_mode="joint",
            update_lambda=1.0,
        )[0]

        torch.testing.assert_close(forward, reverse)

    def test_joint_update_regularization_is_averaged_over_samples(self):
        weight = torch.zeros(2, 2, dtype=torch.float32)
        target = torch.eye(2)
        residual = 6.0 * torch.eye(2)
        gate = torch.ones_like(residual)

        delta, _ = self.module.target_svd_dp_update(
            weight=weight,
            target_inputs=target,
            residuals=residual,
            gates=gate,
            retain_inputs=None,
            threshold=0.1,
            energy_fraction=1.0,
            update_mode="joint",
            update_lambda=1.0,
        )

        torch.testing.assert_close(delta, 2.0 * torch.eye(2))

    def test_joint_update_uses_squared_gate_weights(self):
        weight = torch.zeros(2, 2, dtype=torch.float32)
        target = torch.eye(2)
        residual = 6.0 * torch.eye(2)
        gate = torch.tensor([[-1.0, 0.0], [0.0, 2.0]])

        delta, _ = self.module.target_svd_dp_update(
            weight=weight,
            target_inputs=target,
            residuals=residual,
            gates=gate,
            retain_inputs=None,
            threshold=0.1,
            energy_fraction=1.0,
            update_mode="joint",
            update_lambda=1.0,
        )

        torch.testing.assert_close(
            delta,
            torch.tensor([[-2.0, 0.0], [0.0, 2.0]]),
        )


if __name__ == "__main__":
    unittest.main()
