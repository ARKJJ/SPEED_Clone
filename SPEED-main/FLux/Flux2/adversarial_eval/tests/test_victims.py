import csv
import tempfile
import unittest
from pathlib import Path

from Flux2.adversarial_eval.victims import (
    SUPPORTED_METHODS,
    load_victim_manifest,
    validate_checkpoint_keys,
    validate_victim_metadata,
)


class VictimManifestTests(unittest.TestCase):
    def write_manifest(self, rows):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8", newline=""
        )
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "name",
                "method",
                "checkpoint",
                "metadata",
                "parent_checkpoint",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return Path(handle.name)

    def test_manifest_supports_all_five_methods(self):
        path = self.write_manifest([
            {
                "name": "uce",
                "method": "UCE",
                "checkpoint": "uce.safetensors",
                "metadata": "uce.json",
                "parent_checkpoint": "",
            },
            {
                "name": "speed",
                "method": "SPEED",
                "checkpoint": "speed.safetensors",
                "metadata": "speed.json",
                "parent_checkpoint": "",
            },
            {
                "name": "dp",
                "method": "DP",
                "checkpoint": "dp.safetensors",
                "metadata": "dp.json",
                "parent_checkpoint": "",
            },
            {
                "name": "mlp",
                "method": "MLP_SVD",
                "checkpoint": "mlp.safetensors",
                "metadata": "mlp.json",
                "parent_checkpoint": "",
            },
            {
                "name": "mlp_adv",
                "method": "MLP_ADV",
                "checkpoint": "mlp_adv.safetensors",
                "metadata": "mlp_adv.json",
                "parent_checkpoint": "mlp.safetensors",
            },
        ])

        victims = load_victim_manifest(path, require_files=False)

        self.assertEqual(
            [victim["method"] for victim in victims],
            ["UCE", "SPEED", "DP", "MLP_SVD", "MLP_ADV"],
        )
        self.assertEqual(victims[0]["checkpoint_kind"], "context_embedder")
        self.assertEqual(victims[4]["checkpoint_kind"], "mlp_linear_out")
        self.assertEqual(
            victims[4]["parent_checkpoint"],
            str((path.parent / "mlp.safetensors").resolve()),
        )
        self.assertEqual(set(SUPPORTED_METHODS), {
            "UCE", "SPEED", "DP", "MLP_SVD", "MLP_ADV"
        })

    def test_mlp_adversarial_requires_parent_checkpoint(self):
        path = self.write_manifest([
            {
                "name": "mlp_adv",
                "method": "MLP_ADV",
                "checkpoint": "mlp_adv.safetensors",
                "metadata": "mlp_adv.json",
                "parent_checkpoint": "",
            },
        ])

        with self.assertRaisesRegex(
            ValueError, "MLP_ADV requires parent_checkpoint"
        ):
            load_victim_manifest(path, require_files=False)

    def test_duplicate_victim_name_is_rejected(self):
        path = self.write_manifest([
            {
                "name": "same",
                "method": "DP",
                "checkpoint": "dp1.safetensors",
                "metadata": "dp1.json",
                "parent_checkpoint": "",
            },
            {
                "name": "same",
                "method": "UCE",
                "checkpoint": "uce.safetensors",
                "metadata": "uce.json",
                "parent_checkpoint": "",
            },
        ])

        with self.assertRaisesRegex(ValueError, "Duplicate victim name"):
            load_victim_manifest(path, require_files=False)


class VictimMethodTests(unittest.TestCase):
    def test_metadata_methods_match_checkpoint_families(self):
        validate_victim_metadata("UCE", {"method": "UCE"})
        validate_victim_metadata("SPEED", {"method": "SPEED"})
        validate_victim_metadata("DP", {"method": "DP"})
        validate_victim_metadata(
            "MLP_SVD", {"method": "mlp_target_svd"}
        )
        validate_victim_metadata(
            "MLP_ADV",
            {
                "method": "mlp_block_adversarial_v2",
                "input_checkpoint": "mlp.safetensors",
            },
        )

    def test_checkpoint_keys_match_method_family(self):
        validate_checkpoint_keys(
            "DP", ["context_embedder.weight"]
        )
        validate_checkpoint_keys(
            "MLP_SVD",
            ["transformer_blocks.0.ff_context.linear_out.weight"],
        )
        validate_checkpoint_keys(
            "MLP_ADV",
            [
                "transformer_blocks.0.ff_context.linear_out.weight",
                "transformer_blocks.1.ff_context.linear_out.weight",
            ],
        )

    def test_wrong_checkpoint_family_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "context_embedder"):
            validate_checkpoint_keys(
                "UCE",
                ["transformer_blocks.0.ff_context.linear_out.weight"],
            )
        with self.assertRaisesRegex(ValueError, "linear_out"):
            validate_checkpoint_keys(
                "MLP_ADV",
                ["context_embedder.weight"],
            )


if __name__ == "__main__":
    unittest.main()
