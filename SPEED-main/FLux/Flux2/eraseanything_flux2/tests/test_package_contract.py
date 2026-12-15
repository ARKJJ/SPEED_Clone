import ast
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


class PackageContractTest(unittest.TestCase):
    def test_official_config_values(self):
        config = yaml.safe_load((ROOT / "config/config.yaml").read_text())
        self.assertEqual(config["profile"], "paper_rsc_semantic_fix")
        self.assertEqual(config["rank"], 8)
        self.assertEqual(config["negative_guidance"], 1.0)
        self.assertEqual(config["temperature"], 0.07)
        self.assertEqual(config["irrelevant_concepts"], 3)
        self.assertEqual(config["learning_rate"], 1e-3)
        self.assertEqual(config["max_train_steps"], 200)
        self.assertEqual(
            config["loss_weights"],
            {"esd": 1.0, "attention": 0.001, "lora": 0.1, "rsc": 0.1},
        )
        self.assertEqual(config["rsc_direction"], "paper")

    def test_no_legacy_source_imports(self):
        forbidden = {
            "flux2_edit_utils",
            "mlp_svd",
            "mlp_adversarial",
            "sample2",
            "adversarial_eval.victims",
        }
        for path in ROOT.rglob("*.py"):
            tree = ast.parse(path.read_text())
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)
            self.assertFalse(
                forbidden.intersection(imported),
                msg=f"{path} imports forbidden module(s)",
            )


if __name__ == "__main__":
    unittest.main()
