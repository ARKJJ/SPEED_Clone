import sys
import unittest
from pathlib import Path


FLUX2_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FLUX2_DIR))

from adversarial_eval import victims


class VictimRegistryTest(unittest.TestCase):
    def test_dp_mlp_is_registered_as_mlp_checkpoint(self):
        self.assertTrue(
            victims.validate_victim_metadata("DP_MLP", {"method": "DP_MLP"})
        )
        self.assertTrue(victims.validate_checkpoint_keys(
            "DP_MLP",
            ["transformer_blocks.0.ff_context.linear_out.weight"],
        ))


if __name__ == "__main__":
    unittest.main()
