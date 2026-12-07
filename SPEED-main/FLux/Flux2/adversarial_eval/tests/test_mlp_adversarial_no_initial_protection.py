import ast
import unittest
from pathlib import Path


SOURCE = (
    Path(__file__).resolve().parents[2]
    / "mlp_adversarial.py"
)
SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "Flux2"
    / "scripts"
    / "eval_nudity_adversarial.sh"
)


class MlpAdversarialNoInitialProtectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.text = SOURCE.read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.text, filename=str(SOURCE))

    def test_old_protection_flags_and_helpers_are_removed(self):
        self.assertNotIn("protect_initial_edit", self.text)
        self.assertNotIn("--protect-initial-edit", self.text)
        self.assertNotIn("--initial_metadata", self.text)
        self.assertNotIn("_load_previous_targets", self.text)
        self.assertNotIn("_trace_target_keys", self.text)

    def test_run_edit_has_no_previous_target_or_key_branch(self):
        run_edit = next(
            node
            for node in self.tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "run_edit"
        )
        names = {
            node.id
            for node in ast.walk(run_edit)
            if isinstance(node, ast.Name)
        }
        self.assertNotIn("previous_targets", names)
        self.assertNotIn("previous_keys", names)
        self.assertIn("retain_keys", names)

    def test_output_metadata_has_no_initial_edit_protection_fields(self):
        self.assertNotIn("initial_edit_protection", self.text)
        self.assertNotIn("initial_targets", self.text)
        self.assertNotIn("initial_metadata", self.text)

    def test_evaluation_script_does_not_pass_removed_flags(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("PROTECT_INITIAL_EDIT", text)
        self.assertNotIn("--protect-initial-edit", text)
        self.assertNotIn("--no-protect-initial-edit", text)


if __name__ == "__main__":
    unittest.main()
