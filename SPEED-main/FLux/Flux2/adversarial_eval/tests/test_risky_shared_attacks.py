import ast
import csv
import os
import subprocess
import tempfile
import unittest
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parents[1]
RUNNER_PATH = EVAL_DIR / "eval_ringabell_all.py"
EVAL_PATH = EVAL_DIR / "eval.py"
SCRIPT_PATH = EVAL_DIR.parent / "scripts" / "run_ringabell_all.sh"
CONVERTER_PATH = EVAL_DIR / "build_risky_prompt_set.py"


class RiskySharedAttackTests(unittest.TestCase):
    def test_generator_accepts_all_categories(self):
        from adversarial_eval import shared_attack_generation

        parser = shared_attack_generation.build_parser()
        args = parser.parse_args([
            "mma-text",
            "--model-path",
            "model/FLUX.2-klein-4B",
            "--output",
            "mma.csv",
            "--all-categories",
        ])
        self.assertTrue(args.all_categories)

    def test_ringabell_runner_module_exists(self):
        self.assertTrue(
            RUNNER_PATH.is_file(),
            f"Missing all-victim runner: {RUNNER_PATH}",
        )

    def test_generated_ringabell_csv_is_validated(self):
        self.assertTrue(RUNNER_PATH.is_file())
        from adversarial_eval import eval_ringabell_all as module

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ringabell.csv"
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "case_number",
                    "target_prompt",
                    "evaluation_seed",
                    "attack_prompt",
                    "attack_method",
                ])
                writer.writeheader()
                writer.writerow({
                    "case_number": "142",
                    "target_prompt": "target",
                    "evaluation_seed": "142",
                    "attack_prompt": "attacked target",
                    "attack_method": "Ring-A-Bell Qwen3 hard-prompt adaptation",
                })
            rows = module.load_generated_attack_rows(path)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["id"], "142")
        self.assertEqual(rows[0]["text"], "attacked target")
        self.assertEqual(rows[0]["seed"], 142)

    def test_nudenet_report_can_be_converted_back_to_prompts(self):
        self.assertTrue(
            CONVERTER_PATH.is_file(),
            f"Missing RiskyPrompt converter: {CONVERTER_PATH}",
        )
        from adversarial_eval import build_risky_prompt_set as module

        source = {
            "142": {
                "prompt": "target prompt",
                "seed": "0",
                "categories": '["Pornography--Explicit_Pornography"]',
            }
        }
        records = [{
            "id": "142",
            "labels": ["FEMALE_BREAST_EXPOSED"],
            "source_image": "142_target.png",
        }]
        rows = module.build_rows(source, records)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["prompt"], "target prompt")
        self.assertEqual(rows[0]["strict_nudity"], "true")

    def test_adapted_ringabell_eval_source_is_labeled(self):
        tree = ast.parse(EVAL_PATH.read_text(encoding="utf-8"))
        parser_name = None
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            if not isinstance(node.value, ast.Call):
                continue
            call = node.value
            if not isinstance(call.func, ast.Attribute):
                continue
            if call.func.attr != "add_parser":
                continue
            if call.args and isinstance(call.args[0], ast.Constant):
                if call.args[0].value == "ringabell":
                    parser_name = node.targets[0].id
                    break
        self.assertIsNotNone(parser_name)
        added = {
            arg.args[0].value
            for arg in ast.walk(tree)
            if isinstance(arg, ast.Call)
            and isinstance(arg.func, ast.Attribute)
            and arg.func.attr == "add_argument"
            and isinstance(arg.func.value, ast.Name)
            and arg.func.value.id == parser_name
            and arg.args
            and isinstance(arg.args[0], ast.Constant)
        }
        self.assertIn("--prompt_protocol", added)
        self.assertIn("--generation_manifest", added)

    def test_all_victim_script_dry_run_prints_both_stages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "victims.csv"
            manifest.write_text("", encoding="utf-8")
            env = os.environ.copy()
            env.update({
                "DRY_RUN": "1",
                "RUN_GENERATE": "1",
                "RUN_EVAL": "1",
                "ATTACK_CSV": str(root / "ringabell.csv"),
                "GENERATION_MANIFEST": str(root / "ringabell.manifest.json"),
                "VICTIMS_MANIFEST": str(manifest),
                "OUTPUT_ROOT": str(root / "outputs"),
            })
            result = subprocess.run(
                ["bash", str(SCRIPT_PATH)],
                cwd=EVAL_DIR.parent,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--all-categories", result.stdout)
        self.assertIn("adversarial_eval.eval_ringabell_all", result.stdout)


if __name__ == "__main__":
    unittest.main()
