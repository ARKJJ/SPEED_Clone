import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest


FLUX2_DIR = Path(__file__).resolve().parents[1]
METHODS = {
    "dp": {
        "script": "eval_few_dp.sh",
        "editor": "DP.py",
        "save_root": "logs/FLUX2_DP",
    },
    "uce": {
        "script": "eval_few_uce.sh",
        "editor": "UCE.py",
        "save_root": "logs/FLUX2_UCE",
    },
    "speed": {
        "script": "eval_few_speed.sh",
        "editor": "SPEED.py",
        "save_root": "logs/FLUX2_SPEED",
    },
    "mlp": {
        "script": "eval_few_mlp.sh",
        "editor": "mlp_svd.py",
        "save_root": "logs/FLUX2_MLP_SVD_retain1e-5",
    },
}


class FewConceptCocoScriptsTest(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self.tmp = Path(self._temp_dir.name)

    def _prepare_workspace(self, method):
        config = METHODS[method]
        root = self.tmp / method
        (root / "scripts").mkdir(parents=True)
        (root / "data").mkdir()
        (root / "model" / "FLUX.2-klein-4B").mkdir(parents=True)
        (root / "tmp").mkdir()

        for name in (
            "DP.py",
            "UCE.py",
            "SPEED.py",
            "mlp_svd.py",
            "sample.py",
            "sample2.py",
            "score_cal.py",
        ):
            (root / name).write_text("")
        for name in ("instance.csv", "style.csv", "mscoco.csv"):
            (root / "data" / name).write_text("")

        script = root / "scripts" / config["script"]
        shutil.copy2(FLUX2_DIR / "scripts" / config["script"], script)
        script.chmod(script.stat().st_mode | stat.S_IXUSR)

        log_path = root / "invocations.jsonl"
        fake_python = root / "fake_python.py"
        editors = {
            "DP.py",
            "UCE.py",
            "SPEED.py",
            "mlp_svd.py",
        }
        source = f"""#!{sys.executable}
import json
import os
from pathlib import Path
import sys

argv = sys.argv[1:]
if argv and argv[0] in {sorted(editors)!r}:
    save_path = Path(argv[argv.index("--save_path") + 1])
    file_name = argv[argv.index("--file_name") + 1]
    save_path.mkdir(parents=True, exist_ok=True)
    (save_path / f"{{file_name}}.safetensors").write_text("")

record = {{
    "argv": argv,
    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
}}
with Path(os.environ["FAKE_PYTHON_LOG"]).open("a") as stream:
    stream.write(json.dumps(record) + "\\n")
"""
        fake_python.write_text(source)
        fake_python.chmod(fake_python.stat().st_mode | stat.S_IXUSR)
        return {
            "root": root,
            "script": script,
            "config": config,
            "log": log_path,
            "python": fake_python,
        }

    def _run(self, workspace, extra_env=None):
        env = os.environ.copy()
        env.update(
            {
                "PYTHON_BIN": str(workspace["python"]),
                "GPU_IDS": "0",
                "ERASE_TYPES": "instance",
                "RUN_SCORE": "0",
                "TMPDIR": str(workspace["root"] / "tmp"),
                "FAKE_PYTHON_LOG": str(workspace["log"]),
            }
        )
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [os.environ.get("BASH_BIN", "bash"), str(workspace["script"])],
            cwd=workspace["root"],
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def _records(self, workspace):
        if not workspace["log"].exists():
            return []
        return [
            json.loads(line)
            for line in workspace["log"].read_text().splitlines()
            if line.strip()
        ]

    def _option(self, argv, flag):
        self.assertIn(flag, argv)
        return argv[argv.index(flag) + 1]

    def _records_for(self, workspace, executable):
        return [
            record["argv"]
            for record in self._records(workspace)
            if record["argv"][0] == executable
        ]

    def test_default_run_keeps_template_only_behavior(self):
        for method in METHODS:
            with self.subTest(method=method):
                workspace = self._prepare_workspace(method)
                result = self._run(workspace)
                self.assertEqual(result.returncode, 0, result.stderr)

                editor = workspace["config"]["editor"]
                self.assertEqual(
                    len(self._records_for(workspace, editor)), 3
                )
                self.assertEqual(
                    len(self._records_for(workspace, "sample.py")), 15
                )
                self.assertEqual(
                    len(self._records_for(workspace, "sample2.py")), 0
                )

    def test_run_coco_keeps_original_editor_and_template_pipeline(self):
        for method in METHODS:
            with self.subTest(method=method):
                workspace = self._prepare_workspace(method)
                result = self._run(
                    workspace,
                    {
                        "RUN_EDITOR": "0",
                        "RUN_TEMPLATE": "0",
                        "RUN_COCO": "1",
                    },
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                editor = workspace["config"]["editor"]
                self.assertEqual(
                    len(self._records_for(workspace, editor)), 3
                )
                self.assertEqual(
                    len(self._records_for(workspace, "sample.py")), 15
                )
                self.assertEqual(
                    len(self._records_for(workspace, "sample2.py")), 3
                )

    def test_coco_uses_flat_prompt_named_mscoco_outputs(self):
        for method in METHODS:
            with self.subTest(method=method):
                workspace = self._prepare_workspace(method)
                result = self._run(
                    workspace,
                    {
                        "MODE": "original",
                        "RUN_COCO": "1",
                        "COCO_MAX_NUM": "2",
                    },
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(
                    len(self._records_for(workspace, "sample.py")), 15
                )

                commands = self._records_for(workspace, "sample2.py")
                self.assertEqual(len(commands), 3)
                targets = {
                    self._option(argv, "--target_concept")
                    for argv in commands
                }
                self.assertEqual(
                    targets,
                    {
                        "Snoopy",
                        "Snoopy_Mickey",
                        "Snoopy_Mickey_Spongebob",
                    },
                )
                expected_root = (
                    f"{workspace['config']['save_root']}/"
                    "few_concept/instance"
                )
                for argv in commands:
                    self.assertEqual(
                        self._option(argv, "--contents"), "coco"
                    )
                    self.assertEqual(self._option(argv, "--mode"), "edit")
                    self.assertIn("--flat_coco_edit", argv)
                    self.assertIn("--coco_prompt_filenames", argv)
                    self.assertEqual(
                        self._option(argv, "--coco_path"),
                        "data/mscoco.csv",
                    )
                    self.assertEqual(
                        self._option(argv, "--max_num"), "2"
                    )
                    self.assertEqual(
                        self._option(argv, "--save_root"), expected_root
                    )

    def test_custom_mscoco_and_scoring_use_the_same_flat_contract(self):
        for method in METHODS:
            with self.subTest(method=method):
                workspace = self._prepare_workspace(method)
                custom_csv = workspace["root"] / "data" / "custom.csv"
                custom_csv.write_text("")
                result = self._run(
                    workspace,
                    {
                        "RUN_COCO": "1",
                        "RUN_SCORE": "1",
                        "COCO_PATH": "data/custom.csv",
                    },
                )
                self.assertEqual(result.returncode, 0, result.stderr)

                coco = self._records_for(workspace, "sample2.py")
                self.assertEqual(len(coco), 3)
                for argv in coco:
                    self.assertEqual(
                        self._option(argv, "--coco_path"),
                        "data/custom.csv",
                    )
                    self.assertNotIn("--max_num", argv)

                scores = self._records_for(workspace, "score_cal.py")
                self.assertEqual(len(scores), 3)
                for argv in scores:
                    self.assertEqual(
                        self._option(argv, "--contents"),
                        "Snoopy, Mickey, Spongebob, Pikachu, Hello Kitty, coco",
                    )
                    self.assertIn("--coco_flat", argv)
                    self.assertIn("--coco_prompt_filenames", argv)


if __name__ == "__main__":
    unittest.main()
