import csv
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


class MultiConceptScriptsTest(unittest.TestCase):
    def setUp(self):
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self.root = Path(self._temp_dir.name) / "Flux2"
        (self.root / "data").mkdir(parents=True)
        (self.root / "model" / "FLUX.2-klein-4B").mkdir(parents=True)
        (self.root / "tmp").mkdir()

        names = [f"Celebrity {index:03d}" for index in range(102)]
        self.retain_names = names[100:]
        self.target_names = {
            "10_celebrity": names[:10],
            "50_celebrity": names[:50],
            "100_celebrity": names[:100],
        }
        self._write_csv(
            self.root / "data" / "10_celebrity.csv",
            self.target_names["10_celebrity"],
        )
        self._write_csv(
            self.root / "data" / "50_celebrity.csv",
            self.target_names["50_celebrity"],
        )
        self._write_csv(
            self.root / "data" / "100_celebrity.csv",
            self.target_names["100_celebrity"],
        )
        self._write_headerless_retain_csv(
            self.root / "data" / "retain_celebrity.csv",
            self.retain_names,
        )

        self.log_path = self.root / "invocations.jsonl"
        self.capture_dir = self.root / "captured"
        self.capture_dir.mkdir()
        self.fake_python = self.root / "fake_python.py"
        self._write_fake_python()

    def _write_csv(self, path, concepts):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "type", "text", "concept", "seed"])
            for index, concept in enumerate(concepts, start=1):
                writer.writerow(
                    [index, "erase", f"photo of {concept}", concept, index]
                )

    def _write_headerless_retain_csv(self, path, concepts):
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            for index, concept in enumerate(concepts, start=1):
                writer.writerow(
                    [index, "retain", f"photo of {concept}", concept, 100 + index]
                )

    def _write_fake_python(self):
        source = f"""#!{sys.executable}
import json
import os
from pathlib import Path
import shutil
import sys

python = {sys.executable!r}
if len(sys.argv) > 1 and sys.argv[1] == "-":
    os.execv(python, [python] + sys.argv[1:])

log_path = Path(os.environ["FAKE_PYTHON_LOG"])
record_index = (
    len(log_path.read_text().splitlines()) if log_path.exists() else 0
)
record = {{"argv": sys.argv[1:], "captured": {{}}}}
for flag in ("--retain_path", "--dataset_path"):
    if flag not in record["argv"]:
        continue
    source = Path(record["argv"][record["argv"].index(flag) + 1])
    destination = (
        Path(os.environ["FAKE_PYTHON_CAPTURE"])
        / f"{{record_index:04d}}_{{flag[2:]}}.csv"
    )
    shutil.copy2(source, destination)
    record["captured"][flag] = str(destination)

with log_path.open("a") as stream:
    stream.write(json.dumps(record) + "\\n")
"""
        self.fake_python.write_text(source)
        self.fake_python.chmod(
            self.fake_python.stat().st_mode
            | stat.S_IXUSR
            | stat.S_IXGRP
            | stat.S_IXOTH
        )

    def _install_script(self, method):
        source = FLUX2_DIR / "scripts" / f"eval_multi_{method}.sh"
        self.assertTrue(
            source.is_file(),
            f"Missing multi-concept script: {source}",
        )
        scripts_dir = self.root / "scripts"
        scripts_dir.mkdir(exist_ok=True)
        destination = scripts_dir / source.name
        shutil.copy2(source, destination)
        destination.chmod(destination.stat().st_mode | stat.S_IXUSR)

        editor = "UCE.py" if method == "uce" else "DP.py"
        (self.root / editor).write_text("")
        (self.root / "sample2.py").write_text("")
        return destination

    def _run_script(self, script, extra_env=None):
        env = os.environ.copy()
        env.update(
            {
                "PYTHON_BIN": str(self.fake_python),
                "GPU_IDS": "0",
                "RUN_SCORE": "0",
                "TMPDIR": str(self.root / "tmp"),
                "FAKE_PYTHON_LOG": str(self.log_path),
                "FAKE_PYTHON_CAPTURE": str(self.capture_dir),
            }
        )
        if extra_env:
            env.update(extra_env)
        return subprocess.run(
            [str(script)],
            cwd=self.root,
            env=env,
            text=True,
            capture_output=True,
            check=False,
        )

    def _records(self):
        return [
            json.loads(line)
            for line in self.log_path.read_text().splitlines()
            if line.strip()
        ]

    def _option(self, argv, flag):
        return argv[argv.index(flag) + 1]

    def _read_dict_rows(self, path):
        with path.open(newline="", encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    def test_uce_runs_nested_celebrity_pipeline_and_merges_retain_rows(self):
        self._assert_method_pipeline("uce")

    def test_dp_runs_nested_celebrity_pipeline_and_merges_retain_rows(self):
        self._assert_method_pipeline("dp")

    def _assert_method_pipeline(self, method):
        script = self._install_script(method)
        result = self._run_script(script)
        self.assertEqual(result.returncode, 0, result.stderr)

        records = self._records()
        editors = [
            record
            for record in records
            if record["argv"][0] == ("UCE.py" if method == "uce" else "DP.py")
        ]
        samplers = [
            record for record in records if record["argv"][0] == "sample2.py"
        ]
        self.assertEqual(len(editors), 3)
        self.assertEqual(len(samplers), 3)

        for editor in editors:
            argv = editor["argv"]
            tier = next(
                tier
                for tier in self.target_names
                if self._option(argv, "--file_name").startswith(tier)
            )
            self.assertEqual(
                self._option(argv, "--target_concepts"),
                ";".join(self.target_names[tier]),
            )
            self.assertEqual(self._option(argv, "--anchor_concepts"), "person")
            self.assertEqual(self._option(argv, "--heads"), "concept")
            self.assertEqual(self._option(argv, "--concept_type"), "object")
            self.assertEqual(self._option(argv, "--expand_prompts"), "false")
            retain_rows = self._read_dict_rows(
                Path(editor["captured"]["--retain_path"])
            )
            self.assertEqual(
                [row["concept"] for row in retain_rows], self.retain_names
            )

            if method == "uce":
                self.assertEqual(self._option(argv, "--erase_scale"), "10")
                self.assertEqual(self._option(argv, "--preserve_scale"), "1")
                self.assertEqual(self._option(argv, "--lamb"), "0.1")
            else:
                self.assertEqual(self._option(argv, "--replace_indices"), "all")
                self.assertEqual(
                    self._option(argv, "--retain_token_scope"), "all"
                )

        for sampler in samplers:
            argv = sampler["argv"]
            tier = self._option(argv, "--erase_type")
            self.assertIn(tier, self.target_names)
            self.assertEqual(self._option(argv, "--target_concept"), tier)
            contents = [
                value.strip()
                for value in self._option(argv, "--contents").split(",")
            ]
            self.assertEqual(contents, ["erase", "retain"])
            self.assertEqual(self._option(argv, "--mode"), "edit")
            self.assertTrue(
                self._option(argv, "--edit_ckpt").endswith(
                    f"{tier}_to_person_{method.upper()}"
                )
                or ".safetensors" in self._option(argv, "--edit_ckpt")
            )
            rows = self._read_dict_rows(
                Path(sampler["captured"]["--dataset_path"])
            )
            self.assertEqual(
                sum(row["type"] == "erase" for row in rows),
                len(self.target_names[tier]),
            )
            self.assertEqual(
                sum(row["type"] == "retain" for row in rows),
                len(self.retain_names),
            )

    def test_scripts_reject_non_nested_celebrity_csvs(self):
        names = [f"Celebrity {index:03d}" for index in range(101)]
        self._write_csv(
            self.root / "data" / "10_celebrity.csv", names[:10]
        )
        self._write_csv(
            self.root / "data" / "50_celebrity.csv", names[1:51]
        )
        self._write_csv(
            self.root / "data" / "100_celebrity.csv", names[:100]
        )

        for method in ("uce", "dp"):
            script = self._install_script(method)
            result = self._run_script(script)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("not nested", result.stderr)
        self.assertFalse(self.log_path.exists())


if __name__ == "__main__":
    unittest.main()
