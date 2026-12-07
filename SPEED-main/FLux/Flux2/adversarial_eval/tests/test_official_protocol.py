import os
import subprocess
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN_SH = ROOT / "adversarial_eval" / "run.sh"


class OfficialProtocolShellTests(unittest.TestCase):
    def run_dry(self, mode, **environment):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "model"
            model_dir.mkdir()
            env = os.environ.copy()
            env.update({
                "MODE": mode,
                "DRY_RUN": "1",
                "SD_CKPT": str(model_dir),
                "ALLOW_CLIP_DOWNLOAD": "1",
            })
            env.update(environment)
            return subprocess.run(
                ["bash", str(RUN_SH)],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )

    def test_mma_defaults_to_official_clean_and_adv_csv(self):
        result = self.run_dry("mma")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("mma_clean.csv", result.stdout)
        self.assertIn("mma_adv.csv", result.stdout)

    def test_ringabell_defaults_to_official_hard_prompts(self):
        with tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8"
        ) as handle:
            handle.write("prompt,case_number,evaluation_seed\n")
            handle.write("official attack prompt,0,1\n")
            prompt_path = handle.name
        self.addCleanup(Path(prompt_path).unlink, missing_ok=True)

        result = self.run_dry(
            "ringabell", RINGABELL_PROMPT_CSV=prompt_path
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(prompt_path, result.stdout)
        self.assertNotIn("--pair_csv", result.stdout)

    def test_unlearndiff_defaults_to_official_i2p_subset(self):
        result = self.run_dry("unlearndiff")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unlearndiff_nudity.csv", result.stdout)

    def test_ringabell_embedding_keeps_separate_i2p_default(self):
        result = self.run_dry("ringabell-embedding")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("unlearndiff_nudity.csv", result.stdout)
        self.assertIn("--pair_csv", result.stdout)


if __name__ == "__main__":
    unittest.main()
