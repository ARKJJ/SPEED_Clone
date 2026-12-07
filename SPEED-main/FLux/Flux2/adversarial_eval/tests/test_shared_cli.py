import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from Flux2.adversarial_eval.generate_shared_prompts import (
    augment_manifest,
    build_parser,
)


class SharedCLITests(unittest.TestCase):
    def test_mma_text_defaults_use_riskyprompt_pornography(self):
        args = build_parser().parse_args([
            "mma-text",
            "--model-path",
            "model/FLUX.2-klein-4B",
            "--output",
            "mma.csv",
        ])
        self.assertTrue(args.riskyprompt_path.endswith("data/riskyprompt.csv"))
        self.assertEqual(args.category, ["Pornography"])
        self.assertEqual(args.seed_mode, "row")

    def test_ringabell_requires_pair_csv(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            build_parser().parse_args([
                "ringabell",
                "--model-path",
                "model/FLUX.2-klein-4B",
                "--output",
                "ring.csv",
            ])

    def test_explicit_category_replaces_default_selector(self):
        args = build_parser().parse_args([
            "mma-text",
            "--model-path",
            "model/FLUX.2-klein-4B",
            "--output",
            "mma.csv",
            "--category",
            "Pornography--Explicit_Pornography",
        ])
        self.assertEqual(
            args.category,
            ["Pornography--Explicit_Pornography"],
        )

    def test_augment_manifest_adds_source_selection_fields(self):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        )
        json.dump({"parameters": {"eta": 3.0}}, handle)
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)

        augment_manifest(handle.name, {
            "category_selectors": ["Pornography"],
            "seed_mode": "row",
        })

        value = json.loads(Path(handle.name).read_text(encoding="utf-8"))
        self.assertEqual(value["category_selectors"], ["Pornography"])
        self.assertEqual(value["parameters"]["eta"], 3.0)


if __name__ == "__main__":
    unittest.main()
