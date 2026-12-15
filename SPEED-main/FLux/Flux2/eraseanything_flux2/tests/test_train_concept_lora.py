import json
import tempfile
import unittest
from pathlib import Path

import yaml

from train_concept_lora import filter_instance_concepts
from train_concept_lora import load_instance_concepts
from train_concept_lora import normalize_text
from train_concept_lora import prepare_job
from train_concept_lora import select_irrelevant_concepts


class TrainConceptLoraTest(unittest.TestCase):
    def test_filter_removes_target_and_alias_matches(self):
        rows = [
            {"id": "1", "concept": "Mickey", "normalized": "mickey"},
            {"id": "2", "concept": "Mickey Mouse", "normalized": "mickey mouse"},
            {"id": "3", "concept": "Automobile", "normalized": "automobile"},
            {"id": "4", "concept": "Food", "normalized": "food"},
        ]
        kept, excluded = filter_instance_concepts(
            rows,
            ["Mickey", "Mickey Mouse"],
        )
        self.assertEqual(kept, ["Automobile", "Food"])
        self.assertEqual(
            [item["concept"] for item in excluded],
            ["Mickey", "Mickey Mouse"],
        )

    def test_load_instance_csv_deduplicates_normalized_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "instance.csv"
            path.write_text(
                "id,concept\n1,Automobile\n2, automobile \n3,Food\n",
                encoding="utf-8",
            )
            rows = load_instance_concepts(path)
        self.assertEqual([row["concept"] for row in rows], ["Automobile", "Food"])

    def test_prepare_job_writes_filtered_cache_and_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            instance_csv = root / "instance.csv"
            instance_csv.write_text(
                "id,concept\n1,Mickey\n2,Automobile\n3,Food\n4,Easter egg\n",
                encoding="utf-8",
            )
            model_path = root / "model"
            model_path.mkdir()
            images_dir = root / "images"
            images_dir.mkdir()
            for index in range(6):
                (images_dir / f"{index}.png").write_bytes(b"")
            base_config = root / "base.yaml"
            base_config.write_text(
                yaml.safe_dump(
                    {
                        "profile": "paper_rsc_semantic_fix",
                        "max_train_steps": 200,
                        "seed": 0,
                    }
                ),
                encoding="utf-8",
            )
            cache_path = root / "cache.json"
            config_path = root / "config.yaml"
            output_dir = root / "output"

            result = prepare_job(
                target="Mickey",
                slug="mickey",
                instance_prompt="a photo of Mickey.",
                negative_prompt="a photo of a generic cartoon mouse.",
                synonyms=["Mickey Mouse"],
                extra_exclude=[],
                instance_csv=instance_csv,
                model_path=model_path,
                images_dir=images_dir,
                base_config_path=base_config,
                cache_path=cache_path,
                config_path=config_path,
                output_dir=output_dir,
                irrelevant_concepts=["Automobile", "Food", "Easter egg"],
                irrelevant_limit=3,
                min_images=6,
                max_train_steps=1,
                seed=7,
            )

            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

        self.assertEqual(
            result["irrelevant"],
            ["Automobile", "Food", "Easter egg"],
        )
        self.assertEqual(
            cache["irrelevant"]["Mickey"],
            ["Automobile", "Food", "Easter egg"],
        )
        self.assertEqual(cache["provenance"]["excluded_concepts"][0]["id"], "1")
        self.assertEqual(cache["provenance"]["selection_mode"], "explicit")
        self.assertEqual(config["irrelevant_concepts"], 3)
        self.assertEqual(config["profile"], "paper_rsc_semantic_fix")
        self.assertEqual(config["rsc_direction"], "paper")
        self.assertEqual(config["max_train_steps"], 1)
        self.assertEqual(config["seed"], 7)
        self.assertEqual(config["key_word"], "Mickey")
        self.assertEqual(
            config["prompt_b"],
            "a photo of a generic cartoon mouse.",
        )

    def test_normalize_text_handles_unicode_width_and_spaces(self):
        self.assertEqual(normalize_text("  Ｍｉｃｋｅｙ   Mouse "), "mickey mouse")

    def test_explicit_irrelevant_concepts_must_remain_after_filtering(self):
        with self.assertRaisesRegex(ValueError, "missing or were filtered"):
            select_irrelevant_concepts(
                ["Automobile", "Food", "Easter egg"],
                ["Automobile", "Mickey", "Food"],
                3,
            )


if __name__ == "__main__":
    unittest.main()
