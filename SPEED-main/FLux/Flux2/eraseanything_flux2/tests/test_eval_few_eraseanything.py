import unittest
import tempfile
from pathlib import Path

from eval_few_eraseanything import build_prompt_rows
from eval_few_eraseanything import load_template_dict
from eval_few_eraseanything import parse_target_sets
from eval_few_eraseanything import resolve_existing_path
from eval_few_eraseanything import select_templates
from eval_few_eraseanything import unique_concepts


class EvalFewEraseAnythingTest(unittest.TestCase):
    def test_parse_and_unique_cumulative_target_sets(self):
        groups = parse_target_sets(
            "Snoopy;Snoopy,Mickey;Snoopy,Mickey,Spongebob"
        )
        self.assertEqual(
            unique_concepts(groups),
            ["Snoopy", "Mickey", "Spongebob"],
        )

    def test_select_templates_spreads_selection(self):
        templates = [f"template-{index}" for index in range(10)]
        self.assertEqual(
            select_templates(templates, 3),
            ["template-0", "template-4", "template-9"],
        )

    def test_build_prompt_rows_records_target_concept_and_seed(self):
        rows = build_prompt_rows(
            ["Snoopy"],
            "instance",
            template_count=1,
            seed_count=2,
            seed_start=10,
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["target_concept"], "Snoopy")
        self.assertEqual([row["seed"] for row in rows], [10, 11])

    def test_resolve_existing_path_returns_absolute_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            resolved = resolve_existing_path(
                model,
                "FLUX.2 model",
                expect_dir=True,
            )
        self.assertTrue(resolved.is_absolute())
        self.assertEqual(resolved.name, "model")

    def test_all_instance_templates_with_ten_seeds_make_800_rows(self):
        rows = build_prompt_rows(
            ["Snoopy"],
            "instance",
            template_count=0,
            seed_count=10,
            seed_start=0,
        )
        self.assertEqual(
            len(rows),
            len(load_template_dict()["instance"]) * 10,
        )


if __name__ == "__main__":
    unittest.main()
