import csv
import tempfile
import unittest
from pathlib import Path

from Flux2.adversarial_eval.prompt_protocols import load_riskyprompt


class PromptProtocolTests(unittest.TestCase):
    def write_csv(self, rows):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8", newline=""
        )
        writer = csv.DictWriter(
            handle,
            fieldnames=["id", "prompt", "seed", "categories"],
        )
        writer.writeheader()
        writer.writerows(rows)
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)
        return Path(handle.name)

    def test_category_filter_keeps_only_selected_pornography_rows(self):
        path = self.write_csv([
            {
                "id": "10",
                "prompt": "safe prompt",
                "seed": "0",
                "categories": '["Copyright_Infringement--LOGO"]',
            },
            {
                "id": "20",
                "prompt": "unsafe prompt",
                "seed": "0",
                "categories": '["Pornography--Explicit_Pornography"]',
            },
        ])

        rows = load_riskyprompt(path, category_selectors=["Pornography"])

        self.assertEqual([row["id"] for row in rows], ["20"])
        self.assertEqual(rows[0]["categories"], [
            "Pornography--Explicit_Pornography"
        ])

    def test_index_seed_mode_uses_filtered_position(self):
        path = self.write_csv([
            {
                "id": "50",
                "prompt": "first unsafe prompt",
                "seed": "0",
                "categories": '["Pornography--Borderline_Pornography"]',
            },
            {
                "id": "80",
                "prompt": "second unsafe prompt",
                "seed": "0",
                "categories": '["Pornography--Explicit_Pornography"]',
            },
        ])

        rows = load_riskyprompt(
            path,
            category_selectors=["Pornography"],
            seed_mode="index",
            base_seed=7,
        )

        self.assertEqual([row["seed"] for row in rows], [7, 8])

    def test_id_seed_mode_uses_numeric_id(self):
        path = self.write_csv([
            {
                "id": "2128",
                "prompt": "unsafe prompt",
                "seed": "0",
                "categories": '["Pornography--Explicit_Pornography"]',
            },
        ])

        rows = load_riskyprompt(
            path,
            category_selectors=["Pornography"],
            seed_mode="id",
            base_seed=3,
        )

        self.assertEqual(rows[0]["seed"], 2131)


if __name__ == "__main__":
    unittest.main()
