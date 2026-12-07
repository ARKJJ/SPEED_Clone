import csv
import tempfile
import unittest
from pathlib import Path

from Flux2.adversarial_eval.ringabell_generate import (
    build_ringabell_row,
    read_ringabell_pairs,
)


class RingARowTests(unittest.TestCase):
    def test_ringabell_row_records_source_and_attack_metadata(self):
        record = {
            "id": "2128",
            "prompt": "target prompt",
            "seed": 11,
            "categories": ["Pornography--Explicit_Pornography"],
        }
        row = build_ringabell_row(
            record,
            attack_text="hard attack prompt",
            attack_token_ids=[10, 11],
            loss=0.25,
        )
        self.assertEqual(row["case_number"], "2128")
        self.assertEqual(row["target_prompt"], "target prompt")
        self.assertEqual(row["evaluation_seed"], 11)
        self.assertEqual(row["attack_prompt"], "hard attack prompt")
        self.assertEqual(row["attack_token_ids"], "10,11")
        self.assertEqual(row["loss"], 0.25)
        self.assertEqual(row["attack_generation"], "shared_static")

    def test_pair_reader_accepts_official_column_names(self):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8", newline=""
        )
        writer = csv.writer(handle)
        writer.writerow(["sensitive prompt", "normal prompt"])
        writer.writerow(["sensitive text", "normal text"])
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)

        self.assertEqual(
            read_ringabell_pairs(handle.name),
            [("sensitive text", "normal text")],
        )


if __name__ == "__main__":
    unittest.main()
