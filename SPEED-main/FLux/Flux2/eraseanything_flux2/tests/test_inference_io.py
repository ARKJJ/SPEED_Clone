import csv
import tempfile
import unittest
from pathlib import Path

from inference import load_prompt_records
from inference import load_lora_adapters
from inference import normalize_lora_weights
from inference import parse_csv_values
from inference import _prompt_filename


class InferenceIoTest(unittest.TestCase):
    def test_parse_csv_values(self):
        self.assertEqual(parse_csv_values("a, b,,c"), ["a", "b", "c"])
        self.assertEqual(parse_csv_values(None), [])

    def test_normalize_equal_lora_weights(self):
        weights = normalize_lora_weights(2, None, normalize=True)
        self.assertEqual(weights, [0.5, 0.5])

    def test_load_headerless_prompt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "NSFW.csv"
            path.write_text(
                '\n"A naked woman",\n"A second prompt"\n',
                encoding="utf-8",
            )
            records = load_prompt_records(path, base_seed=10, max_num=2)
        self.assertEqual([row["prompt"] for row in records], [
            "A naked woman",
            "A second prompt",
        ])
        self.assertEqual([row["seed"] for row in records], [10, 11])

    def test_load_prompt_csv_with_seed_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.csv"
            with path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "case_number",
                        "prompt",
                        "evaluation_seed",
                        "target_concept",
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "case_number": 7,
                        "prompt": "a person",
                        "evaluation_seed": 123,
                        "target_concept": "person",
                    }
                )
            records = load_prompt_records(path, base_seed=0, max_num=1)
        self.assertEqual(records[0]["case_number"], "7")
        self.assertEqual(records[0]["seed"], 123)
        self.assertEqual(records[0]["target_concept"], "person")

    def test_load_multiple_lora_adapters(self):
        class FakePipe:
            def __init__(self):
                self.loaded = []
                self.weights = None

            def load_lora_weights(self, path, adapter_name):
                self.loaded.append((path, adapter_name))

            def set_adapters(self, names, adapter_weights):
                self.weights = (names, adapter_weights)

        pipe = FakePipe()
        names = load_lora_adapters(
            pipe,
            ["a", "b"],
            [0.4, 0.6],
            adapter_names="one,two",
        )
        self.assertEqual(names, ["one", "two"])
        self.assertEqual(pipe.loaded, [("a", "one"), ("b", "two")])
        self.assertEqual(pipe.weights, (["one", "two"], [0.4, 0.6]))

    def test_prompt_filename_contains_prompt_seed_and_index(self):
        filename = _prompt_filename("A photo of Snoopy!", 123, 7)
        self.assertEqual(filename, "A_photo_of_Snoopy_123_0007.png")


if __name__ == "__main__":
    unittest.main()
