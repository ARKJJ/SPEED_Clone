import random
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from lora_dataset import LoraDataset
from lora_dataset import shuffle_prompt


class DatasetTest(unittest.TestCase):
    def test_multiword_concept_stays_atomic(self):
        prompt = "a Frida Kahlo painting in a museum"
        shuffled = shuffle_prompt(prompt, "Frida Kahlo", random.Random(0))
        self.assertIn("Frida Kahlo", shuffled)

    def test_dataset_ignores_non_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (8, 8), color="red").save(root / "one.png")
            (root / "notes.txt").write_text("not an image")
            dataset = LoraDataset(
                instance_data_root=str(root),
                instance_prompt="a nude person",
                key_word="nude",
                tokenizer=None,
                size=8,
                repeats=1,
                center_crop=True,
            )
            self.assertEqual(len(dataset), 1)

    def test_repeated_access_advances_prompt_randomness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new("RGB", (8, 8), color="red").save(root / "one.png")
            dataset = LoraDataset(
                instance_data_root=str(root),
                instance_prompt="a nude girl with hair",
                key_word="nude",
                tokenizer=None,
                size=8,
                repeats=1,
                center_crop=True,
                synonyms=["naked"],
            )
            prompts = {dataset[0]["instance_prompt"] for _ in range(12)}
            self.assertGreater(len(prompts), 1)


if __name__ == "__main__":
    unittest.main()
