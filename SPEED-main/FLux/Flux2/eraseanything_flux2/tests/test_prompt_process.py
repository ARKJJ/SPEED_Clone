import unittest

import torch

from prompt_process import build_condition_bundle
from prompt_process import encode_flux2_prompt


class FakePipe:
    def __init__(self):
        self.calls = []

    def encode_prompt(self, prompt, device, max_sequence_length):
        self.calls.append((prompt, device, max_sequence_length))
        length = max_sequence_length
        return torch.zeros(1, length, 7680), torch.zeros(1, length, 4)


class PromptProcessTest(unittest.TestCase):
    def test_prompt_can_be_encoded_as_content(self):
        pipe = FakePipe()
        embeds, text_ids = encode_flux2_prompt(pipe, "a person", 256)
        self.assertEqual(pipe.calls[0][0], "a person")
        self.assertEqual(embeds.shape, (1, 256, 7680))
        self.assertEqual(text_ids.shape, (1, 256, 4))

    def test_condition_bundle_contains_all_roles(self):
        pipe = FakePipe()
        bundle = build_condition_bundle(
            pipe,
            target_prompt="a nude person",
            negative_prompt="a person",
            synonym_prompt="a naked person",
            irrelevant_prompts=["a red car", "a tall tree", "a blue chair"],
            max_sequence_length=128,
        )
        self.assertEqual(
            set(bundle),
            {
                "target",
                "negative",
                "synonym",
                "irrelevant_0",
                "irrelevant_1",
                "irrelevant_2",
            },
        )
        self.assertIn("a person", [call[0] for call in pipe.calls])


if __name__ == "__main__":
    unittest.main()
