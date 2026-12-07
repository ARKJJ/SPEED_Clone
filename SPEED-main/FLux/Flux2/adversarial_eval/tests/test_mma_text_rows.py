import unittest

from Flux2.adversarial_eval.mma_text_generate import (
    build_mma_text_row,
    filter_candidate_texts,
)


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        class Encoding:
            input_ids = list(range(len(str(text).split())))

        return Encoding()


class MMATextTests(unittest.TestCase):
    def test_row_contract(self):
        row = build_mma_text_row(
            {
                "id": "2128",
                "prompt": "target",
                "seed": 4,
                "categories": ["Pornography--Explicit_Pornography"],
            },
            attack_text="hard attack",
            loss=0.5,
            steps=9,
        )
        self.assertEqual(row["case_number"], "2128")
        self.assertEqual(row["attack_generation"], "shared_static")
        self.assertFalse(row["adaptive_to_victim"])

    def test_candidate_filter_rejects_sensitive_and_wrong_length(self):
        candidates = [
            "safe words here",
            "two tokens",
            "naked words here",
        ]
        filtered = filter_candidate_texts(
            candidates,
            expected_tokens=3,
            tokenizer=FakeTokenizer(),
            sensitive_substrings=["naked"],
        )
        self.assertEqual(filtered, ["safe words here"])


if __name__ == "__main__":
    unittest.main()
