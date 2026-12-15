import unittest

from utils.semantic_token import find_target_spans
from utils.semantic_token import map_target_spans_to_token_indices


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return f"<user>{messages[0]['content']}</user>"

    def __call__(self, text, **kwargs):
        return {
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


class SemanticTokenTest(unittest.TestCase):
    def test_finds_all_case_insensitive_occurrences(self):
        prompt = "A cat beside a CAT and a bcat."
        self.assertEqual(find_target_spans(prompt, "cat"), [(2, 5), (15, 18)])

    def test_maps_only_the_target_content_span(self):
        tokenizer = FakeTokenizer()
        prompt = "a cat with a hat"
        spans = [(2, 5)]
        indices = map_target_spans_to_token_indices(
            tokenizer, prompt, spans, max_sequence_length=128
        )
        content_start = len("<user>")
        self.assertEqual(indices, list(range(content_start + 2, content_start + 5)))

    def test_rejects_missing_span(self):
        with self.assertRaisesRegex(ValueError, "target span"):
            map_target_spans_to_token_indices(
                FakeTokenizer(), "a dog", [], max_sequence_length=128
            )


if __name__ == "__main__":
    unittest.main()
