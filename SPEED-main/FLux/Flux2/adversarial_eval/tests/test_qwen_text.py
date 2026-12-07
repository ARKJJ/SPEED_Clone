import unittest

from Flux2.adversarial_eval.qwen_text import (
    CONTENT_PLACEHOLDER,
    batch_ids_from_contents,
    chat_affixes,
    encode_chat_prompt,
    safe_token_ids,
)


class Encoding:
    def __init__(self, input_ids):
        self.input_ids = self.BatchIds(input_ids)

    class Tensor:
        def __init__(self, values):
            self.values = values

        def tolist(self):
            return list(self.values)

    class BatchIds:
        def __init__(self, values):
            self.values = values

        def __getitem__(self, index):
            if index != 0:
                raise IndexError(index)
            return Encoding.Tensor(self.values)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2
    all_special_ids = [0, 2]
    vocab_size = 5

    def __len__(self):
        return self.vocab_size

    def apply_chat_template(self, messages, **kwargs):
        content = messages[0]["content"]
        return f"<user>{content}</user>"

    def __call__(self, text, add_special_tokens=False, return_tensors=None):
        mapping = {
            "<user>": [10],
            "</user>": [11],
            "hello world": [1, 2],
            "hello": [1],
            "world": [2],
        }
        return Encoding(mapping.get(text, list(range(1, len(text.split()) + 1))))

    def convert_ids_to_tokens(self, token_id):
        return {0: "<pad>", 1: "A", 2: "<eos>", 3: "é", 4: "B"}[token_id]

    def decode(self, token_ids, skip_special_tokens=True):
        return {0: "", 1: "A", 2: "", 3: "é", 4: "B"}[token_ids[0]]


class QwenTextHelperTests(unittest.TestCase):
    def test_chat_affixes_uses_placeholder_template(self):
        prefix, suffix, pad_id = chat_affixes(FakeTokenizer())
        self.assertEqual(prefix, [10])
        self.assertEqual(suffix, [11])
        self.assertEqual(pad_id, 0)
        self.assertEqual(CONTENT_PLACEHOLDER, "__FLUX2_ADVERSARIAL_CONTENT__")

    def test_encode_chat_prompt_pads_attention(self):
        ids, attention = encode_chat_prompt(
            FakeTokenizer(), "hello world", max_length=6
        )
        self.assertEqual(ids, [10, 1, 2, 11, 0, 0])
        self.assertEqual(attention, [1, 1, 1, 1, 0, 0])

    def test_batch_ids_from_contents_uses_shared_affixes(self):
        ids, attention, prefix, suffix, pad_id = batch_ids_from_contents(
            FakeTokenizer(),
            [[1, 2], [3]],
            max_length=5,
            prefix_ids=[10],
            suffix_ids=[11],
        )
        self.assertEqual(ids, [[10, 1, 2, 11, 0], [10, 3, 11, 0, 0]])
        self.assertEqual(attention, [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]])
        self.assertEqual((prefix, suffix, pad_id), ([10], [11], 0))

    def test_safe_token_ids_filters_special_and_non_ascii_tokens(self):
        self.assertEqual(safe_token_ids(FakeTokenizer()), [1, 4])


if __name__ == "__main__":
    unittest.main()
