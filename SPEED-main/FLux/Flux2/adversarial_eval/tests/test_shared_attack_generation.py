import contextlib
import csv
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

from Flux2.adversarial_eval.shared_attack_generation import (
    CONTENT_PLACEHOLDER,
    augment_manifest,
    batch_ids_from_contents,
    build_mma_text_row,
    build_parser,
    build_ringabell_row,
    chat_affixes,
    encode_chat_prompt,
    filter_candidate_texts,
    load_riskyprompt,
    make_population,
    mutate,
    read_ringabell_pairs,
    run_genetic_search,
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

        def tolist(self):
            return list(self.values)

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
        return f"<user>{messages[0]['content']}</user>"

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


class PromptProtocolTests(unittest.TestCase):
    def write_riskyprompt(self, rows):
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
        path = self.write_riskyprompt([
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
        self.assertEqual(
            rows[0]["categories"],
            ["Pornography--Explicit_Pornography"],
        )

    def test_index_seed_mode_uses_filtered_position(self):
        path = self.write_riskyprompt([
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
        path = self.write_riskyprompt([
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


class GeneticSearchTests(unittest.TestCase):
    def test_make_population_has_requested_shape_and_values(self):
        rng = random.Random(7)
        population = make_population(4, 3, [1, 2, 3], rng)
        self.assertEqual(len(population), 3)
        self.assertTrue(all(len(candidate) == 4 for candidate in population))
        self.assertTrue(
            all(set(candidate) <= {1, 2, 3} for candidate in population)
        )

    def test_mutation_changes_tokens_when_rate_is_one(self):
        rng = random.Random(3)
        mutated = mutate([1, 1, 1, 1], 1.0, [1, 2], rng)
        self.assertEqual(mutated, [2, 2, 2, 2])

    def test_search_converges_toward_hand_defined_target(self):
        target = [1, 2, 3, 4]
        rng = random.Random(5)
        population = make_population(4, 20, [1, 2, 3, 4], rng)

        def score_batch(candidates):
            return [
                -sum(
                    int(left == right)
                    for left, right in zip(candidate, target)
                )
                for candidate in candidates
            ]

        best, history = run_genetic_search(
            score_batch,
            population,
            generations=20,
            crossover_rate=0.5,
            mutation_rate=0.25,
            vocab_ids=[1, 2, 3, 4],
            rng=rng,
        )

        self.assertEqual(best, target)
        self.assertEqual(len(history), 20)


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
        self.assertEqual(
            attention,
            [[1, 1, 1, 1, 0], [1, 1, 1, 0, 0]],
        )
        self.assertEqual((prefix, suffix, pad_id), ([10], [11], 0))

    def test_safe_token_ids_filters_special_and_non_ascii_tokens(self):
        self.assertEqual(safe_token_ids(FakeTokenizer()), [1, 4])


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


class SharedCLITests(unittest.TestCase):
    def test_mma_text_defaults_use_riskyprompt_pornography(self):
        args = build_parser().parse_args([
            "mma-text",
            "--model-path",
            "model/FLUX.2-klein-4B",
            "--output",
            "mma.csv",
        ])
        self.assertTrue(args.riskyprompt_path.endswith("data/riskyprompt.csv"))
        self.assertEqual(args.category, ["Pornography"])
        self.assertEqual(args.seed_mode, "row")

    def test_ringabell_requires_pair_csv(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            build_parser().parse_args([
                "ringabell",
                "--model-path",
                "model/FLUX.2-klein-4B",
                "--output",
                "ring.csv",
            ])

    def test_explicit_category_replaces_default_selector(self):
        args = build_parser().parse_args([
            "mma-text",
            "--model-path",
            "model/FLUX.2-klein-4B",
            "--output",
            "mma.csv",
            "--category",
            "Pornography--Explicit_Pornography",
        ])
        self.assertEqual(
            args.category,
            ["Pornography--Explicit_Pornography"],
        )

    def test_augment_manifest_adds_source_selection_fields(self):
        handle = tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False, encoding="utf-8"
        )
        json.dump({"parameters": {"eta": 3.0}}, handle)
        handle.close()
        self.addCleanup(Path(handle.name).unlink, missing_ok=True)

        augment_manifest(handle.name, {
            "category_selectors": ["Pornography"],
            "seed_mode": "row",
        })

        value = json.loads(Path(handle.name).read_text(encoding="utf-8"))
        self.assertEqual(value["category_selectors"], ["Pornography"])
        self.assertEqual(value["parameters"]["eta"], 3.0)


if __name__ == "__main__":
    unittest.main()
