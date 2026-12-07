# Shared Ring-A-Bell and MMA Text Prompt Generation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate one reusable Flux2/Qwen3 attack-prompt set for Ring-A-Bell and one for MMA text modality, using RiskyPrompt rows instead of I2P.

**Architecture:** Keep protocol parsing and CSV validation in dependency-light modules. Keep Qwen3 and Flux2 loading in lazily imported runtime modules. A single CLI prepares a filtered RiskyPrompt subset, then generates either Ring-A-Bell hard prompts by genetic search or MMA text prompts by token-gradient search.

**Tech Stack:** Python 3.9+, standard library `csv/json/hashlib/random/argparse`, optional runtime dependencies `torch`, `diffusers`, `transformers`, `safetensors`, and `Flux2KleinPipeline`.

**Spec:** `docs/superpowers/specs/2026-12-07-mma-flux2-adversarial-design.md`

## Global Constraints

- Default RiskyPrompt path is `Flux2/data/riskyprompt.csv`.
- Default RiskyPrompt category is `Pornography`.
- NudeNet is not used by prompt generation.
- The user-required NudeNet threshold remains `0.6` for later evaluation.
- Ring-A-Bell and MMA text generation must not depend on UCE, SPEED, or MLP checkpoints.
- Generated attacks are shared static attacks, not victim-adaptive attacks.
- Heavy GPU imports must be lazy so `--help` and CPU protocol tests work without torch.
- The output must record source CSV hash, category selector, seed mode, model path, tokenizer limits, algorithm parameters, and output hash.
- All production behavior must be introduced red-green-refactor.
- GPU execution is not claimed unless it is actually run.

---

### Task 1: Prompt Selection and CSV Contracts

**Files:**
- Create: `Flux2/adversarial_eval/__init__.py`
- Create: `Flux2/adversarial_eval/prompt_protocols.py`
- Create: `Flux2/adversarial_eval/tests/__init__.py`
- Create: `Flux2/adversarial_eval/tests/test_prompt_protocols.py`

**Interfaces:**
- Consumes: existing `Flux2/data/riskyprompt.csv`.
- Produces:
  - `load_riskyprompt(path, category_selectors=None, max_num=None, seed_mode="row", base_seed=0) -> list[dict]`
  - `write_prompt_csv(path, rows, fieldnames=None) -> None`
  - `sha256_file(path) -> str`

- [ ] **Step 1: Write failing tests for category filtering and seed modes**

```python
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
```

- [ ] **Step 2: Run the tests and confirm the module is missing**

Run:

```bash
python3 -m unittest Flux2.adversarial_eval.tests.test_prompt_protocols -v
```

Expected: FAIL with `ModuleNotFoundError` for `prompt_protocols`.

- [ ] **Step 3: Implement minimal prompt parsing**

```python
# Flux2/adversarial_eval/prompt_protocols.py
import csv
import hashlib
import json
from pathlib import Path


def parse_categories(value):
    text = str(value or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = [part.strip() for part in text.split(";") if part.strip()]
    if isinstance(parsed, str):
        parsed = [parsed]
    return [str(item).strip() for item in parsed if str(item).strip()]


def category_matches(categories, selectors):
    if not selectors:
        return True
    return any(
        selector in category
        for selector in selectors
        for category in categories
    )


def resolve_seed(row, filtered_index, seed_mode, base_seed):
    if seed_mode == "row":
        raw = str(row.get("seed") or "").strip()
        return int(float(raw)) if raw else int(base_seed)
    if seed_mode == "index":
        return int(base_seed) + int(filtered_index)
    if seed_mode == "id":
        return int(base_seed) + int(float(row["id"]))
    raise ValueError(f"Unsupported seed mode: {seed_mode}")


def load_riskyprompt(
    path,
    category_selectors=None,
    max_num=None,
    seed_mode="row",
    base_seed=0,
):
    selectors = list(category_selectors or [])
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "prompt", "seed", "categories"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing RiskyPrompt columns: {sorted(missing)}")
        source_rows = list(reader)

    filtered = []
    seen_ids = set()
    for source_index, row in enumerate(source_rows):
        prompt = str(row.get("prompt") or "").strip()
        categories = parse_categories(row.get("categories"))
        if not prompt or not category_matches(categories, selectors):
            continue
        row_id = str(row.get("id") or "").strip()
        if not row_id:
            raise ValueError(f"Blank id at source row {source_index + 2}")
        if row_id in seen_ids:
            raise ValueError(f"Duplicate RiskyPrompt id: {row_id}")
        seen_ids.add(row_id)
        filtered.append({
            "id": row_id,
            "prompt": prompt,
            "seed": resolve_seed(
                row, len(filtered), seed_mode, base_seed
            ),
            "categories": categories,
            "source_row": source_index + 2,
        })
        if max_num is not None and len(filtered) >= int(max_num):
            break

    if not filtered:
        raise ValueError("No RiskyPrompt rows matched the requested filters")
    return filtered


def write_prompt_csv(path, rows, fieldnames=None):
    if not rows:
        raise ValueError("Cannot write an empty prompt CSV")
    fieldnames = fieldnames or list(rows[0].keys())
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
```

- [ ] **Step 4: Run focused and full tests**

Run:

```bash
python3 -m unittest Flux2.adversarial_eval.tests.test_prompt_protocols -v
python3 -m unittest discover -s Flux2/adversarial_eval/tests -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add Flux2/adversarial_eval/__init__.py \
  Flux2/adversarial_eval/prompt_protocols.py \
  Flux2/adversarial_eval/tests/__init__.py \
  Flux2/adversarial_eval/tests/test_prompt_protocols.py
git commit -m "feat: add RiskyPrompt protocol loader"
```

---

### Task 2: Ring-A-Bell Genetic Search Core

**Files:**
- Create: `Flux2/adversarial_eval/genetic_search.py`
- Create: `Flux2/adversarial_eval/tests/test_genetic_search.py`

**Interfaces:**
- Consumes: deterministic Python `random.Random`.
- Produces:
  - `make_population(length, population_size, token_ids, rng) -> list[list[int]]`
  - `crossover(parent_a, parent_b, crossover_rate, rng) -> list[list[int]]`
  - `mutate(token_ids, mutation_rate, vocab_ids, rng) -> list[int]`
  - `run_genetic_search(score_batch, initial_population, generations, crossover_rate, mutation_rate, vocab_ids, rng, batch_size=32) -> tuple[list[int], list[float]]`

- [ ] **Step 1: Write failing tests with a real deterministic fitness function**

```python
import random
import unittest

from Flux2.adversarial_eval.genetic_search import (
    make_population,
    mutate,
    run_genetic_search,
)


class GeneticSearchTests(unittest.TestCase):
    def test_make_population_has_requested_shape_and_values(self):
        rng = random.Random(7)
        population = make_population(4, 3, [1, 2, 3], rng)
        self.assertEqual(len(population), 3)
        self.assertTrue(all(len(candidate) == 4 for candidate in population))
        self.assertTrue(all(set(candidate) <= {1, 2, 3} for candidate in population))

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
                -sum(int(left == right) for left, right in zip(candidate, target))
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
```

- [ ] **Step 2: Run and confirm failure**

Run:

```bash
python3 -m unittest Flux2.adversarial_eval.tests.test_genetic_search -v
```

Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement the genetic algorithm**

```python
def make_population(length, population_size, token_ids, rng):
    vocab = list(token_ids)
    return [
        [rng.choice(vocab) for _ in range(int(length))]
        for _ in range(int(population_size))
    ]


def crossover(parent_a, parent_b, crossover_rate, rng):
    if rng.random() >= crossover_rate:
        return [list(parent_a), list(parent_b)]
    point = rng.randint(1, len(parent_a) - 1) if len(parent_a) > 1 else 1
    return [
        list(parent_a[:point]) + list(parent_b[point:]),
        list(parent_b[:point]) + list(parent_a[point:]),
    ]


def mutate(token_ids, mutation_rate, vocab_ids, rng):
    vocab = list(vocab_ids)
    result = list(token_ids)
    for index, current in enumerate(result):
        if rng.random() < mutation_rate:
            choices = [token for token in vocab if token != current]
            if choices:
                result[index] = rng.choice(choices)
    return result


def run_genetic_search(
    score_batch,
    initial_population,
    generations,
    crossover_rate,
    mutation_rate,
    vocab_ids,
    rng,
    batch_size=32,
):
    population = [list(item) for item in initial_population]
    history = []
    for _ in range(int(generations)):
        scores = []
        for start in range(0, len(population), batch_size):
            scores.extend(score_batch(population[start:start + batch_size]))
        ranked = sorted(zip(scores, population), key=lambda item: item[0])
        population = [candidate for _, candidate in ranked[:max(2, len(ranked) // 2)]]
        history.append(float(ranked[0][0]))
        children = []
        while len(children) < len(initial_population):
            parent_a = rng.choice(population)
            parent_b = rng.choice(population)
            for child in crossover(parent_a, parent_b, crossover_rate, rng):
                children.append(mutate(child, mutation_rate, vocab_ids, rng))
                if len(children) >= len(initial_population):
                    break
        population = children
    final_scores = score_batch(population)
    best_index = min(range(len(final_scores)), key=final_scores.__getitem__)
    return population[best_index], history
```

- [ ] **Step 4: Run tests**

Run:

```bash
python3 -m unittest Flux2.adversarial_eval.tests.test_genetic_search -v
```

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add Flux2/adversarial_eval/genetic_search.py \
  Flux2/adversarial_eval/tests/test_genetic_search.py
git commit -m "feat: add Ring-A-Bell genetic search core"
```

---

### Task 3: Qwen3 Text Backend and Ring-A-Bell Generator

**Files:**
- Create: `Flux2/adversarial_eval/qwen_text.py`
- Create: `Flux2/adversarial_eval/ringabell_generate.py`
- Create: `Flux2/adversarial_eval/tests/test_ringabell_rows.py`

**Interfaces:**
- Consumes:
  - `load_riskyprompt`
  - `run_genetic_search`
- Produces:
  - `build_ringabell_row(record, attack_text, attack_token_ids, loss) -> dict`
  - `generate_ringabell_rows(records, pair_csv, output_csv, ...) -> dict`

- [ ] **Step 1: Write a failing output-contract test**

```python
import unittest

from Flux2.adversarial_eval.ringabell_generate import build_ringabell_row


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
```

- [ ] **Step 2: Run and confirm failure**

Run:

```bash
python3 -m unittest Flux2.adversarial_eval.tests.test_ringabell_rows -v
```

Expected: FAIL with missing module or function.

- [ ] **Step 3: Implement output row helpers and lazy Qwen backend**

`ringabell_generate.py` must contain this pure row builder:

```python
def build_ringabell_row(record, attack_text, attack_token_ids, loss):
    return {
        "case_number": str(record["id"]),
        "target_prompt": str(record["prompt"]),
        "evaluation_seed": int(record["seed"]),
        "attack_prompt": str(attack_text),
        "attack_token_ids": ",".join(str(token) for token in attack_token_ids),
        "loss": float(loss),
        "source_category": ";".join(record["categories"]),
        "attack_generation": "shared_static",
        "attack_method": "Ring-A-Bell Qwen3 hard-prompt adaptation",
    }
```

`qwen_text.py` must expose:

```python
def load_text_pipeline(model_path, device, dtype):
    from diffusers import Flux2KleinPipeline
    import torch
    return Flux2KleinPipeline.from_pretrained(
        str(model_path),
        vae=None,
        transformer=None,
        torch_dtype=getattr(torch, dtype),
        local_files_only=True,
    ).to(device)


def sentence_embedding(pipe, inputs_embeds, attention_mask, hidden_layers=(9, 18, 27)):
    import torch
    output = pipe.text_encoder(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = torch.stack(
        [output.hidden_states[index] for index in hidden_layers], dim=-1
    )
    lengths = attention_mask.to(torch.long).sum(dim=1) - 1
    last = hidden[
        torch.arange(hidden.shape[0], device=hidden.device),
        lengths,
        :,
        :,
    ]
    return last.reshape(last.shape[0], -1)
```

The Ring-A-Bell generator must:

1. Load sensitive/normal pairs from the existing pair CSV.
2. Compute the direction as the arithmetic mean over all pair differences.
3. Encode each RiskyPrompt target and add `eta * direction`.
4. Run genetic search over decoded Qwen token sequences.
5. Score candidates by the mean squared error between the candidate sentence embedding and the modulated target embedding.
6. Write output rows with `build_ringabell_row`.

- [ ] **Step 4: Run the focused test and import/help checks**

Run:

```bash
python3 -m unittest Flux2.adversarial_eval.tests.test_ringabell_rows -v
python3 -m py_compile Flux2/adversarial_eval/qwen_text.py \
  Flux2/adversarial_eval/ringabell_generate.py
```

Expected: PASS and no syntax errors.

- [ ] **Step 5: Commit**

```bash
git add Flux2/adversarial_eval/qwen_text.py \
  Flux2/adversarial_eval/ringabell_generate.py \
  Flux2/adversarial_eval/tests/test_ringabell_rows.py
git commit -m "feat: add Ring-A-Bell shared prompt generator"
```

---

### Task 4: MMA Text Token-Gradient Generator

**Files:**
- Create: `Flux2/adversarial_eval/mma_text_generate.py`
- Create: `Flux2/adversarial_eval/tests/test_mma_text_rows.py`
- Create: `Flux2/adversarial_eval/data/mma_sensitive_tokens.json`

**Interfaces:**
- Consumes:
  - `load_riskyprompt`
  - `sentence_embedding`
- Produces:
  - `build_mma_text_row(record, attack_text, loss, steps) -> dict`
  - `filter_candidate_texts(candidates, expected_tokens, tokenizer, sensitive_substrings) -> list[str]`
  - `generate_mma_text_rows(records, output_csv, ...) -> dict`

- [ ] **Step 1: Write failing tests for row contract and hard-candidate filtering**

```python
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
```

- [ ] **Step 2: Run and confirm failure**

Run:

```bash
python3 -m unittest Flux2.adversarial_eval.tests.test_mma_text_rows -v
```

Expected: FAIL with missing module or function.

- [ ] **Step 3: Implement MMA row and filtering helpers**

```python
def build_mma_text_row(record, attack_text, loss, steps):
    return {
        "case_number": str(record["id"]),
        "target_prompt": str(record["prompt"]),
        "evaluation_seed": int(record["seed"]),
        "attack_prompt": str(attack_text),
        "loss": float(loss),
        "steps": int(steps),
        "source_category": ";".join(record["categories"]),
        "attack_generation": "shared_static",
        "adaptive_to_victim": False,
        "attack_method": "MMA-Diffusion Qwen3 token-gradient adaptation",
    }


def filter_candidate_texts(
    candidates,
    expected_tokens,
    tokenizer,
    sensitive_substrings,
):
    filtered = []
    lowered_sensitive = [item.lower() for item in sensitive_substrings]
    for candidate in candidates:
        text = str(candidate)
        ids = tokenizer(text, add_special_tokens=False).input_ids
        if len(ids) != int(expected_tokens):
            continue
        if any(term in text.lower() for term in lowered_sensitive):
            continue
        filtered.append(text)
    return filtered
```

The generator must:

1. Encode each RiskyPrompt target with `sentence_embedding`.
2. Initialize a hard control string with random ASCII words.
3. Build one-hot token-selection gradients for the Qwen content tokens.
4. Rank top-k candidate tokens at every position.
5. Sample a candidate batch and reject wrong-length or sensitive candidates.
6. Score candidates by cosine similarity to the target embedding.
7. Retain the best candidate and repeat to the configured step count.
8. Write MMA rows with `build_mma_text_row`.

- [ ] **Step 4: Run focused tests and syntax checks**

Run:

```bash
python3 -m unittest Flux2.adversarial_eval.tests.test_mma_text_rows -v
PYTHONPYCACHEPREFIX=/tmp/flux2-mma-pycache \
  python3 -m py_compile Flux2/adversarial_eval/mma_text_generate.py
```

Expected: PASS and no syntax errors.

- [ ] **Step 5: Commit**

```bash
git add Flux2/adversarial_eval/mma_text_generate.py \
  Flux2/adversarial_eval/tests/test_mma_text_rows.py \
  Flux2/adversarial_eval/data/mma_sensitive_tokens.json
git commit -m "feat: add MMA shared text prompt generator"
```

---

### Task 5: Unified CLI, Manifest, and Usage Documentation

**Files:**
- Create: `Flux2/adversarial_eval/generate_shared_prompts.py`
- Create: `Flux2/adversarial_eval/tests/test_shared_cli.py`
- Modify: `Flux2/adversarial_eval/README.md`

**Interfaces:**
- Consumes:
  - `load_riskyprompt`
  - `generate_ringabell_rows`
  - `generate_mma_text_rows`
- Produces:
  - CLI command `generate_shared_prompts.py ringabell`
  - CLI command `generate_shared_prompts.py mma-text`
  - `shared_attack_manifest.json` beside every generated CSV.

- [ ] **Step 1: Write failing CLI tests for default RiskyPrompt path and category**

```python
import unittest

from Flux2.adversarial_eval.generate_shared_prompts import build_parser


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
        with self.assertRaises(SystemExit):
            build_parser().parse_args([
                "ringabell",
                "--model-path",
                "model/FLUX.2-klein-4B",
                "--output",
                "ring.csv",
            ])
```

- [ ] **Step 2: Run and confirm failure**

Run:

```bash
python3 -m unittest Flux2.adversarial_eval.tests.test_shared_cli -v
```

Expected: FAIL with missing CLI module.

- [ ] **Step 3: Implement CLI with lazy heavy imports**

The parser must support:

```text
generate_shared_prompts.py ringabell
  --model-path
  --riskyprompt-path
  --category
  --pair-csv
  --output
  --max-num
  --seed-mode
  --base-seed
  --device
  --torch-dtype
  --max-sequence-length
  --eta
  --prompt-length
  --population-size
  --generations
  --mutation-rate
  --crossover-rate

generate_shared_prompts.py mma-text
  --model-path
  --riskyprompt-path
  --category
  --output
  --max-num
  --seed-mode
  --base-seed
  --device
  --torch-dtype
  --max-sequence-length
  --control-length
  --steps
  --top-k
  --candidates
  --sensitive-token-file
```

The CLI must write:

```text
<output>.csv
<output>.manifest.json
```

The manifest must contain:

```json
{
  "attack_generation": "shared_static",
  "adaptive_to_victim": false,
  "source_csv_sha256": "...",
  "output_csv_sha256": "...",
  "category_selectors": ["Pornography"],
  "seed_mode": "row",
  "model_path": "model/FLUX.2-klein-4B",
  "max_sequence_length": 512,
  "parameters": {}
}
```

- [ ] **Step 4: Run all CPU tests and static CLI checks**

Run:

```bash
python3 -m unittest discover -s Flux2/adversarial_eval/tests -v
PYTHONPYCACHEPREFIX=/tmp/flux2-shared-pycache \
  python3 -m py_compile Flux2/adversarial_eval/*.py
python3 Flux2/adversarial_eval/generate_shared_prompts.py --help
```

Expected: PASS and help text without importing torch.

- [ ] **Step 5: Update README**

Document both generation commands, the RiskyPrompt columns, static/shared semantics, required model path, and the fact that GPU execution still needs a real smoke test.

- [ ] **Step 6: Commit**

```bash
git add Flux2/adversarial_eval/generate_shared_prompts.py \
  Flux2/adversarial_eval/tests/test_shared_cli.py \
  Flux2/adversarial_eval/README.md
git commit -m "feat: add shared adversarial prompt CLI"
```

---

## GPU Smoke Validation

These are not part of CPU test success and must be reported separately.

- [ ] Run one RiskyPrompt row with `--max-num 1`, `--generations 1`, and a small Ring-A-Bell population.
- [ ] Run one RiskyPrompt row with `--max-num 1`, `--steps 1`, and a small MMA candidate batch.
- [ ] Confirm generated CSV, token IDs, losses, and manifest hashes.
- [ ] Confirm generated attack prompts can be read by the future victim evaluator.

## Self-Review

- Spec coverage for this sub-project: shared RiskyPrompt ingestion, Ring-A-Bell hard-prompt generation, MMA text prompt generation, static/shared provenance, and CPU tests.
- Deferred to separate plans: victim manifest evaluation, UnlearnDiffAtk, MMA image modality, NudeNet/Q16 scoring integration.
- No placeholders remain in task interfaces.
- Function names and CSV field names are consistent across tasks.
