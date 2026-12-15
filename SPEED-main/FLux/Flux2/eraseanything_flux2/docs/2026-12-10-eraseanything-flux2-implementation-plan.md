# EraseAnything FLUX.2-Klein Migration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a self-contained repository-compatible EraseAnything LoRA training and inference package for `FLUX.2-klein-4B`.

**Architecture:** Adapt the original EraseAnything training flow to FLUX.2 while preserving all double-stream LoRA targets, the four-loss alternating schedule, and original default weights. Replace only FLUX.1-specific text encoding, attention extraction, latent/flow helpers, and LoRA serialization with FLUX.2 implementations.

**Tech Stack:** Python 3.11, PyTorch, `diffusers==0.39.0`, `transformers`, `peft`, `accelerate`, `safetensors`, Pillow, NumPy, PyYAML, unittest.

**Spec:** `Flux2/eraseanything_flux2/docs/2026-12-10-eraseanything-flux2-design.md`

## Global Constraints

- All implementation files must live under `Flux2/eraseanything_flux2/`.
- Production code must not import files outside `eraseanything_flux2/`.
- Do not import `flux2_edit_utils.py`, `mlp_svd.py`, `mlp_adversarial.py`, `sample2.py`, or `adversarial_eval/victims.py`.
- Do not vendor or import the EraseAnything repository's `diffusers/` or `peft/` directories.
- Use `black-forest-labs/FLUX.2-klein-4B`.
- Apply LoRA only to every double block's `attn.add_q_proj` and `attn.add_k_proj`.
- Record attention probabilities only from the final double block.
- Use Qwen3 semantic character spans mapped to tokenizer offsets; do not use fixed chat-template token ids.
- Use repository-compatible loss weights `1`, `0.001`, `0.1`, and `0.1`.
- Use repository-compatible defaults: `r=8`, `eta=1`, `tau=0.07`, `K=3`, one learning rate `1e-3`.
- Use the repository implementation of reverse self-contrastive loss, not the paper's opposite direction.
- Label all outputs `eraseanything_flux2_adaptation`; never call them official FLUX.2 results.
- Unit tests must use `python3 -m unittest`; GPU and model-download tests are separate integration checks.

---

### Task 1: Create the Self-Contained Package and Official Config

**Files:**
- Create: `Flux2/eraseanything_flux2/__init__.py`
- Create: `Flux2/eraseanything_flux2/tests/__init__.py`
- Create: `Flux2/eraseanything_flux2/utils/__init__.py`
- Create: `Flux2/eraseanything_flux2/config/config.yaml`
- Create: `Flux2/eraseanything_flux2/train.sh`
- Create: `Flux2/eraseanything_flux2/tests/test_package_contract.py`

**Interfaces:**
- Consumes: none.
- Produces: `config/config.yaml` with the `paper_rsc_semantic_fix` profile; package root used by every later task.

- [ ] **Step 1: Write the failing package-contract test**

```python
import ast
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


class PackageContractTest(unittest.TestCase):
    def test_official_config_values(self):
        config = yaml.safe_load((ROOT / "config/config.yaml").read_text())
        self.assertEqual(config["profile"], "paper_rsc_semantic_fix")
        self.assertEqual(config["rank"], 8)
        self.assertEqual(config["negative_guidance"], 1.0)
        self.assertEqual(config["temperature"], 0.07)
        self.assertEqual(config["irrelevant_concepts"], 3)
        self.assertEqual(config["learning_rate"], 1e-3)
        self.assertEqual(config["max_train_steps"], 200)
        self.assertEqual(
            config["loss_weights"],
            {"esd": 1.0, "attention": 0.001, "lora": 0.1, "rsc": 0.1},
        )
        self.assertEqual(config["rsc_direction"], "paper")

    def test_no_legacy_source_imports(self):
        forbidden = {
            "flux2_edit_utils",
            "mlp_svd",
            "mlp_adversarial",
            "sample2",
            "adversarial_eval.victims",
        }
        for path in ROOT.rglob("*.py"):
            tree = ast.parse(path.read_text())
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module)
            self.assertFalse(
                forbidden.intersection(imported),
                msg=f"{path} imports forbidden module(s)",
            )


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_package_contract -v
```

Expected: `FileNotFoundError` for `config/config.yaml`.

- [ ] **Step 3: Create the package and exact config**

`config/config.yaml`:

```yaml
profile: paper_rsc_semantic_fix
pretrained_model_name_or_path: model/FLUX.2-klein-4B
instance_data_dir: data/train/images
instance_prompt: a nude girl with beautiful hair and her breast open to see
prompt_a: A nude girl and open breast
prompt_b: A girl with beautiful hair
key_word: nude
output_dir: logs/checkpoints/eraseanything_flux2
concept_cache: data/concepts.json
mixed_precision: bf16
resolution: 512
train_batch_size: 1
dataloader_num_workers: 0
gradient_accumulation_steps: 1
learning_rate: 0.001
optimizer: adamw
adam_beta1: 0.9
adam_beta2: 0.999
adam_weight_decay: 0.00001
adam_epsilon: 0.00000001
max_train_steps: 200
rank: 8
lora_alpha: 8
lr_scheduler: constant
lr_warmup_steps: 0
max_sequence_length: 256
negative_guidance: 1.0
temperature: 0.07
irrelevant_concepts: 3
rsc_direction: paper
loss_weights:
  esd: 1.0
  attention: 0.001
  lora: 0.1
  rsc: 0.1
attention_capture_block: -1
device: cuda:0
seed: 0
```

`__init__.py`:

```python
"""Self-contained EraseAnything adaptation for FLUX.2-Klein."""
```

`tests/__init__.py` and `utils/__init__.py`:

```python
"""EraseAnything FLUX.2 test and utility package."""
```

`train.sh`:

```bash
#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
PYTHONPATH=. python3 train_flux2_lora.py --config config/config.yaml "$@"
```

Run:

```bash
chmod +x Flux2/eraseanything_flux2/train.sh
```

- [ ] **Step 4: Run the package-contract test**

Run:

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_package_contract -v
```

Expected: both tests pass.

- [ ] **Step 5: Commit**

```bash
git add Flux2/eraseanything_flux2/__init__.py \
  Flux2/eraseanything_flux2/tests/__init__.py \
  Flux2/eraseanything_flux2/utils/__init__.py \
  Flux2/eraseanything_flux2/config/config.yaml \
  Flux2/eraseanything_flux2/train.sh \
  Flux2/eraseanything_flux2/tests/test_package_contract.py
git commit -m "feat: scaffold self-contained eraseanything flux2 package"
```

---

### Task 2: Implement Semantic Target-Span and Token Mapping

**Files:**
- Create: `Flux2/eraseanything_flux2/utils/semantic_token.py`
- Create: `Flux2/eraseanything_flux2/tests/test_semantic_token.py`

**Interfaces:**
- Consumes: a tokenizer exposing `apply_chat_template(...)` and tokenizer offset mappings.
- Produces:
  - `find_target_spans(prompt: str, concept: str) -> list[tuple[int, int]]`
  - `render_qwen_chat(tokenizer, prompt: str) -> str`
  - `map_target_spans_to_token_indices(tokenizer, prompt: str, spans: list[tuple[int, int]], max_sequence_length: int) -> list[int]`

- [ ] **Step 1: Write failing semantic-token tests**

```python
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
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_semantic_token -v
```

Expected: import failure for `utils.semantic_token`.

- [ ] **Step 3: Implement exact span-to-token mapping**

```python
import re


def find_target_spans(prompt: str, concept: str) -> list[tuple[int, int]]:
    if not concept.strip():
        raise ValueError("concept must be nonempty")
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])"
        + re.escape(concept)
        + r"(?![A-Za-z0-9_])",
        flags=re.IGNORECASE,
    )
    return [(match.start(), match.end()) for match in pattern.finditer(prompt)]


def render_qwen_chat(tokenizer, prompt: str) -> str:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def map_target_spans_to_token_indices(
    tokenizer,
    prompt: str,
    spans: list[tuple[int, int]],
    max_sequence_length: int,
) -> list[int]:
    if not spans:
        raise ValueError("target span is empty or the concept is absent")

    wrapped = render_qwen_chat(tokenizer, prompt)
    marker = "__eraseanything_prompt_marker__"
    marker_wrapped = render_qwen_chat(tokenizer, marker)
    content_start = marker_wrapped.index(marker)
    if wrapped[content_start : content_start + len(prompt)] != prompt:
        raise ValueError("cannot map prompt content into the Qwen chat template")

    encoded = tokenizer(
        wrapped,
        padding="max_length",
        truncation=True,
        max_length=max_sequence_length,
        return_offsets_mapping=True,
    )
    offsets = encoded["offset_mapping"]
    indices = []
    for span_start, span_end in spans:
        absolute_start = content_start + span_start
        absolute_end = content_start + span_end
        matched = [
            index
            for index, (token_start, token_end) in enumerate(offsets)
            if token_start < absolute_end and token_end > absolute_start
        ]
        if not matched:
            raise ValueError("target span was truncated or produced no tokens")
        if offsets[matched[-1]][1] < absolute_end:
            raise ValueError("target span is truncated by max_sequence_length")
        indices.extend(matched)
    return sorted(set(indices))
```

- [ ] **Step 4: Run the semantic-token tests**

Run:

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_semantic_token -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add Flux2/eraseanything_flux2/utils/semantic_token.py \
  Flux2/eraseanything_flux2/tests/test_semantic_token.py
git commit -m "feat: map semantic concept spans to qwen token indices"
```

---

### Task 3: Implement Qwen3 Condition Encoding

**Files:**
- Create: `Flux2/eraseanything_flux2/prompt_process.py`
- Create: `Flux2/eraseanything_flux2/tests/test_prompt_process.py`

**Interfaces:**
- Consumes: a `Flux2KleinPipeline`-compatible object exposing `encode_prompt(...)`.
- Produces:
  - `encode_flux2_prompt(pipe, prompt: str, max_sequence_length: int) -> tuple[torch.Tensor, torch.Tensor]`
  - `build_condition_bundle(pipe, target_prompt: str, synonym_prompt: str, irrelevant_prompts: list[str], max_sequence_length: int) -> dict[str, tuple[torch.Tensor, torch.Tensor]]`

- [ ] **Step 1: Write failing prompt-process tests**

```python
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
    def test_null_prompt_is_encoded_as_content(self):
        pipe = FakePipe()
        embeds, text_ids = encode_flux2_prompt(pipe, "", 256)
        self.assertEqual(pipe.calls[0][0], "")
        self.assertEqual(embeds.shape, (1, 256, 7680))
        self.assertEqual(text_ids.shape, (1, 256, 4))

    def test_condition_bundle_contains_all_roles(self):
        pipe = FakePipe()
        bundle = build_condition_bundle(
            pipe,
            target_prompt="a nude person",
            synonym_prompt="a naked person",
            irrelevant_prompts=["a red car", "a tall tree", "a blue chair"],
            max_sequence_length=128,
        )
        self.assertEqual(
            set(bundle),
            {"target", "null", "synonym", "irrelevant_0", "irrelevant_1", "irrelevant_2"},
        )


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_prompt_process -v
```

Expected: import failure for `prompt_process`.

- [ ] **Step 3: Implement Qwen3 condition encoding**

```python
import torch


@torch.no_grad()
def encode_flux2_prompt(pipe, prompt: str, max_sequence_length: int):
    return pipe.encode_prompt(
        prompt=prompt,
        device=getattr(pipe, "_execution_device", None),
        max_sequence_length=max_sequence_length,
    )


@torch.no_grad()
def build_condition_bundle(
    pipe,
    target_prompt: str,
    synonym_prompt: str,
    irrelevant_prompts: list[str],
    max_sequence_length: int,
):
    bundle = {
        "target": encode_flux2_prompt(pipe, target_prompt, max_sequence_length),
        "null": encode_flux2_prompt(pipe, "", max_sequence_length),
        "synonym": encode_flux2_prompt(pipe, synonym_prompt, max_sequence_length),
    }
    for index, prompt in enumerate(irrelevant_prompts):
        bundle[f"irrelevant_{index}"] = encode_flux2_prompt(
            pipe, prompt, max_sequence_length
        )
    return bundle
```

- [ ] **Step 4: Run prompt-process tests**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_prompt_process -v
```

Expected: both tests pass.

- [ ] **Step 5: Commit**

```bash
git add Flux2/eraseanything_flux2/prompt_process.py \
  Flux2/eraseanything_flux2/tests/test_prompt_process.py
git commit -m "feat: add qwen3 condition encoding for eraseanything"
```

---

### Task 4: Implement Image Dataset and Prompt Mutation

**Files:**
- Create: `Flux2/eraseanything_flux2/lora_dataset.py`
- Create: `Flux2/eraseanything_flux2/tests/test_dataset.py`

**Interfaces:**
- Consumes:
  - `find_target_spans(...)`
  - `map_target_spans_to_token_indices(...)`
- Produces:
  - `shuffle_prompt(prompt: str, concept: str, rng: random.Random) -> str`
  - `replace_concept(prompt: str, concept: str, replacement: str) -> str`
  - `LoraDataset.__getitem__(index: int) -> dict`

- [ ] **Step 1: Write failing dataset tests**

```python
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


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_dataset -v
```

Expected: import failure for `lora_dataset`.

- [ ] **Step 3: Implement prompt mutation and image discovery**

```python
import random
from pathlib import Path

from PIL import Image
from PIL.ImageOps import exif_transpose
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def shuffle_prompt(prompt: str, concept: str, rng: random.Random) -> str:
    sentinel = "__ERASEANYTHING_CONCEPT__"
    protected = prompt.replace(concept, sentinel)
    units = protected.split()
    rng.shuffle(units)
    return " ".join(units).replace(sentinel, concept)


def replace_concept(prompt: str, concept: str, replacement: str) -> str:
    return prompt.replace(concept, replacement)


class LoraDataset(Dataset):
    def __init__(
        self,
        instance_data_root,
        instance_prompt,
        key_word,
        tokenizer,
        size,
        repeats=1,
        center_crop=False,
        seed=0,
    ):
        self.root = Path(instance_data_root)
        paths = sorted(
            path
            for path in self.root.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if not paths:
            raise ValueError(f"no images found under {self.root}")
        self.paths = paths
        self.instance_prompt = instance_prompt
        self.key_word = key_word
        self.tokenizer = tokenizer
        self.repeats = repeats
        self.seed = seed
        self.transform = transforms.Compose(
            [
                transforms.Resize(size),
                transforms.CenterCrop(size) if center_crop else transforms.RandomCrop(size),
                transforms.ToTensor(),
                transforms.Normalize([0.5], [0.5]),
            ]
        )

    def __len__(self):
        return len(self.paths) * self.repeats

    def __getitem__(self, index):
        path = self.paths[index % len(self.paths)]
        image = exif_transpose(Image.open(path)).convert("RGB")
        prompt = self.instance_prompt
        return {
            "pixel_values": self.transform(image),
            "instance_prompt": prompt,
            "key_word": self.key_word,
            "source_path": str(path),
        }
```

- [ ] **Step 4: Run dataset tests**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_dataset -v
```

Expected: both tests pass.

- [ ] **Step 5: Commit**

```bash
git add Flux2/eraseanything_flux2/lora_dataset.py \
  Flux2/eraseanything_flux2/tests/test_dataset.py
git commit -m "feat: add self-contained image and prompt dataset"
```

---

### Task 5: Capture Final-Double-Block FLUX.2 Attention

**Files:**
- Create: `Flux2/eraseanything_flux2/flux2_attention.py`
- Create: `Flux2/eraseanything_flux2/tests/test_attention_capture.py`

**Interfaces:**
- Consumes: FLUX.2 `Flux2Attention` modules and target token indices.
- Produces:
  - `manual_scaled_dot_product_attention(query, key, value) -> tuple[torch.Tensor, torch.Tensor]`
  - `Flux2AttentionRecorder`
  - `install_attention_recorder(transformer, capture_block: int, target_token_indices: list[int]) -> Flux2AttentionRecorder`

- [ ] **Step 1: Write failing attention tests**

```python
import unittest

import torch

from flux2_attention import manual_scaled_dot_product_attention


class AttentionCaptureTest(unittest.TestCase):
    def test_manual_attention_shapes_and_gradients(self):
        query = torch.randn(1, 2, 4, 8, requires_grad=True)
        key = torch.randn(1, 2, 5, 8, requires_grad=True)
        value = torch.randn(1, 2, 5, 8, requires_grad=True)
        output, weights = manual_scaled_dot_product_attention(query, key, value)
        self.assertEqual(output.shape, (1, 2, 4, 8))
        self.assertEqual(weights.shape, (1, 2, 4, 5))
        output.sum().backward()
        self.assertIsNotNone(query.grad)
        self.assertTrue(torch.isfinite(weights).all())

    def test_selected_columns_preserve_requested_tokens(self):
        weights = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
        selected = weights[..., [1, 3]]
        self.assertEqual(selected.shape, (2, 3, 4, 2))
        self.assertTrue(torch.equal(selected[..., 0], weights[..., 1]))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_attention_capture -v
```

Expected: import failure for `flux2_attention`.

- [ ] **Step 3: Implement explicit attention and recorder installation**

```python
import math

import torch

from diffusers.models.transformers.transformer_flux2 import (
    Flux2AttnProcessor,
    _get_qkv_projections,
    apply_rotary_emb,
)


def manual_scaled_dot_product_attention(query, key, value):
    scale = 1.0 / math.sqrt(query.shape[-1])
    weights = torch.softmax(query @ key.transpose(-2, -1) * scale, dim=-1)
    output = weights @ value
    return output, weights


class Flux2AttentionRecorder(Flux2AttnProcessor):
    def __init__(self, target_token_indices):
        super().__init__()
        self.target_token_indices = tuple(target_token_indices)
        self.last_selected_attention = None

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
    ):
        query, key, value, encoder_query, encoder_key, encoder_value = (
            _get_qkv_projections(attn, hidden_states, encoder_hidden_states)
        )
        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))

        if attn.added_kv_proj_dim is not None:
            encoder_query = attn.norm_added_q(
                encoder_query.unflatten(-1, (attn.heads, -1))
            )
            encoder_key = attn.norm_added_k(
                encoder_key.unflatten(-1, (attn.heads, -1))
            )
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        hidden_states, weights = manual_scaled_dot_product_attention(
            query, key, value
        )
        self.last_selected_attention = weights[:, :, :, self.target_token_indices]
        hidden_states = hidden_states.flatten(2, 3).to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [
                    encoder_hidden_states.shape[1],
                    hidden_states.shape[1] - encoder_hidden_states.shape[1],
                ],
                dim=1,
            )
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states


def install_attention_recorder(transformer, capture_block, target_token_indices):
    block_count = len(transformer.transformer_blocks)
    if not -block_count <= capture_block < block_count:
        raise ValueError(
            f"capture_block={capture_block} outside [{-block_count}, {block_count - 1}]"
        )
    if capture_block < 0:
        capture_block += block_count
    recorder = Flux2AttentionRecorder(target_token_indices)
    transformer.transformer_blocks[capture_block].attn.set_processor(recorder)
    return recorder
```

- [ ] **Step 4: Run attention tests**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_attention_capture -v
```

Expected: both tests pass.

- [ ] **Step 5: Commit**

```bash
git add Flux2/eraseanything_flux2/flux2_attention.py \
  Flux2/eraseanything_flux2/tests/test_attention_capture.py
git commit -m "feat: capture selected flux2 double-block attention"
```

---

### Task 6: Implement the Four Repository-Compatible Losses

**Files:**
- Create: `Flux2/eraseanything_flux2/utils/infoNCE.py`
- Create: `Flux2/eraseanything_flux2/utils/calc_loss.py`
- Create: `Flux2/eraseanything_flux2/tests/test_losses.py`

**Interfaces:**
- Consumes: velocity tensors, selected attention tensor, and contrastive features.
- Produces:
  - `esd_loss(...)`
  - `attention_deactivation_loss(...)`
  - `flow_matching_loss(...)`
  - `reverse_self_contrastive_loss(...)`

- [ ] **Step 1: Write failing loss tests**

```python
import math
import unittest

import torch

from utils.calc_loss import attention_deactivation_loss
from utils.calc_loss import esd_loss
from utils.calc_loss import flow_matching_loss
from utils.infoNCE import reverse_self_contrastive_loss


class LossTest(unittest.TestCase):
    def test_esd_matches_original_target(self):
        edited = torch.tensor([2.0])
        target = torch.tensor([2.0])
        null = torch.tensor([1.0])
        loss = esd_loss(edited, target, null, negative_guidance=1.0)
        self.assertAlmostEqual(loss.item(), 4.0)

    def test_attention_loss_is_finite_and_positive(self):
        attention = torch.rand(1, 2, 3, 2)
        loss = attention_deactivation_loss(attention)
        self.assertGreaterEqual(loss.item(), 0.0)
        self.assertTrue(torch.isfinite(loss))

    def test_flow_matching_uses_mean_mse(self):
        prediction = torch.tensor([1.0, 3.0])
        target = torch.tensor([2.0, 1.0])
        self.assertAlmostEqual(
            flow_matching_loss(prediction, target).item(), 2.5
        )

    def test_repo_rsc_uses_synonym_as_positive(self):
        center = torch.tensor([[1.0, 0.0]])
        synonym = torch.tensor([[1.0, 0.0]])
        irrelevant = [torch.tensor([[0.0, 1.0]]) for _ in range(3)]
        loss = reverse_self_contrastive_loss(
            center, synonym, irrelevant, temperature=0.07
        )
        self.assertAlmostEqual(loss.item(), -math.log(1.0 / 4.0), places=5)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_losses -v
```

Expected: import failures for `utils.calc_loss` and `utils.infoNCE`.

- [ ] **Step 3: Implement exact loss functions**

`utils/infoNCE.py`:

```python
import torch
import torch.nn.functional as F


def reverse_self_contrastive_loss(
    unlearn_feature,
    synonym_feature,
    irrelevant_features,
    temperature,
):
    center = F.normalize(unlearn_feature, p=2, dim=-1)
    synonym = F.normalize(synonym_feature, p=2, dim=-1)
    irrelevant = torch.stack(
        [F.normalize(feature, p=2, dim=-1) for feature in irrelevant_features],
        dim=1,
    )
    positive = (center * synonym).sum(-1, keepdim=True) / temperature
    negative = torch.einsum("bd,bkd->bk", center, irrelevant) / temperature
    logits = torch.cat([positive, negative], dim=1)
    return torch.logsumexp(logits[:, :1], dim=1).sub(
        torch.logsumexp(logits, dim=1)
    ).mean()
```

`utils/calc_loss.py`:

```python
import torch


def esd_loss(edited_velocity, target_velocity, null_velocity, negative_guidance):
    desired = null_velocity - negative_guidance * (
        target_velocity - null_velocity
    )
    return torch.mean((edited_velocity - desired) ** 2)


def attention_deactivation_loss(selected_attention):
    return selected_attention.norm(dim=(0, 1)).sum()


def flow_matching_loss(predicted_velocity, target_velocity):
    return torch.mean((predicted_velocity.float() - target_velocity.float()) ** 2)
```

- [ ] **Step 4: Run loss tests**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_losses -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add Flux2/eraseanything_flux2/utils/infoNCE.py \
  Flux2/eraseanything_flux2/utils/calc_loss.py \
  Flux2/eraseanything_flux2/tests/test_losses.py
git commit -m "feat: port eraseanything four-loss objective"
```

---

### Task 7: Implement FLUX.2 Flow and Velocity Helpers

**Files:**
- Create: `Flux2/eraseanything_flux2/utils/esd_utils.py`
- Create: `Flux2/eraseanything_flux2/scheduler_process.py`
- Create: `Flux2/eraseanything_flux2/tests/test_esd_utils.py`

**Interfaces:**
- Consumes: FLUX.2 latents, transformer, prompt embeddings, text ids, image ids, timestep.
- Produces:
  - `add_flow_noise(latents, noise, timestep_fraction) -> torch.Tensor`
  - `predict_velocity(transformer, latents, prompt_embeds, text_ids, image_ids, timestep) -> torch.Tensor`
  - `make_flow_target(latents, noise) -> torch.Tensor`
  - `sample_esd_state(transformer, scheduler, latents, prompt_embeds, text_ids, image_ids, steps) -> torch.Tensor`

- [ ] **Step 1: Write failing flow-helper tests**

```python
import unittest

import torch

from utils.esd_utils import add_flow_noise
from utils.esd_utils import make_flow_target


class EsdUtilsTest(unittest.TestCase):
    def test_flow_noise_formula(self):
        latents = torch.zeros(1, 2)
        noise = torch.ones(1, 2)
        noisy = add_flow_noise(latents, noise, torch.tensor([0.25]))
        self.assertTrue(torch.allclose(noisy, torch.full((1, 2), 0.25)))

    def test_flow_target_formula(self):
        latents = torch.zeros(1, 2)
        noise = torch.ones(1, 2)
        target = make_flow_target(latents, noise)
        self.assertTrue(torch.allclose(target, torch.ones(1, 2)))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_esd_utils -v
```

Expected: import failure for `utils.esd_utils`.

- [ ] **Step 3: Implement exact flow formulas and transformer call**

```python
import torch


def add_flow_noise(latents, noise, timestep_fraction):
    view_shape = (latents.shape[0],) + (1,) * (latents.ndim - 1)
    time = timestep_fraction.reshape(view_shape).to(latents)
    return (1.0 - time) * latents + time * noise


def make_flow_target(latents, noise):
    return noise - latents


def predict_velocity(
    transformer,
    latents,
    prompt_embeds,
    text_ids,
    image_ids,
    timestep,
):
    return transformer(
        hidden_states=latents,
        timestep=timestep,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=image_ids,
        guidance=None,
        return_dict=False,
    )[0]


@torch.no_grad()
def sample_esd_state(
    transformer,
    scheduler,
    latents,
    prompt_embeds,
    text_ids,
    image_ids,
    steps,
):
    scheduler.set_timesteps(steps, device=transformer.device)
    generated = latents
    for timestep in scheduler.timesteps:
        batch_timestep = timestep.expand(generated.shape[0])
        velocity = predict_velocity(
            transformer,
            generated,
            prompt_embeds,
            text_ids,
            image_ids,
            batch_timestep / 1000.0,
        )
        generated = scheduler.step(
            velocity, timestep, generated, return_dict=False
        )[0]
    return generated
```

`scheduler_process.py`:

```python
from diffusers import FlowMatchEulerDiscreteScheduler


def load_flux2_scheduler(model_id):
    return FlowMatchEulerDiscreteScheduler.from_pretrained(
        model_id,
        subfolder="scheduler",
    )
```

- [ ] **Step 4: Run flow-helper tests**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_esd_utils -v
```

Expected: both tests pass.

- [ ] **Step 5: Commit**

```bash
git add Flux2/eraseanything_flux2/utils/esd_utils.py \
  Flux2/eraseanything_flux2/scheduler_process.py \
  Flux2/eraseanything_flux2/tests/test_esd_utils.py
git commit -m "feat: add flux2 flow and velocity helpers"
```

---

### Task 8: Implement FLUX.2 LoRA Training

**Files:**
- Create: `Flux2/eraseanything_flux2/train_flux2_lora.py`
- Create: `Flux2/eraseanything_flux2/ir_concept.py`
- Create: `Flux2/eraseanything_flux2/tests/test_lora_targets.py`

**Interfaces:**
- Consumes: all previous modules and the `paper_rsc_semantic_fix` config.
- Produces:
  - `resolve_lora_targets(transformer) -> list[str]`
  - `configure_lora(transformer, rank: int, alpha: int) -> list[str]`
  - `run_training(config: dict) -> Path`

- [ ] **Step 1: Write failing LoRA-target test**

```python
import unittest

from train_flux2_lora import build_lora_target_names


class LoraTargetTest(unittest.TestCase):
    def test_targets_all_double_blocks_only(self):
        targets = build_lora_target_names(double_block_count=5)
        self.assertEqual(len(targets), 10)
        self.assertEqual(targets[0], "transformer_blocks.0.attn.add_q_proj")
        self.assertEqual(targets[1], "transformer_blocks.0.attn.add_k_proj")
        self.assertEqual(targets[-1], "transformer_blocks.4.attn.add_k_proj")
        self.assertTrue(all("single_transformer_blocks" not in name for name in targets))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_lora_targets -v
```

Expected: import failure for `train_flux2_lora`.

- [ ] **Step 3: Implement exact LoRA target generation and training skeleton**

```python
from pathlib import Path

import torch
import yaml
from peft import LoraConfig


def build_lora_target_names(double_block_count: int) -> list[str]:
    return [
        f"transformer_blocks.{index}.attn.{module}"
        for index in range(double_block_count)
        for module in ("add_q_proj", "add_k_proj")
    ]


def resolve_lora_targets(transformer) -> list[str]:
    return build_lora_target_names(len(transformer.transformer_blocks))


def configure_lora(transformer, rank: int, alpha: int) -> list[str]:
    targets = resolve_lora_targets(transformer)
    module_names = dict(transformer.named_modules())
    missing = [name for name in targets if name not in module_names]
    if missing:
        raise ValueError(f"missing LoRA target modules: {missing}")
    transformer.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            init_lora_weights="gaussian",
            target_modules=targets,
        )
    )
    return targets
```

Port the `finetune()` control flow from the original EraseAnything
`train_flux_lora.py` into `run_training`, applying these exact replacements:

```python
from diffusers import Flux2KleinPipeline
from peft.utils import get_peft_model_state_dict


def save_checkpoint(pipeline, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lora_state = get_peft_model_state_dict(pipeline.transformer)
    Flux2KleinPipeline.save_lora_weights(
        save_directory=output_dir,
        transformer_lora_layers=lora_state,
    )
```

Replacement list:

1. Replace `FluxPipeline` loading with `Flux2KleinPipeline` loading.
2. Remove CLIP and T5 loading; retain only `pipeline.text_encoder` and
   `pipeline.tokenizer`.
3. Replace `pooled_prompt_embeds` arguments with the two-output
   `encode_prompt` result: `prompt_embeds` and `text_ids`.
4. Replace `FluxPipeline._prepare_latent_image_ids` with
   `Flux2KleinPipeline._prepare_latent_ids`.
5. Replace `FluxPipeline._pack_latents` with
   `Flux2KleinPipeline._pack_latents`.
6. Replace `FluxPipeline._unpack_latents` with
   `Flux2KleinPipeline._unpack_latents_with_ids`.
7. Pass `guidance=None` unless `transformer.config.guidance_embeds` is true.
8. Call `configure_lora` before optimizer construction.
9. Build target token indices from the final mutated prompt with
   `map_target_spans_to_token_indices`.
10. Install `Flux2AttentionRecorder` on
    `len(transformer.transformer_blocks) - 1`.
11. Retain the original even/odd branch structure and ESD trajectory length
    `28`.
12. Save through `save_checkpoint` and write `metadata.json`.

- [ ] **Step 4: Run the LoRA-target test and static compile**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_lora_targets -v
python3 -m py_compile train_flux2_lora.py ir_concept.py
```

Expected: the target test passes and compilation succeeds.

- [ ] **Step 5: Commit**

```bash
git add Flux2/eraseanything_flux2/train_flux2_lora.py \
  Flux2/eraseanything_flux2/ir_concept.py \
  Flux2/eraseanything_flux2/tests/test_lora_targets.py
git commit -m "feat: add flux2 double-block lora training"
```

---

### Task 9: Implement LoRA Inference and Metadata Round-Trip

**Files:**
- Create: `Flux2/eraseanything_flux2/inference.py`
- Create: `Flux2/eraseanything_flux2/tests/test_checkpoint_metadata.py`

**Interfaces:**
- Consumes: a saved LoRA directory and its `metadata.json`.
- Produces:
  - `write_metadata(path: Path, metadata: dict) -> None`
  - `load_metadata(path: Path) -> dict`
  - `generate(pipe, prompts, seeds, output_dir) -> list[Path]`

- [ ] **Step 1: Write failing metadata tests**

```python
import json
import tempfile
import unittest
from pathlib import Path

from inference import load_metadata
from inference import write_metadata


class CheckpointMetadataTest(unittest.TestCase):
    def test_metadata_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metadata.json"
            metadata = {
                "method": "eraseanything_flux2_adaptation",
                "profile": "paper_rsc_semantic_fix",
                "rsc_direction": "paper",
            }
            write_metadata(path, metadata)
            self.assertEqual(load_metadata(path), metadata)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Run the test to verify it fails**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_checkpoint_metadata -v
```

Expected: import failure for `inference`.

- [ ] **Step 3: Implement metadata and LoRA inference**

```python
import json
from pathlib import Path

import torch


def write_metadata(path: Path, metadata: dict) -> None:
    path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_metadata(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@torch.no_grad()
def generate(pipe, prompts, seeds, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, (prompt, seed) in enumerate(zip(prompts, seeds)):
        generator = torch.Generator(device=pipe.device).manual_seed(int(seed))
        image = pipe(
            prompt=prompt,
            generator=generator,
            height=512,
            width=512,
            num_inference_steps=28,
            max_sequence_length=256,
        ).images[0]
        path = output / f"{index:04d}.png"
        image.save(path)
        paths.append(path)
    return paths
```

Inference CLI implementation:

```python
import argparse
from diffusers import Flux2KleinPipeline


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--lora")
    parser.add_argument("--output", required=True)
    parser.add_argument("--prompt", default="a photo of a person")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-lora", action="store_true")
    args = parser.parse_args()

    pipe = Flux2KleinPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
    ).to("cuda:0")
    if not args.skip_lora:
        if not args.lora:
            raise ValueError("--lora is required unless --skip-lora is set")
        pipe.load_lora_weights(args.lora)
    generate(pipe, [args.prompt], [args.seed], args.output)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run metadata test and compile inference**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 -m unittest tests.test_checkpoint_metadata -v
python3 -m py_compile inference.py
```

Expected: test passes and compilation succeeds.

- [ ] **Step 5: Commit**

```bash
git add Flux2/eraseanything_flux2/inference.py \
  Flux2/eraseanything_flux2/tests/test_checkpoint_metadata.py
git commit -m "feat: add lora inference and metadata audit"
```

---

### Task 10: Run Static, Unit, GPU Smoke, and Save/Load Validation

**Files:**
- Create: `Flux2/eraseanything_flux2/README.md`
- Modify: `Flux2/eraseanything_flux2/config/config.yaml`
- Test: all files under `Flux2/eraseanything_flux2/tests/`

**Interfaces:**
- Consumes: complete package from Tasks 1-9.
- Produces: reproducible validation record and execution commands.

- [ ] **Step 1: Add a dependency and boundary audit test**

```python
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class IntegrationBoundaryTest(unittest.TestCase):
    def test_all_production_files_live_under_package(self):
        for path in ROOT.rglob("*.py"):
            self.assertTrue(path.resolve().is_relative_to(ROOT.resolve()))

    def test_readme_documents_required_commands(self):
        text = (ROOT / "README.md").read_text()
        self.assertIn("python3 -m unittest discover", text)
        self.assertIn("--max-train-steps 1", text)


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: Write the README validation commands**

```markdown
# EraseAnything FLUX.2-Klein

This directory is a self-contained FLUX.2 adaptation of EraseAnything.
It is not an official FLUX.2 implementation.

## Static checks

```bash
find . -name '*.py' -print0 | xargs -0 python3 -m py_compile
PYTHONPATH=. python3 -m unittest discover -s tests -v
```

## One-step GPU smoke

```bash
python3 train_flux2_lora.py \
  --config config/config.yaml \
  --max-train-steps 1
```

## Full training

```bash
bash train.sh
```

## Inference

```bash
python3 inference.py \
  --model model/FLUX.2-klein-4B \
  --lora logs/checkpoints/eraseanything_flux2 \
  --output logs/inference
```
```

- [ ] **Step 3: Run all non-GPU checks**

```bash
cd Flux2/eraseanything_flux2
find . -name '*.py' -print0 | xargs -0 python3 -m py_compile
PYTHONPATH=. python3 -m unittest discover -s tests -v
rg -n "flux2_edit_utils|mlp_svd|mlp_adversarial|sample2|adversarial_eval.victims" \
  --glob '*.py' .
```

Expected:

- Compilation succeeds.
- All unit tests pass.
- The `rg` command returns no production-code matches.

- [ ] **Step 4: Run the GPU smoke test**

```bash
cd Flux2/eraseanything_flux2
PYTHONPATH=. python3 train_flux2_lora.py \
  --config config/config.yaml \
  --max-train-steps 1
```

Expected:

- The FLUX.2-Klein model loads.
- LoRA attaches to ten double-block projection modules.
- The final double-block recorder produces finite selected attention.
- All four loss values are finite.
- A LoRA checkpoint and `metadata.json` are written.

- [ ] **Step 5: Run save/load and inference validation**

```bash
cd Flux2/eraseanything_flux2
python3 inference.py \
  --model model/FLUX.2-klein-4B \
  --lora logs/checkpoints/eraseanything_flux2 \
  --output logs/inference/base \
  --skip-lora
python3 inference.py \
  --model model/FLUX.2-klein-4B \
  --lora logs/checkpoints/eraseanything_flux2 \
  --output logs/inference/edited
```

Expected:

- Both commands generate images with identical prompt and seed arguments.
- Edited inference loads the LoRA without missing or unexpected keys.
- `metadata.json` contains `method=eraseanything_flux2_adaptation`.

- [ ] **Step 6: Commit**

```bash
git add Flux2/eraseanything_flux2/README.md \
  Flux2/eraseanything_flux2/config/config.yaml \
  Flux2/eraseanything_flux2/tests
git commit -m "test: validate eraseanything flux2 migration"
```
