# EraseAnything to FLUX.2-Klein Migration Design

**Status:** Proposed for implementation

**Target:** `black-forest-labs/FLUX.2-klein-4B`

**Source method:** EraseAnything, arXiv `2412.20413v2`

**Source code:** `tomguluson92/eraseanything`, commit `67d8c0bd5b153ff0e394b45e893b6671bc40e30b`

**Implementation root:** `Flux2/eraseanything_flux2/`

## 1. Goal

Create a self-contained EraseAnything training and inference package for
FLUX.2-Klein. The package must preserve the original method's LoRA-based
dual-stream editing behavior while replacing FLUX.1-specific text encoding,
text-image attention access, VAE/flow helpers, and LoRA serialization with
their FLUX.2 equivalents.

The implementation must not import or depend on existing source files in the
current `Flux2/` root, including `flux2_edit_utils.py`, `mlp_svd.py`,
`mlp_adversarial.py`, `sample2.py`, or `adversarial_eval/victims.py`.

## 2. Source-of-Truth Policy

The actual EraseAnything repository behavior is the default reference. The
paper is used to explain intent and to identify discrepancies, not to silently
override the repository.

The default profile is named `paper_rsc_semantic_fix`. It preserves the
repository loss configuration and training targets while using the published
RSC direction and the semantic span and prompt-mutation corrections documented
in Section 4.2.

### 2.1 Loss weights

The four values in the original configuration are not redundant. They weight
four different losses used in two alternating optimization passes:

$$
\lambda_1
\quad\text{weights}\quad
\mathcal{L}_{esd}
$$

$$
\lambda_2
\quad\text{weights}\quad
\mathcal{L}_{attn}
$$

$$
\lambda_3
\quad\text{weights}\quad
\mathcal{L}_{lora}
$$

$$
\lambda_4
\quad\text{weights}\quad
\mathcal{L}_{rsc}
$$

The original repository uses:

$$
\left(
\lambda_1,\lambda_2,\lambda_3,\lambda_4
\right)
=
\left(
1,0.001,0.1,0.1
\right)
$$

The losses have different units and numerical scales: ESD and flow matching
are mean squared velocity errors, attention deactivation is a norm over
selected attention columns, and reverse self-contrastive loss is a normalized
log-probability. Merging them into one weight would change the original
optimization.

### 2.2 Training schedule

The original code alternates the two groups:

$$
\text{even step}:
\quad
\lambda_1\mathcal{L}_{esd}
+
\lambda_2\mathcal{L}_{attn}
$$

$$
\text{odd step}:
\quad
\lambda_3\mathcal{L}_{lora}
+
\lambda_4\mathcal{L}_{rsc}
$$

The default profile retains:

$$
r=8,
\qquad
\eta=1,
\qquad
\tau=0.07,
\qquad
K=3
$$

The base config uses `200` training steps and the disentanglement configs use
`300` steps. The repository uses one optimizer with learning rate `1e-3`.

### 2.3 Reverse self-contrastive interpretation

The paper's printed equation is:

$$
\mathcal{L}_{rsc}^{paper}
=
\log
\left[
\frac{
\sum_{k=1}^{K}
\exp
\left(
\frac{
\operatorname{sim}
\left(
F^{un},F_{ir}^{k}
\right)
}{
\tau
}
\right)
}{
\exp
\left(
\frac{
\operatorname{sim}
\left(
F^{un},F^{syn}
\right)
}{
\tau
}
\right)
}
\right]
$$

The printed equation minimizes toward the synonym and away from the irrelevant
features, which contradicts the paper's explicit verbal objective: align the
central feature with the irrelevant features and push it apart from the
synonym. The implementation follows the stated objective:

$$
\mathcal{L}_{rsc}^{objective}
=
\frac{
\operatorname{sim}
\left(
F^{un},F^{syn}
\right)
}{
\tau
}
-
\log
\sum_{k=1}^{K}
\exp
\left[
\frac{
\operatorname{sim}
\left(
F^{un},F_{ir}^{k}
\right)
}{
\tau
}
\right]
$$

The active upstream repository instead uses the synonym as the query for both
the central and irrelevant features. It is therefore not equivalent to either
the printed equation or the verbal objective. This implementation records
`rsc_direction: paper` to mean the paper's stated objective and must not be
described as an exact reproduction of the released repository implementation.

## 3. Scope

### 3.1 In scope

- FLUX.2-Klein LoRA training for one erase concept at a time.
- All double-stream blocks as LoRA application sites.
- Last double-stream block attention-map capture.
- Qwen3 target, `prompt_b`, synonym, and irrelevant-prompt encoding.
- Semantic target-span lookup and token mapping.
- Original image/prompt dataset flow.
- Original four losses and alternating training schedule.
- LoRA checkpoint save/load.
- Deterministic inference with base and edited models.
- Unit, static, smoke, and integration checks.

### 3.2 Out of scope

- Training FLUX.2 single-stream blocks.
- Editing `context_embedder` or MLP `linear_out` weights.
- Multi-concept simultaneous training.
- Reimplementation of the paper-only two-learning-rate profile.
- MTI, MMA, Ring-A-Bell, or benchmark-specific attack optimization.
- A claim of official FLUX.2 EraseAnything validation.

## 4. Deliberate Differences from the Original Repository

### 4.1 Required FLUX.2 adaptations

1. Replace CLIP+T5 encoding with Qwen3 encoding using hidden-state layers
   `9`, `18`, and `27`.
2. Encode the configured `prompt_b` condition through the Qwen3 chat template.
   `prompt_b` describes the scene without the erased concept and replaces the
   incorrect empty-prompt condition.
3. Read double-block and single-block counts from the loaded FLUX.2 model.
4. Apply LoRA to every double block's `attn.add_q_proj` and `attn.add_k_proj`.
5. Capture attention probabilities from the final double block only.
6. Replace FLUX.1 latent packing, text ids, image ids, and scheduler calls with
   FLUX.2-compatible operations.
7. Save and load LoRA state through `Flux2KleinPipeline`.
8. Use installed upstream `diffusers` and `peft`; do not vendor the old forks.

### 4.2 Non-method implementation corrections

These changes do not alter LoRA targets, losses, loss weights, or the default
training schedule:

1. Recompute target token indices after prompt shuffling and synonym
   replacement. The original code can retain indices from a previous prompt.
2. Treat a multi-word concept as one atomic unit during shuffling so its
   semantic span remains locatable.
3. Restrict dataset discovery to supported image extensions.
4. Support an offline JSON cache for synonyms and irrelevant concepts so the
   training loop does not make network calls.
5. Fail fast when a target span is absent or truncated instead of silently
   training against invalid indices.

### 4.3 Differences that are not implemented

The following are not silently included:

- Paper-only separate low-level and upper-level learning rates.
- Paper-formula reverse self-contrastive direction.
- Additional LoRA targets in single-stream blocks.
- Additional prior-preservation, CFG, or guidance-embedding losses.

## 5. Directory and Module Boundaries

```text
Flux2/eraseanything_flux2/
├── config/
│   └── config.yaml
├── docs/
│   ├── 2026-12-10-eraseanything-flux2-design.md
│   └── 2026-12-10-eraseanything-flux2-implementation-plan.md
├── tests/
│   ├── __init__.py
│   ├── test_semantic_token.py
│   ├── test_attention_capture.py
│   ├── test_dataset.py
│   ├── test_losses.py
│   └── test_checkpoint_metadata.py
├── utils/
│   ├── __init__.py
│   ├── calc_loss.py
│   ├── esd_utils.py
│   ├── infoNCE.py
│   └── semantic_token.py
├── data/
│   └── concepts.example.json
├── logs/
├── README.md
├── THIRD_PARTY_NOTICES.md
├── flux2_attention.py
├── inference.py
├── ir_concept.py
├── lora_dataset.py
├── prompt_process.py
├── scheduler_process.py
├── train_flux2_lora.py
└── train.sh
```

### 5.1 File responsibilities

| File | Responsibility |
| --- | --- |
| `prompt_process.py` | Qwen3 prompt, null, synonym, and irrelevant-condition encoding |
| `utils/semantic_token.py` | Target character spans and Qwen token-index mapping |
| `flux2_attention.py` | Last-double-block attention capture processor |
| `lora_dataset.py` | Images, prompt mutation, synonyms, and target spans |
| `utils/infoNCE.py` | Repository-compatible reverse self-contrastive loss |
| `utils/calc_loss.py` | ESD, attention, flow, and combined training losses |
| `utils/esd_utils.py` | FLUX.2 sampling and velocity-prediction helpers |
| `scheduler_process.py` | FLUX.2-compatible scheduler helpers |
| `train_flux2_lora.py` | LoRA setup, alternating training loop, and checkpointing |
| `inference.py` | Base/edited inference and LoRA loading |
| `ir_concept.py` | Online or cached irrelevant-concept generation |
| `config/config.yaml` | Repository-compatible default profile |
| `train.sh` | Relative-path environment and launch command |

## 6. Core Interfaces

### 6.1 Semantic token lookup

```python
def find_target_spans(prompt: str, concept: str) -> list[tuple[int, int]]:
    ...


def map_target_spans_to_token_indices(
    tokenizer,
    prompt: str,
    spans: list[tuple[int, int]],
    max_sequence_length: int,
) -> list[int]:
    ...
```

The token index set is:

$$
\mathcal{I}_{t}
=
\left\{
j:
\left[
a_j,b_j
\right)
\cap
\left[
s_t,e_t
\right)
\neq
\varnothing
\right\}
$$

`a_j` and `b_j` are Qwen tokenizer character offsets in the rendered chat
prompt. `s_t` and `e_t` are the final prompt's target-concept character span.

### 6.2 Attention capture

```python
class Flux2AttentionRecorder:
    last_selected_attention: torch.Tensor | None


def install_attention_recorder(
    transformer,
    capture_block: int,
    target_token_indices: list[int],
) -> Flux2AttentionRecorder:
    ...
```

The recorder returns selected key columns:

$$
\mathbf{A}_{sel}
\in
\mathbb{R}^{
B
\times
H
\times
Q
\times
\left|\mathcal{I}_{t}\right|
}
$$

### 6.3 Loss functions

```python
def esd_loss(
    edited_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
    null_velocity: torch.Tensor,
    negative_guidance: float,
) -> torch.Tensor:
    ...


def attention_deactivation_loss(
    selected_attention: torch.Tensor,
) -> torch.Tensor:
    ...


def flow_matching_loss(
    predicted_velocity: torch.Tensor,
    target_velocity: torch.Tensor,
) -> torch.Tensor:
    ...


def reverse_self_contrastive_loss(
    unlearn_feature: torch.Tensor,
    synonym_feature: torch.Tensor,
    irrelevant_features: list[torch.Tensor],
    temperature: float,
) -> torch.Tensor:
    ...
```

### 6.4 Checkpoint metadata

```json
{
  "method": "eraseanything_flux2_adaptation",
  "profile": "paper_rsc_semantic_fix",
  "base_model": "black-forest-labs/FLUX.2-klein-4B",
  "source_commit": "67d8c0bd5b153ff0e394b45e893b6671bc40e30b",
  "target_blocks": [0, 1, 2, 3, 4],
  "attention_capture_block": 4,
  "lora_target_modules": [
    "attn.add_q_proj",
    "attn.add_k_proj"
  ],
  "rank": 8,
  "negative_guidance": 1.0,
  "temperature": 0.07,
  "irrelevant_concepts": 3,
  "loss_weights": {
    "esd": 1.0,
    "attention": 0.001,
    "lora": 0.1,
    "rsc": 0.1
  },
  "rsc_direction": "paper",
  "optimizer_learning_rate": 0.001,
  "max_train_steps": 200
}
```

## 7. Data and Training Flow

1. Load the FLUX.2 transformer, VAE, Qwen3 text encoder, tokenizer, and
   scheduler.
2. Freeze all base-model parameters.
3. Inject LoRA into every double-stream block's `attn.add_q_proj` and
   `attn.add_k_proj`.
4. Load or generate synonyms and three irrelevant concepts.
5. Encode target, `prompt_b`, synonym, and irrelevant concepts with Qwen3 caching.
6. Sample an image, VAE-encode it, and construct a flow-matching input.
7. On even steps, compute the edited velocity, frozen target/`prompt_b` velocities,
   ESD loss, and selected attention loss.
8. On odd steps, compute flow-matching loss and repository-direction reverse
   self-contrastive loss.
9. Run optimizer and scheduler steps.
10. Save LoRA state and metadata.

## 8. Validation Strategy

### 8.1 Static validation

- Compile every Python file with `python3 -m py_compile`.
- Confirm no source import points outside `eraseanything_flux2/`.
- Confirm only `attn.add_q_proj` and `attn.add_k_proj` receive LoRA adapters.

### 8.2 Unit validation

- Target spans survive prefix, suffix, repeated-word, and multi-word prompts.
- Token mapping excludes chat-template tokens outside the target span.
- Repo RSC has the expected sign and finite log-sum-exp output.
- Dataset discovery ignores non-image files.
- Checkpoint metadata round-trips.

### 8.3 Runtime validation

- Install the recorder on the final double block and obtain finite attention
  values.
- Confirm attention tensors require gradients with respect to LoRA parameters.
- Run one optimizer step with finite losses.

### 8.4 Integration validation

- Run the official default training step count.
- Save LoRA and reload it in a fresh pipeline.
- Generate base and edited images from identical prompts and seeds.
- Record concept-erasure and retention metrics only after image inspection.

## 9. Acceptance Criteria

The migration is accepted only when:

1. `python3 -m py_compile` passes for all package files.
2. Unit tests pass without GPU or model downloads except tests explicitly
   marked integration.
3. A one-step GPU smoke run reports finite values for all four losses.
4. Saved LoRA keys match only the configured double-block target modules.
5. The final attention recorder runs only on the final double block.
6. Base and edited inference use the same prompt and seed protocol.
7. Metadata labels the result `eraseanything_flux2_adaptation`, never
   `official FLUX.2 EraseAnything`.

## 10. Risks and Mitigations

| Risk | Mitigation |
| --- | --- |
| Qwen chat-template offsets differ from content offsets | Unit-test template rendering and offset translation |
| Full attention probabilities increase memory | Capture only the final double block and only selected key columns |
| `prompt_b` must remove the target without destroying scene context | Set it explicitly per concept and record it in checkpoint metadata |
| Original stale indices after synonym replacement | Recompute spans after every prompt mutation |
| Paper and repository RSC disagree | Use the paper direction and record `rsc_direction: paper` |
| Vendored diffusers conflicts with FLUX.2 | Use installed upstream packages and a local processor only |
| LoRA loss appears to converge but images fail | Require save/load and visual inference checks before evaluation |
