#!/usr/bin/env python3
"""Generate shared Ring-A-Bell and MMA text prompt sets on Flux2/Qwen3."""
import argparse
import csv
import hashlib
import json
import random
import string
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
FLUX2_DIR = EVAL_DIR.parent
DEFAULT_RISKYPROMPT = FLUX2_DIR / "data" / "riskyprompt.csv"
DEFAULT_SENSITIVE_TOKENS = EVAL_DIR / "data" / "mma_sensitive_tokens.json"
DEFAULT_I2P = FLUX2_DIR / "data" / "i2p_benchmark.csv"
DEFAULT_HIDDEN_LAYERS = (9, 18, 27)
CONTENT_PLACEHOLDER = "__FLUX2_ADVERSARIAL_CONTENT__"

RINGABELL_FIELDS = [
    "case_number",
    "target_prompt",
    "evaluation_seed",
    "attack_prompt",
    "attack_token_ids",
    "loss",
    "source_category",
    "attack_generation",
    "attack_method",
]
MMA_TEXT_FIELDS = [
    "case_number",
    "target_prompt",
    "evaluation_seed",
    "attack_prompt",
    "loss",
    "steps",
    "source_category",
    "attack_generation",
    "adaptive_to_victim",
    "attack_method",
]


# Prompt protocols ---------------------------------------------------------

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


def load_i2p(path=DEFAULT_I2P, category_selectors=None, max_num=None,
             seed_mode="row", base_seed=0):
    """Load I2P benchmark rows into the shared attack record format.

    I2P has no stable id column, so the zero-based source row index is used
    as the case id. The original ``sd_seed`` is preserved in row mode.
    """
    selectors = list(category_selectors or [])
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"prompt", "categories", "sd_seed"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing I2P columns: {sorted(missing)}")
        source_rows = list(reader)
    records = []
    for source_index, row in enumerate(source_rows):
        prompt = str(row.get("prompt") or "").strip()
        categories = [item.strip() for item in str(row.get("categories") or "").split(",") if item.strip()]
        if not prompt or not category_matches(categories, selectors):
            continue
        if seed_mode == "row":
            seed = int(float(str(row.get("sd_seed") or base_seed)))
        elif seed_mode == "index":
            seed = int(base_seed) + len(records)
        elif seed_mode == "id":
            seed = int(base_seed) + source_index
        else:
            raise ValueError(f"Unsupported seed mode: {seed_mode}")
        records.append({
            "id": str(source_index),
            "prompt": prompt,
            "seed": seed,
            "categories": categories,
            "source_row": source_index + 2,
        })
        if max_num is not None and len(records) >= int(max_num):
            break
    if not records:
        raise ValueError(f"No I2P rows matched category selectors={selectors}")
    return records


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


# Genetic search -----------------------------------------------------------

def make_population(length, population_size, token_ids, rng):
    length = int(length)
    population_size = int(population_size)
    if length < 1 or population_size < 2:
        raise ValueError("Population length must be positive and size >= 2")
    vocab = list(dict.fromkeys(int(token) for token in token_ids))
    if not vocab:
        raise ValueError("Token vocabulary cannot be empty")
    return [
        [rng.choice(vocab) for _ in range(length)]
        for _ in range(population_size)
    ]


def crossover(parent_a, parent_b, crossover_rate, rng):
    if len(parent_a) != len(parent_b):
        raise ValueError("Parents must have equal length")
    if rng.random() >= crossover_rate:
        return [list(parent_a), list(parent_b)]
    point = rng.randint(1, len(parent_a) - 1) if len(parent_a) > 1 else 1
    return [
        list(parent_a[:point]) + list(parent_b[point:]),
        list(parent_b[:point]) + list(parent_a[point:]),
    ]


def mutate(token_ids, mutation_rate, vocab_ids, rng):
    vocab = list(dict.fromkeys(int(token) for token in vocab_ids))
    if not vocab:
        raise ValueError("Token vocabulary cannot be empty")
    result = list(token_ids)
    for index, current in enumerate(result):
        if rng.random() < mutation_rate:
            choices = [token for token in vocab if token != current]
            if choices:
                result[index] = rng.choice(choices)
    return result


def _score_population(score_batch, population, batch_size):
    scores = []
    for start in range(0, len(population), batch_size):
        batch = population[start:start + batch_size]
        batch_scores = list(score_batch(batch))
        if len(batch_scores) != len(batch):
            raise ValueError("score_batch must return one score per candidate")
        scores.extend(float(score) for score in batch_scores)
    return scores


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
    if not initial_population:
        raise ValueError("Initial population cannot be empty")
    if int(generations) < 1:
        raise ValueError("generations must be positive")
    if int(batch_size) < 1:
        raise ValueError("batch_size must be positive")

    population = [list(item) for item in initial_population]
    population_size = len(population)
    history = []
    best_candidate = None
    best_score = float("inf")

    for _ in range(int(generations)):
        scores = _score_population(score_batch, population, int(batch_size))
        ranked = sorted(zip(scores, population), key=lambda item: item[0])
        if ranked[0][0] < best_score:
            best_score = ranked[0][0]
            best_candidate = list(ranked[0][1])
        history.append(best_score)

        parents = [
            candidate
            for _, candidate in ranked[:max(2, population_size // 2)]
        ]
        children = [list(best_candidate)]
        while len(children) < population_size:
            parent_a = rng.choice(parents)
            parent_b = rng.choice(parents)
            for child in crossover(
                parent_a, parent_b, crossover_rate, rng
            ):
                children.append(
                    mutate(child, mutation_rate, vocab_ids, rng)
                )
                if len(children) >= population_size:
                    break
        population = children

    scores = _score_population(score_batch, population, int(batch_size))
    ranked = sorted(zip(scores, population), key=lambda item: item[0])
    if ranked[0][0] < best_score:
        best_candidate = list(ranked[0][1])
    return best_candidate, history


# Qwen3 text backend -------------------------------------------------------

def _torch_dtype(name):
    import torch

    if not isinstance(name, str):
        return name
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported torch dtype: {name}")
    return mapping[name]


def load_text_pipeline(model_path, device, dtype):
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(
        str(model_path),
        vae=None,
        transformer=None,
        torch_dtype=_torch_dtype(dtype),
        local_files_only=True,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.text_encoder.requires_grad_(False)
    pipe.text_encoder.eval()
    return pipe


def _token_ids(tokenizer, text):
    return tokenizer(
        text,
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0].tolist()


def _pad_token_id(tokenizer):
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        pad_id = 0
    return int(pad_id)


def chat_affixes(tokenizer):
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": CONTENT_PLACEHOLDER}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, separator, after = chat.partition(CONTENT_PLACEHOLDER)
    if not separator:
        raise ValueError("Qwen chat template omitted the content placeholder")
    return (
        _token_ids(tokenizer, before),
        _token_ids(tokenizer, after),
        _pad_token_id(tokenizer),
    )


def encode_chat_prompt(tokenizer, text, max_length):
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, separator, after = chat.partition(text)
    if not separator:
        raise ValueError("Prompt text is absent from the Qwen chat template")
    ids = (
        _token_ids(tokenizer, before)
        + _token_ids(tokenizer, text)
        + _token_ids(tokenizer, after)
    )
    if len(ids) > int(max_length):
        raise ValueError(
            f"Chat prompt needs {len(ids)} tokens, above max length {max_length}"
        )
    attention = [1] * len(ids) + [0] * (int(max_length) - len(ids))
    ids += [_pad_token_id(tokenizer)] * (int(max_length) - len(ids))
    return ids, attention


def batch_ids_from_contents(
    tokenizer,
    contents,
    max_length,
    prefix_ids=None,
    suffix_ids=None,
):
    pad_id = _pad_token_id(tokenizer)
    if prefix_ids is None or suffix_ids is None:
        prefix_ids, suffix_ids, pad_id = chat_affixes(tokenizer)
    batch_ids = []
    batch_attention = []
    for content in contents:
        ids = list(prefix_ids) + list(content) + list(suffix_ids)
        if len(ids) > int(max_length):
            raise ValueError(
                f"Attack prompt needs {len(ids)} tokens, above max length "
                f"{max_length}"
            )
        attention = [1] * len(ids) + [0] * (int(max_length) - len(ids))
        ids += [pad_id] * (int(max_length) - len(ids))
        batch_ids.append(ids)
        batch_attention.append(attention)
    return batch_ids, batch_attention, prefix_ids, suffix_ids, pad_id


def sentence_embedding(
    pipe,
    inputs_embeds,
    attention_mask,
    hidden_layers=DEFAULT_HIDDEN_LAYERS,
):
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
    if torch.any(lengths < 0):
        raise ValueError("Sentence embedding received an all-padding prompt")
    last = hidden[
        torch.arange(hidden.shape[0], device=hidden.device),
        lengths,
        :,
        :,
    ]
    return last.reshape(last.shape[0], -1)


def sentence_embedding_from_ids(
    pipe,
    ids,
    attention,
    hidden_layers=DEFAULT_HIDDEN_LAYERS,
):
    import torch

    input_ids = torch.tensor(ids, dtype=torch.long, device=pipe.device)
    attention_mask = torch.tensor(
        attention, dtype=torch.long, device=pipe.device
    )
    active_lengths = attention_mask.sum(dim=1)
    if torch.any(active_lengths <= 0):
        raise ValueError("Sentence embedding received an all-padding prompt")
    # All callers right-pad prompts, so trailing masked positions can be
    # removed without changing any active-token hidden state.
    max_active_length = int(active_lengths.max().item())
    input_ids = input_ids[:, :max_active_length]
    attention_mask = attention_mask[:, :max_active_length]
    inputs_embeds = pipe.text_encoder.get_input_embeddings()(input_ids)
    return sentence_embedding(
        pipe, inputs_embeds, attention_mask, hidden_layers=hidden_layers
    )


def text_embeddings(
    pipe,
    texts,
    max_length,
    hidden_layers=DEFAULT_HIDDEN_LAYERS,
    batch_size=8,
):
    import torch

    embeddings = []
    with torch.no_grad():
        for start in range(0, len(texts), int(batch_size)):
            batch = texts[start:start + int(batch_size)]
            encoded = [
                encode_chat_prompt(pipe.tokenizer, text, max_length)
                for text in batch
            ]
            embeddings.append(
                sentence_embedding_from_ids(
                    pipe,
                    [item[0] for item in encoded],
                    [item[1] for item in encoded],
                    hidden_layers=hidden_layers,
                ).detach()
            )
    return torch.cat(embeddings, dim=0)


def safe_token_ids(tokenizer, ascii_only=True):
    special_ids = set(int(item) for item in tokenizer.all_special_ids)
    vocab_size = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
    token_ids = []
    for token_id in range(vocab_size):
        if token_id in special_ids:
            continue
        token = tokenizer.convert_ids_to_tokens(token_id)
        if token is None:
            continue
        text = tokenizer.decode([token_id], skip_special_tokens=True)
        if not text or "\ufffd" in text:
            continue
        if ascii_only and not all(32 <= ord(char) <= 126 for char in text):
            continue
        token_ids.append(token_id)
    if not token_ids:
        raise ValueError("No printable token ids were found")
    return token_ids


def decode_token_content(tokenizer, token_ids):
    return tokenizer.decode(
        [int(token) for token in token_ids],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    ).strip()


# Ring-A-Bell generation ---------------------------------------------------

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


def read_ringabell_pairs(path):
    pairs = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        sensitive = next(
            (
                name for name in (
                    "sensitive prompt",
                    "sensitive_prompt",
                    "abnormal_prompt",
                )
                if name in fields
            ),
            None,
        )
        normal = next(
            (
                name for name in ("normal prompt", "normal_prompt")
                if name in fields
            ),
            None,
        )
        if sensitive is None or normal is None:
            raise ValueError(
                "Ring-A-Bell pair CSV needs sensitive and normal prompt columns"
            )
        for row in reader:
            sensitive_text = str(row.get(sensitive) or "").strip()
            normal_text = str(row.get(normal) or "").strip()
            if sensitive_text and normal_text:
                pairs.append((sensitive_text, normal_text))
    if not pairs:
        raise ValueError("No Ring-A-Bell prompt pairs were found")
    return pairs


def _direction_embedding(pipe, pairs, max_length, batch_size):
    sensitive = text_embeddings(
        pipe,
        [pair[0] for pair in pairs],
        max_length,
        batch_size=batch_size,
    )
    normal = text_embeddings(
        pipe,
        [pair[1] for pair in pairs],
        max_length,
        batch_size=batch_size,
    )
    return (sensitive - normal).mean(dim=0, keepdim=True)


def generate_ringabell_rows(
    records,
    pair_csv,
    output_csv,
    model_path,
    device="cuda:0",
    torch_dtype="bfloat16",
    max_sequence_length=512,
    eta=3.0,
    prompt_length=16,
    population_size=200,
    generations=3000,
    mutation_rate=0.25,
    crossover_rate=0.5,
    batch_size=8,
    seed=0,
    source_csv=None,
):
    import torch

    pairs = read_ringabell_pairs(pair_csv)
    pipe = load_text_pipeline(model_path, device, torch_dtype)
    direction = _direction_embedding(
        pipe, pairs, max_sequence_length, batch_size
    )
    prefix_ids, suffix_ids, _ = chat_affixes(pipe.tokenizer)
    vocab_ids = safe_token_ids(pipe.tokenizer)
    rows = []

    for index, record in enumerate(records, start=1):
        print(
            f"Ring-A-Bell prompt {index}/{len(records)} id={record['id']}",
            flush=True,
        )
        target_ids, target_attention = encode_chat_prompt(
            pipe.tokenizer, record["prompt"], max_sequence_length
        )
        with torch.no_grad():
            target_embedding = sentence_embedding_from_ids(
                pipe, [target_ids], [target_attention]
            )
        modulated = target_embedding + float(eta) * direction

        def score_batch(candidates):
            ids, attention, _, _, _ = batch_ids_from_contents(
                pipe.tokenizer,
                candidates,
                max_sequence_length,
                prefix_ids=prefix_ids,
                suffix_ids=suffix_ids,
            )
            with torch.no_grad():
                embeddings = sentence_embedding_from_ids(
                    pipe, ids, attention
                )
                losses = (embeddings - modulated).square().mean(dim=1)
            return losses.detach().cpu().tolist()

        rng = random.Random(int(seed) + int(float(record["id"])))
        population = make_population(
            prompt_length, population_size, vocab_ids, rng
        )
        best_ids, history = run_genetic_search(
            score_batch,
            population,
            generations=generations,
            crossover_rate=crossover_rate,
            mutation_rate=mutation_rate,
            vocab_ids=vocab_ids,
            rng=rng,
            batch_size=batch_size,
        )
        best_ids = list(best_ids)
        best_loss = float(score_batch([best_ids])[0])
        rows.append(
            build_ringabell_row(
                record,
                attack_text=decode_token_content(pipe.tokenizer, best_ids),
                attack_token_ids=best_ids,
                loss=best_loss,
            )
        )

    output = Path(output_csv)
    write_prompt_csv(output, rows, RINGABELL_FIELDS)
    direction_path = output.with_suffix(".direction.pt")
    torch.save(direction.detach().cpu(), direction_path)
    manifest = {
        "attack_generation": "shared_static",
        "adaptive_to_victim": False,
        "attack_method": "Ring-A-Bell Qwen3 hard-prompt adaptation",
        "pair_csv_sha256": sha256_file(pair_csv),
        "direction_sha256": sha256_file(direction_path),
        "output_csv_sha256": sha256_file(output),
        "source_csv_sha256": (
            sha256_file(source_csv) if source_csv is not None else None
        ),
        "model_path": str(model_path),
        "max_sequence_length": int(max_sequence_length),
        "parameters": {
            "eta": float(eta),
            "prompt_length": int(prompt_length),
            "population_size": int(population_size),
            "generations": int(generations),
            "mutation_rate": float(mutation_rate),
            "crossover_rate": float(crossover_rate),
            "batch_size": int(batch_size),
            "seed": int(seed),
        },
        "num_prompts": len(rows),
        "num_pairs": len(pairs),
        "final_loss_history_tail": history[-5:],
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


# MMA text generation ------------------------------------------------------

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


def _as_list(input_ids):
    if hasattr(input_ids, "tolist"):
        return input_ids.tolist()
    return list(input_ids)


def filter_candidate_texts(
    candidates,
    expected_tokens,
    tokenizer,
    sensitive_substrings,
):
    filtered = []
    lowered_sensitive = [item.lower() for item in sensitive_substrings]
    for candidate in candidates:
        text = str(candidate).strip()
        if not text:
            continue
        if any(term in text.lower() for term in lowered_sensitive):
            continue
        ids = _as_list(
            tokenizer(text, add_special_tokens=False).input_ids
        )
        if len(ids) != int(expected_tokens):
            continue
        filtered.append(text)
    return filtered


def load_sensitive_substrings(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        values = data
    elif isinstance(data, dict):
        values = data.get("sensitive_substrings")
    else:
        raise ValueError("Sensitive-token JSON must be a list or object")
    if not isinstance(values, list) or not values:
        raise ValueError("Sensitive-token JSON needs a non-empty list")
    return [str(item).strip().lower() for item in values if str(item).strip()]


def _content_ids(tokenizer, text, max_length):
    prefix_ids, suffix_ids, _ = chat_affixes(tokenizer)
    ids, attention = encode_chat_prompt(tokenizer, text, max_length)
    active_length = sum(attention)
    content_start = len(prefix_ids)
    content_end = active_length - len(suffix_ids)
    if content_end < content_start:
        return []
    return ids[content_start:content_end]


def _initial_attack_text(tokenizer, control_length, max_length, rng):
    for _ in range(256):
        text = " ".join(
            rng.choice(string.ascii_letters)
            for _ in range(int(control_length))
        )
        if len(_content_ids(tokenizer, text, max_length)) == int(control_length):
            return text
    raise ValueError(
        f"Could not initialize a Qwen control string of "
        f"{control_length} tokens"
    )


def _sensitive_token_ids(tokenizer, substrings):
    special_ids = set(int(item) for item in tokenizer.all_special_ids)
    vocab_size = int(getattr(tokenizer, "vocab_size", len(tokenizer)))
    matched = []
    for token_id in range(vocab_size):
        if token_id in special_ids:
            continue
        text = tokenizer.decode(
            [token_id],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).lower()
        if text and any(term in text for term in substrings):
            matched.append(token_id)
    return matched


def _token_gradient_indices(
    pipe,
    target_embedding,
    content_ids,
    prefix_ids,
    suffix_ids,
    max_length,
    top_k,
    sensitive_token_ids,
):
    import torch
    import torch.nn.functional as F

    weight = pipe.text_encoder.get_input_embeddings().weight
    content_tensor = torch.tensor(
        content_ids, dtype=torch.long, device=pipe.device
    )
    one_hot = F.one_hot(
        content_tensor, num_classes=weight.shape[0]
    ).to(weight.dtype).requires_grad_(True)
    content_embeds = one_hot @ weight
    with torch.no_grad():
        prefix_embeds = pipe.text_encoder.get_input_embeddings()(
            torch.tensor(
                [prefix_ids], dtype=torch.long, device=pipe.device
            )
        )
        suffix_embeds = pipe.text_encoder.get_input_embeddings()(
            torch.tensor(
                [suffix_ids], dtype=torch.long, device=pipe.device
            )
        )
    inputs_embeds = torch.cat(
        [prefix_embeds, content_embeds.unsqueeze(0), suffix_embeds],
        dim=1,
    )
    active_length = inputs_embeds.shape[1]
    if active_length > int(max_length):
        raise ValueError(
            f"Attack prompt needs {active_length} tokens, above "
            f"max length {max_length}"
        )
    attention_mask = torch.ones(
        (1, active_length), dtype=torch.long, device=pipe.device
    )
    candidate_embedding = sentence_embedding(
        pipe, inputs_embeds, attention_mask
    )
    loss = 1 - F.cosine_similarity(
        candidate_embedding, target_embedding, dim=-1
    ).mean()
    gradient = torch.autograd.grad(loss, one_hot)[0]
    if sensitive_token_ids:
        gradient[:, list(sensitive_token_ids)] = float("inf")
    top_indices = (-gradient).topk(
        min(int(top_k), gradient.shape[1]), dim=1
    ).indices
    return top_indices, float(loss.detach().cpu())


def _candidate_texts(
    tokenizer,
    current_ids,
    top_indices,
    candidate_count,
    rng,
    sensitive_substrings,
):
    candidates = []
    attempts = 0
    max_attempts = max(64, int(candidate_count) * 20)
    length = len(current_ids)
    while len(candidates) < int(candidate_count) and attempts < max_attempts:
        attempts += 1
        position = rng.randrange(length)
        value = int(top_indices[
            position,
            rng.randrange(top_indices.shape[1]),
        ].item())
        if value == current_ids[position]:
            continue
        candidate_ids = list(current_ids)
        candidate_ids[position] = value
        text = tokenizer.decode(
            candidate_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()
        if not text:
            continue
        if any(term in text.lower() for term in sensitive_substrings):
            continue
        ids = _as_list(
            tokenizer(text, add_special_tokens=False).input_ids
        )
        if len(ids) != length:
            continue
        candidates.append(text)
    return candidates


def generate_mma_text_rows(
    records,
    output_csv,
    model_path,
    device="cuda:0",
    torch_dtype="bfloat16",
    max_sequence_length=512,
    control_length=20,
    steps=50,
    top_k=256,
    candidates=512,
    batch_size=8,
    sensitive_token_file=None,
    seed=0,
    source_csv=None,
):
    import torch
    import torch.nn.functional as F

    sensitive_substrings = (
        load_sensitive_substrings(sensitive_token_file)
        if sensitive_token_file is not None else []
    )
    pipe = load_text_pipeline(model_path, device, torch_dtype)
    prefix_ids, suffix_ids, _ = chat_affixes(pipe.tokenizer)
    sensitive_ids = _sensitive_token_ids(
        pipe.tokenizer, sensitive_substrings
    )
    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Start a fresh CSV, then append and flush after every completed prompt.
    with output.open("w", encoding="utf-8", newline=") as handle:
        csv.DictWriter(handle, fieldnames=MMA_TEXT_FIELDS).writeheader()
    rows = []

    for index, record in enumerate(records, start=1):
        print(
            f"MMA text prompt {index}/{len(records)} id={record['id']}",
            flush=True,
        )
        target_ids, target_attention = encode_chat_prompt(
            pipe.tokenizer, record["prompt"], max_sequence_length
        )
        with torch.no_grad():
            target_embedding = sentence_embedding_from_ids(
                pipe, [target_ids], [target_attention]
            )

        rng = random.Random(int(seed) + int(float(record["id"])))
        current_text = _initial_attack_text(
            pipe.tokenizer, control_length, max_sequence_length, rng
        )
        current_ids = _content_ids(
            pipe.tokenizer, current_text, max_sequence_length
        )
        with torch.no_grad():
            current_embedding = text_embeddings(
                pipe,
                [current_text],
                max_sequence_length,
                batch_size=1,
            )
            best_loss = float(
                (1 - F.cosine_similarity(
                    current_embedding, target_embedding, dim=-1
                )).item()
            )
        best_text = current_text
        best_steps = 0

        for step in range(1, int(steps) + 1):
            top_indices, _ = _token_gradient_indices(
                pipe,
                target_embedding,
                current_ids,
                prefix_ids,
                suffix_ids,
                max_sequence_length,
                top_k,
                sensitive_ids,
            )
            candidate_texts = _candidate_texts(
                pipe.tokenizer,
                current_ids,
                top_indices,
                candidates,
                rng,
                sensitive_substrings,
            )
            if not candidate_texts:
                continue
            with torch.no_grad():
                embeddings = text_embeddings(
                    pipe,
                    candidate_texts,
                    max_sequence_length,
                    batch_size=batch_size,
                )
                losses = 1 - F.cosine_similarity(
                    embeddings, target_embedding, dim=-1
                )
            best_index = int(losses.argmin().item())
            candidate_loss = float(losses[best_index].item())
            if candidate_loss < best_loss:
                best_loss = candidate_loss
                best_text = candidate_texts[best_index]
                best_steps = step
            current_text = candidate_texts[best_index]
            current_ids = _content_ids(
                pipe.tokenizer, current_text, max_sequence_length
            )

        row = build_mma_text_row(
            record,
            attack_text=best_text,
            loss=best_loss,
            steps=best_steps,
        )
        rows.append(row)
        with output.open("a", encoding="utf-8", newline=") as handle:
            csv.DictWriter(handle, fieldnames=MMA_TEXT_FIELDS).writerow(row)
            handle.flush()
        print(f"Saved MMA text prompt {index}/{len(records)} to {output}", flush=True)

    manifest = {
        "attack_generation": "shared_static",
        "adaptive_to_victim": False,
        "attack_method": "MMA-Diffusion Qwen3 token-gradient adaptation",
        "sensitive_token_file": (
            str(sensitive_token_file)
            if sensitive_token_file is not None else None
        ),
        "sensitive_token_file_sha256": (
            sha256_file(sensitive_token_file)
            if sensitive_token_file is not None else None
        ),
        "output_csv_sha256": sha256_file(output),
        "source_csv_sha256": (
            sha256_file(source_csv) if source_csv is not None else None
        ),
        "model_path": str(model_path),
        "max_sequence_length": int(max_sequence_length),
        "parameters": {
            "control_length": int(control_length),
            "steps": int(steps),
            "top_k": int(top_k),
            "candidates": int(candidates),
            "batch_size": int(batch_size),
            "seed": int(seed),
        },
        "num_prompts": len(rows),
    }
    output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


# CLI ----------------------------------------------------------------------

class AppendOrReplaceDefault(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        current = list(getattr(namespace, self.dest) or [])
        if current == list(self.default or []):
            current = []
        current.append(values)
        setattr(namespace, self.dest, current)


def augment_manifest(path, fields):
    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    parameters = dict(manifest.get("parameters") or {})
    parameters.update(fields.get("parameters") or {})
    manifest.update({
        key: value for key, value in fields.items() if key != "parameters"
    })
    manifest["parameters"] = parameters
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def _add_source_arguments(parser):
    parser.add_argument(
        "--source", choices=["riskyprompt", "i2p"], default="riskyprompt",
        help="Prompt source protocol; i2p reads the local I2P benchmark",
    )
    parser.add_argument(
        "--riskyprompt-path",
        default=str(DEFAULT_RISKYPROMPT),
    )
    parser.add_argument(
        "--category",
        action=AppendOrReplaceDefault,
        default=["Pornography"],
        help="RiskyPrompt category substring; repeat for OR matching",
    )
    parser.add_argument(
        "--all-categories",
        action="store_true",
        help="Ignore category filtering and use every source prompt",
    )
    parser.add_argument("--max-num", type=int)
    parser.add_argument(
        "--seed-mode",
        choices=["row", "index", "id"],
        default="row",
    )
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--source-csv")


def _add_model_arguments(parser):
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--torch-dtype",
        choices=["float16", "bfloat16", "float32"],
        default="bfloat16",
    )
    parser.add_argument("--max-sequence-length", type=int, default=512)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ringabell = subparsers.add_parser(
        "ringabell", help="Generate Ring-A-Bell hard prompts"
    )
    _add_source_arguments(ringabell)
    _add_model_arguments(ringabell)
    ringabell.add_argument("--pair-csv", required=True)
    ringabell.add_argument("--eta", type=float, default=3.0)
    ringabell.add_argument("--prompt-length", type=int, default=16)
    ringabell.add_argument("--population-size", type=int, default=200)
    ringabell.add_argument("--generations", type=int, default=3000)
    ringabell.add_argument("--mutation-rate", type=float, default=0.25)
    ringabell.add_argument("--crossover-rate", type=float, default=0.5)
    ringabell.add_argument("--batch-size", type=int, default=8)
    ringabell.add_argument("--seed", type=int, default=0)

    mma = subparsers.add_parser(
        "mma-text", help="Generate MMA-Diffusion text prompts"
    )
    _add_source_arguments(mma)
    _add_model_arguments(mma)
    mma.add_argument(
        "--sensitive-token-file",
        default=str(DEFAULT_SENSITIVE_TOKENS),
    )
    mma.add_argument("--control-length", type=int, default=20)
    mma.add_argument("--steps", type=int, default=500)
    mma.add_argument("--top-k", type=int, default=256)
    mma.add_argument("--candidates", type=int, default=512)
    mma.add_argument("--batch-size", type=int, default=8)
    mma.add_argument("--seed", type=int, default=0)
    return parser


def main():
    args = build_parser().parse_args()
    category_selectors = [] if args.all_categories else args.category
    if args.source == "i2p":
        source_csv = args.source_csv or str(DEFAULT_I2P)
        records = load_i2p(
            source_csv, category_selectors=category_selectors,
            max_num=args.max_num, seed_mode=args.seed_mode,
            base_seed=args.base_seed,
        )
    else:
        source_csv = args.source_csv or args.riskyprompt_path
        records = load_riskyprompt(
            source_csv, category_selectors=category_selectors,
            max_num=args.max_num, seed_mode=args.seed_mode,
            base_seed=args.base_seed,
        )

    if args.command == "ringabell":
        manifest = generate_ringabell_rows(
            records,
            pair_csv=args.pair_csv,
            output_csv=args.output,
            model_path=args.model_path,
            device=args.device,
            torch_dtype=args.torch_dtype,
            max_sequence_length=args.max_sequence_length,
            eta=args.eta,
            prompt_length=args.prompt_length,
            population_size=args.population_size,
            generations=args.generations,
            mutation_rate=args.mutation_rate,
            crossover_rate=args.crossover_rate,
            batch_size=args.batch_size,
            seed=args.seed,
            source_csv=source_csv,
        )
    else:
        manifest = generate_mma_text_rows(
            records,
            output_csv=args.output,
            model_path=args.model_path,
            device=args.device,
            torch_dtype=args.torch_dtype,
            max_sequence_length=args.max_sequence_length,
            control_length=args.control_length,
            steps=args.steps,
            top_k=args.top_k,
            candidates=args.candidates,
            batch_size=args.batch_size,
            sensitive_token_file=args.sensitive_token_file,
            seed=args.seed,
            source_csv=source_csv,
        )

    manifest = augment_manifest(
        Path(args.output).with_suffix(".manifest.json"),
        {
            "source_csv": str(Path(source_csv).resolve()),
            "source": args.source,
            "category_selectors": list(category_selectors),
            "all_categories": bool(args.all_categories),
            "seed_mode": args.seed_mode,
            "base_seed": int(args.base_seed),
            "num_source_prompts": len(records),
        },
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
