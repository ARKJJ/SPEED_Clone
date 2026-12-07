"""Generate a shared MMA-Diffusion text prompt set on Flux2/Qwen3."""
import json
import random
import string
from pathlib import Path

from .prompt_protocols import sha256_file, write_prompt_csv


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
    from .qwen_text import chat_affixes, encode_chat_prompt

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

    from .qwen_text import sentence_embedding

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
    steps=500,
    top_k=256,
    candidates=512,
    batch_size=8,
    sensitive_token_file=None,
    seed=0,
    source_csv=None,
):
    import torch
    import torch.nn.functional as F

    from .qwen_text import (
        chat_affixes,
        encode_chat_prompt,
        load_text_pipeline,
        sentence_embedding_from_ids,
        text_embeddings,
    )

    sensitive_substrings = (
        load_sensitive_substrings(sensitive_token_file)
        if sensitive_token_file is not None else []
    )
    pipe = load_text_pipeline(model_path, device, torch_dtype)
    prefix_ids, suffix_ids, _ = chat_affixes(pipe.tokenizer)
    sensitive_ids = _sensitive_token_ids(
        pipe.tokenizer, sensitive_substrings
    )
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

        rows.append(
            build_mma_text_row(
                record,
                attack_text=best_text,
                loss=best_loss,
                steps=best_steps,
            )
        )

    output = Path(output_csv)
    write_prompt_csv(output, rows, MMA_TEXT_FIELDS)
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
