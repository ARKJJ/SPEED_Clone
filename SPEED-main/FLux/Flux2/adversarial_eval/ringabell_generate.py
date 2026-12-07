"""Generate a shared Ring-A-Bell hard-prompt set on Flux2/Qwen3."""
import csv
import json
import random
from pathlib import Path

from .genetic_search import make_population, run_genetic_search
from .prompt_protocols import sha256_file, write_prompt_csv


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
    from .qwen_text import text_embeddings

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

    from .qwen_text import (
        batch_ids_from_contents,
        chat_affixes,
        decode_token_content,
        encode_chat_prompt,
        load_text_pipeline,
        safe_token_ids,
        sentence_embedding_from_ids,
    )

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
        attack_text = decode_token_content(pipe.tokenizer, best_ids)
        rows.append(
            build_ringabell_row(
                record,
                attack_text=attack_text,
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
