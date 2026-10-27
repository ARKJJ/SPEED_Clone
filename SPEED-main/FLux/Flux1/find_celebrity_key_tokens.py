#!/usr/bin/env python3
"""Find celebrity-name tokens with lens-style isolated-token tests for FLUX.1.

The candidate set is restricted to tokenizer_2 positions belonging to the
celebrity name. For each candidate, the surrounding prompt stays unchanged,
the candidate token is kept, and the other tokens inside the name span are
replaced by PAD before encoding.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
FLUX_DIR = SCRIPT_DIR.parent
DATA_DIR = FLUX_DIR / "data"
DEFAULT_DATASET = DATA_DIR / "100_celebrity.csv"
DEFAULT_OUTPUT_DIR = FLUX_DIR / "logs" / "celebrity_key_tokens"


def load_celebrity_records(path: Path, types: Optional[Iterable[str]] = None) -> List[dict]:
    """Load valid CSV rows and ignore repeated header rows and the fake concept row."""
    allowed_types = {item.strip().lower() for item in types} if types else None
    records: List[dict] = []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            row_type = (row.get("type") or "").strip().lower()
            concept = (row.get("concept") or "").strip()
            text = (row.get("text") or "").strip()
            row_id = (row.get("id") or "").strip().lower()
            if row_id == "id" or row_type not in {"erase", "retain"}:
                continue
            if concept.lower() == "concept" or not concept or not text:
                continue
            if allowed_types is not None and row_type not in allowed_types:
                continue
            records.append(
                {
                    "id": row.get("id", "").strip(),
                    "type": row_type,
                    "text": text,
                    "concept": concept,
                    "seed": int(row.get("seed", "0") or 0),
                }
            )
    return records


def load_celebrity_names(path: Path) -> List[str]:
    """Return unique celebrity names in first-seen CSV order."""
    names: List[str] = []
    seen = set()
    for row in load_celebrity_records(path):
        name = row["concept"]
        if name not in seen:
            names.append(name)
            seen.add(name)
    return names


def find_subsequence(values: Sequence[int], needle: Sequence[int]) -> List[int]:
    """Return the first contiguous occurrence of needle in values."""
    if not needle or len(needle) > len(values):
        return []
    for start in range(len(values) - len(needle) + 1):
        if list(values[start : start + len(needle)]) == list(needle):
            return list(range(start, start + len(needle)))
    return []


def build_name_token_cases(
    name_positions: Sequence[int], valid_positions: Iterable[int]
) -> List[dict]:
    """Build one isolated-token case per name token."""
    valid = set(valid_positions)
    positions = [position for position in name_positions if position in valid]
    return [
        {
            "token_index": position,
            "keep_indices": [position],
            "pad_indices": [
                other_position
                for other_position in positions
                if other_position != position
            ],
        }
        for position in positions
    ]


def build_isolated_name_input(
    located: Dict[str, object],
    selected_position: int,
    pad_token_id: int,
) -> Tuple[List[int], List[int]]:
    """Keep prompt context and one name token; PAD the other name tokens."""
    input_ids = list(located["prompt_ids"])
    name_positions = set(located["name_positions"])
    if selected_position not in name_positions:
        raise ValueError(
            f"Selected position {selected_position} is outside the name span"
        )
    for position in name_positions:
        if position != selected_position:
            input_ids[position] = pad_token_id
    return input_ids, list(located["attention_mask"])


def _as_int_list(value) -> List[int]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(item) for item in value]


def _tokenize(tokenizer, text: str, max_sequence_length: int):
    return tokenizer(
        text,
        padding="max_length",
        max_length=max_sequence_length,
        truncation=True,
        return_tensors="pt",
    )


def locate_name_tokens(
    tokenizer,
    prompt: str,
    name: str,
    max_sequence_length: int,
) -> Dict[str, object]:
    """Locate only the name span in a full prompt using lens' ID matching idea."""
    prompt_inputs = _tokenize(tokenizer, prompt, max_sequence_length)
    prompt_ids = _as_int_list(prompt_inputs.input_ids[0])
    attention_mask = _as_int_list(prompt_inputs.attention_mask[0])
    valid_positions = [
        index for index, mask in enumerate(attention_mask) if mask == 1
    ]

    name_inputs = tokenizer(
        name,
        add_special_tokens=False,
        return_tensors="pt",
    )
    name_ids = _as_int_list(name_inputs.input_ids[0])
    positions = find_subsequence(prompt_ids, name_ids)

    if not positions:
        # Some SentencePiece tokenizers encode the first name token differently
        # when it follows a space. Try the tokenizer's special-token form too.
        name_with_specials = tokenizer(name, return_tensors="pt")
        special_ids = _as_int_list(name_with_specials.input_ids[0])
        if len(special_ids) > 2:
            positions = find_subsequence(prompt_ids, special_ids[1:-1])

    positions = [position for position in positions if position in valid_positions]
    if not positions:
        raise ValueError(
            f"Could not locate name {name!r} in prompt {prompt!r} "
            f"with tokenizer_2 token IDs"
        )

    return {
        "prompt_ids": prompt_ids,
        "attention_mask": attention_mask,
        "valid_positions": valid_positions,
        "name_positions": positions,
        "name_ids": [prompt_ids[position] for position in positions],
        "decoded_tokens": [
            tokenizer.decode([prompt_ids[position]], clean_up_tokenization_spaces=False)
            for position in positions
        ],
    }


def safe_name(value: str) -> str:
    return re.sub(r"_+", "_", re.sub(r"[^\w\s-]", "", value)).strip("_ ") or "name"


def group_records_by_name(records: Sequence[dict]) -> Dict[str, List[dict]]:
    grouped: Dict[str, List[dict]] = defaultdict(list)
    for record in records:
        grouped[record["concept"]].append(record)
    return dict(grouped)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def inspect_dataset(args) -> List[dict]:
    records = load_celebrity_records(args.dataset, args.types.split(","))
    names = load_celebrity_names(args.dataset)
    if args.max_names is not None:
        names = names[: args.max_names]
    grouped = group_records_by_name(records)
    inventory = []

    from diffusers import DiffusionPipeline
    import torch

    pipe = DiffusionPipeline.from_pretrained(
        args.sd_ckpt,
        torch_dtype=getattr(torch, args.torch_dtype),
    )
    tokenizer = pipe.tokenizer_2
    for name in names:
        prompts = grouped.get(name, [])
        for record in prompts[: args.max_prompts_per_name]:
            located = locate_name_tokens(
                tokenizer,
                record["text"],
                name,
                args.max_sequence_length,
            )
            inventory.append(
                {
                    **record,
                    "name_positions": located["name_positions"],
                    "name_ids": located["name_ids"],
                    "decoded_tokens": located["decoded_tokens"],
                    "cases": build_name_token_cases(
                        located["name_positions"],
                        located["valid_positions"],
                    ),
                }
            )
    write_json(args.output / "token_inventory.json", inventory)
    return inventory


def _encode_prompt(pipe, prompt: str, args):
    device = getattr(pipe, "_execution_device", pipe.device)
    outputs = pipe.encode_prompt(
        prompt=prompt,
        prompt_2=prompt,
        device=device,
        num_images_per_prompt=1,
        max_sequence_length=args.max_sequence_length,
    )
    if len(outputs) != 3:
        raise RuntimeError(
            "Expected FLUX encode_prompt to return "
            "(prompt_embeds, pooled_prompt_embeds, text_ids)"
        )
    return outputs


def _encode_isolated_name_prompt(pipe, prompt: str, located, selected_position: int, args):
    """Encode one name token with the remaining name tokens replaced by PAD."""
    import torch

    tokenizer = pipe.tokenizer_2
    device = getattr(pipe, "_execution_device", pipe.device)
    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise RuntimeError("tokenizer_2 does not define pad_token_id")

    input_ids, attention_mask = build_isolated_name_input(
        located,
        selected_position,
        pad_token_id,
    )
    input_ids_tensor = torch.tensor([input_ids], device=device, dtype=torch.long)
    attention_mask_tensor = torch.tensor(
        [attention_mask],
        device=device,
        dtype=torch.long,
    )
    prompt_embeds = pipe.text_encoder_2(
        input_ids_tensor,
        attention_mask=attention_mask_tensor,
    ).last_hidden_state
    full_conditioning = _encode_prompt(pipe, prompt, args)
    return prompt_embeds, full_conditioning[1], full_conditioning[2]


def _prepare_latents(pipe, seed: int, args):
    channels = pipe.transformer.config.in_channels // 4
    prepared = pipe.prepare_latents(
        batch_size=1,
        num_channels_latents=channels,
        height=args.height,
        width=args.width,
        dtype=pipe.transformer.dtype,
        device=pipe.device,
        generator=__import__("torch").Generator(device=pipe.device).manual_seed(seed),
        latents=None,
    )
    return (prepared[0] if isinstance(prepared, tuple) else prepared).clone()


def _generate_with_embeds(
    pipe,
    conditioning,
    latents,
    args,
):
    prompt_embeds, pooled_prompt_embeds, _text_ids = conditioning
    return pipe(
        prompt_embeds=prompt_embeds,
        pooled_prompt_embeds=pooled_prompt_embeds,
        latents=latents.clone(),
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        height=args.height,
        width=args.width,
    ).images[0]


def _run_gcd(args, image_dir: Path, results_path: Path) -> Dict[str, dict]:
    env = os.environ.copy()
    if args.gcd_pythonpath:
        env["PYTHONPATH"] = os.pathsep.join(
            [str(args.gcd_pythonpath), env.get("PYTHONPATH", "")]
        ).strip(os.pathsep)
    command = [
        args.gcd_python,
        str(args.gcd_script),
        "--image_folder",
        str(image_dir),
        "--results-csv",
        str(results_path),
    ]
    completed = subprocess.run(command, env=env, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"GCD failed with code {completed.returncode}:\n"
            f"{completed.stdout}\n{completed.stderr}"
        )
    with results_path.open(newline="", encoding="utf-8") as handle:
        return {row["filename"]: row for row in csv.DictReader(handle)}


def run_ablation(args) -> None:
    import torch
    from diffusers import DiffusionPipeline

    records = load_celebrity_records(args.dataset, args.types.split(","))
    grouped = group_records_by_name(records)
    names = list(grouped)
    if args.max_names is not None:
        names = names[: args.max_names]

    pipe = DiffusionPipeline.from_pretrained(
        args.sd_ckpt,
        torch_dtype=getattr(torch, args.torch_dtype),
    ).to(args.device)
    tokenizer = pipe.tokenizer_2
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []

    for name in names:
        name_root = args.output / safe_name(name)
        baseline_dir = name_root / "baseline"
        isolated_dir = name_root / "isolated"
        baseline_dir.mkdir(parents=True, exist_ok=True)
        isolated_dir.mkdir(parents=True, exist_ok=True)
        token_scores = defaultdict(list)

        for record in grouped[name][: args.max_prompts_per_name]:
            located = locate_name_tokens(
                tokenizer,
                record["text"],
                name,
                args.max_sequence_length,
            )
            cases = build_name_token_cases(
                located["name_positions"],
                located["valid_positions"],
            )
            conditioning = _encode_prompt(pipe, record["text"], args)
            latents = _prepare_latents(pipe, record["seed"], args)
            baseline_filename = (
                f"{safe_name(record['text'])}_{record['seed']}.png"
            )
            baseline_path = baseline_dir / baseline_filename
            if not baseline_path.exists():
                _generate_with_embeds(pipe, conditioning, latents, args).save(
                    baseline_path
                )

            for case, decoded in zip(cases, located["decoded_tokens"]):
                token_index = case["token_index"]
                token_dir = isolated_dir / f"tok_{token_index}"
                token_dir.mkdir(parents=True, exist_ok=True)
                isolated_conditioning = _encode_isolated_name_prompt(
                    pipe,
                    record["text"],
                    located,
                    token_index,
                    args,
                )
                filename = (
                    f"{safe_name(record['text'])}_{record['seed']}.png"
                )
                _generate_with_embeds(
                    pipe,
                    isolated_conditioning,
                    latents,
                    args,
                ).save(token_dir / filename)
                token_scores[(tuple(located["name_ids"]), decoded)].append(
                    {
                        "name": name,
                        "prompt": record["text"],
                        "seed": record["seed"],
                        "token_index": token_index,
                        "token_id": located["name_ids"][
                            located["name_positions"].index(token_index)
                        ],
                        "decoded_token": decoded,
                        "baseline_filename": baseline_filename,
                        "isolated_filename": filename,
                        "isolated_dir": str(token_dir),
                    }
                )

        for token_key, token_rows in token_scores.items():
            rows.append(
                {
                    "concept": name,
                    "token_id": token_rows[0]["token_id"],
                    "decoded_token": token_rows[0]["decoded_token"],
                    "num_trials": len(token_rows),
                    "baseline_correct": "",
                    "isolated_correct": "",
                    "impact": "",
                    "trials": token_rows,
                }
            )

    write_json(args.output / "isolated_token_manifest.json", rows)
    if args.gcd_script is None:
        print(
            "Generated baseline images, isolated-token images, and manifest. "
            "Pass --gcd-script to compute key-token impact scores."
        )
        return

    # GCD is run per celebrity so its filename-based expected-name parser stays valid.
    scored_rows = []
    for name in names:
        name_root = args.output / safe_name(name)
        baseline_results = _run_gcd(
            args,
            name_root / "baseline",
            name_root / "baseline_gcd.csv",
        )
        for row in rows:
            if row["concept"] != name:
                continue
            trials = row["trials"]
            isolated_results_by_dir = {}
            for item in trials:
                token_dir = item["isolated_dir"]
                if token_dir not in isolated_results_by_dir:
                    token_dir_path = Path(token_dir)
                    isolated_results_by_dir[token_dir] = _run_gcd(
                        args,
                        token_dir_path,
                        token_dir_path.with_name(token_dir_path.name + "_gcd.csv"),
                    )
            base_correct = sum(
                baseline_results.get(item["baseline_filename"], {}).get("correct") == "1"
                for item in trials
            )
            isolated_correct = sum(
                isolated_results_by_dir[item["isolated_dir"]]
                .get(item["isolated_filename"], {})
                .get("correct")
                == "1"
                for item in trials
            )
            scored_rows.append(
                {
                    "concept": name,
                    "token_id": row["token_id"],
                    "decoded_token": row["decoded_token"],
                    "num_trials": row["num_trials"],
                    "baseline_correct": base_correct,
                    "isolated_correct": isolated_correct,
                    "impact": base_correct - isolated_correct,
                }
            )

    scored_rows.sort(
        key=lambda row: (row["concept"], -int(row["impact"]), row["token_id"])
    )
    with (args.output / "key_token_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "concept",
                "token_id",
                "decoded_token",
                "num_trials",
                "baseline_correct",
                "isolated_correct",
                "impact",
            ],
        )
        writer.writeheader()
        writer.writerows(scored_rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Find key tokenizer_2 tokens inside each 100-celebrity name."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--sd_ckpt", default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--torch_dtype",
        default="bfloat16",
        choices=["float16", "bfloat16", "float32"],
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--types", default="erase,retain")
    parser.add_argument("--max_names", type=int, default=None)
    parser.add_argument(
        "--max_prompts_per_name",
        type=int,
        default=1,
        help="Maximum CSV prompts processed for each name; default is one.",
    )
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--gcd_script", type=Path, default=None)
    parser.add_argument("--gcd_python", default=sys.executable)
    parser.add_argument("--gcd_pythonpath", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.dry_run:
        inventory = inspect_dataset(args)
        print(
            f"Wrote {len(inventory)} prompt-level token records for "
            f"{len({item['concept'] for item in inventory})} names to "
            f"{args.output / 'token_inventory.json'}"
        )
        return
    run_ablation(args)


if __name__ == "__main__":
    main()
